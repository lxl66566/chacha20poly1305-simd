//! AEAD engine: RFC 8439 §2.8 construction with a fused pipeline.
//!
//! The seal loop interleaves ChaCha20 keystream batches with 64-byte Poly1305
//! absorption steps so that the (multiply-latency-bound) MAC and the
//! (add/xor-throughput-bound) cipher overlap in the out-of-order window.

use crate::{
    chacha::{BLOCK, State},
    poly1305::Poly,
};

/// Errors returned by the AEAD API.
///
/// [`Error::TagMismatch`] deliberately carries no detail (error-oracle
/// hygiene). The length variants describe caller-side misuse; message
/// lengths are public information, so distinguishing them is safe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Poly1305 tag verification failed (wrong key / nonce / AAD, or a
    /// corrupted ciphertext / tag).
    TagMismatch,
    /// The message exceeds the ChaCha20 counter space (256 GiB - 64 KiB per
    /// nonce).
    MessageTooLong,
    /// A caller-provided length is invalid: ciphertext shorter than the
    /// 16-byte tag, or an output buffer smaller than its input.
    InvalidLength,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::TagMismatch => "chacha20poly1305: authentication failure",
            Self::MessageTooLong => "chacha20poly1305: message exceeds the ChaCha20 counter space",
            Self::InvalidLength => "chacha20poly1305: invalid input length",
        })
    }
}

impl core::error::Error for Error {}

/// Per-backend primitive operations, monomorphized into the fused engine.
pub(crate) trait Ops {
    /// ChaCha20 blocks per bulk-loop batch (a power of two ≥ 1).
    const CHACHA_BATCH: usize;
    /// Poly1305 backend.
    type Poly: crate::poly1305::Backend;

    /// Compute keystream blocks 0 and 1 in a single kernel invocation
    /// (OpenSSL fuses its TLS path the same way): block 0's first 32 bytes
    /// (the Poly1305 one-time key) go to `key_out`, block 1's keystream is
    /// XORed into `b1` (`b1.len() == BLOCK`; a zeroed buffer therefore
    /// yields the raw keystream). Advances the counter by 2.
    unsafe fn gen_key_xor2(state: &mut State, key_out: &mut [u8; 32], b1: &mut [u8]);
    /// Like [`Ops::gen_key_xor2`] but stores block 1's raw keystream in
    /// `ks` (write-only). Default: zero-fill then call `gen_key_xor2`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn gen_key_ks(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8; BLOCK]) {
        ks.fill(0);
        unsafe { Self::gen_key_xor2(state, key_out, ks) };
    }
    /// Small-message fused op (the OpenSSL `chacha20_poly1305_tls_cipher`
    /// shape, message ≤ 3 * BLOCK): ONE kernel call computes block 0 (first
    /// 32 bytes → the one-time key in `key_out`) and the RAW keystream
    /// blocks covering the message, written to `ks`
    /// (`ks.len() == ceil(msg_len / BLOCK) * BLOCK`; 0 for an empty
    /// message). Advances the counter by `1 + ks.len() / BLOCK`. The engine
    /// XORs `ks` into the message at whichever pipeline stage the MAC
    /// ordering requires.
    unsafe fn gen_ks_small(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8]);
    /// Whether the backend prefers the compact scalar MAC for messages of
    /// at most one block (avoids the wide state's initialization cost).
    const TINY_SCALAR: bool = false;

    /// Largest message up to [`SMALL_MAX`] that also uses the compact scalar
    /// MAC when [`TINY_SCALAR`](Ops::TINY_SCALAR) holds. 0 disables the
    /// extension past one block.
    const TINY_SCALAR_MAX: usize = 0;

    /// XOR `buf` (any length) with the keystream, advancing the counter.
    /// Backends batch internally.
    unsafe fn chacha_xor(state: &mut State, buf: &mut [u8]);
    /// XOR exactly `CHACHA_BATCH * 64` bytes, advancing the counter.
    /// Hot loop path; may assume full batches.
    unsafe fn chacha_xor_batch(state: &mut State, buf: &mut [u8]);

    /// Seal bulk run: while full batches remain AND the MAC window cache is
    /// empty AND at least one batch of already-written ciphertext is
    /// pending, advance both cursors by whole batches. Returns the new
    /// `(off, poly_off)`. Default: per-batch unfused steps; overridden when
    /// the backend fuses cipher+MAC into one loop (measured: across call
    /// boundaries the latency-bound MAC gets ~zero OoO overlap with the
    /// cipher).
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn seal_bulk(
        state: &mut State,
        msg: &mut [u8],
        mut off: usize,
        mut poly_off: usize,
        poly: &mut Poly<Self::Poly>,
    ) -> (usize, usize) {
        let batch = Self::CHACHA_BATCH * BLOCK;
        while msg.len() - off >= batch && poly.pending_blocks() == 0 && off - poly_off >= batch {
            unsafe {
                Self::chacha_xor_batch(state, &mut msg[off..off + batch]);
                poly.absorb_blocks(&msg[poly_off..poly_off + batch]);
            }
            off += batch;
            poly_off += batch;
        }
        (off, poly_off)
    }

    /// Whether `open_bulk` fuses MAC+cipher (default false → the engine's
    /// poly-leads loop runs unchanged).
    const FUSED_OPEN: bool = false;

    /// Fused open bulk run. Only called when `FUSED_OPEN` holds and the
    /// engine has normalized the MAC window cache. Default: no-op.
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn open_bulk(
        state: &mut State,
        msg: &mut [u8],
        off: usize,
        poly_off: usize,
        poly: &mut Poly<Self::Poly>,
    ) -> (usize, usize) {
        let _ = (state, msg, poly);
        (off, poly_off)
    }

    /// Whether the backend provides fused medium-size bulk runs
    /// ([`Ops::seal_medium`] / [`Ops::open_medium`]): 512-byte-interleaved
    /// cipher+MAC for the region the 16-block fused loop never reaches
    /// (its entry needs ≥ batch bytes remaining after the prologue, i.e.
    /// messages ≳ 2 KiB). Below that the generic tail runs the cipher and
    /// the MAC serially — the dominant sub-2 KiB cost.
    const FUSED_MEDIUM: bool = false;

    /// Fused medium seal run: interleave the cipher for `[off, len)` with
    /// the MAC over already-written ciphertext, BoringSSL
    /// `chacha20_poly1305_seal_avx2` style. Called after the bulk loop with
    /// `off < msg.len()`; returns the new `(off, poly_off)`. Default: no-op.
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn seal_medium(
        state: &mut State,
        msg: &mut [u8],
        off: usize,
        poly_off: usize,
        poly: &mut Poly<Self::Poly>,
    ) -> (usize, usize) {
        let _ = (state, msg, poly);
        (off, poly_off)
    }

    /// Fused medium open run: same contract for open (the MAC must read
    /// pristine ciphertext, so it leads the xor cursor). Called after the
    /// bulk loop while `off < msg.len() || poly_off < msg.len()`.
    /// Default: no-op.
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn open_medium(
        state: &mut State,
        msg: &mut [u8],
        off: usize,
        poly_off: usize,
        poly: &mut Poly<Self::Poly>,
    ) -> (usize, usize) {
        let _ = (state, msg, poly);
        (off, poly_off)
    }

    /// Largest message the backend's whole-message fused seal
    /// ([`Ops::seal_direct`]) handles; 0 = unsupported. When set and the
    /// message fits, the engine skips its generic prologue entirely: one
    /// wide kernel derives the Poly1305 one-time key AND encrypts the first
    /// blocks, and the remaining blocks run as fused cipher+MAC batches.
    /// This collapses the separate key kernel + medium ladder that smaller
    /// messages would otherwise pay with no ciphertext lag to overlap.
    const DIRECT_SEAL_MAX: usize = 0;

    /// Whole-message fused seal. Only called when
    /// `msg.len() <= DIRECT_SEAL_MAX` (and `DIRECT_SEAL_MAX > 0`); must
    /// produce the tag and advance the counter by the blocks actually
    /// stored. Default: no-op (never called).
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn seal_direct(state: &mut State, aad: &[u8], msg: &mut [u8], tag_out: &mut [u8; 16]) {
        let _ = (state, aad, msg, tag_out);
    }

    /// Largest message the backend's whole-message fused open
    /// ([`Ops::open_direct`]) handles; 0 = unsupported. Mirrors
    /// [`Ops::DIRECT_SEAL_MAX`]: the first kernel derives the key and
    /// produces raw keystream, so the MAC reads pristine ciphertext before
    /// the xor.
    const DIRECT_OPEN_MAX: usize = 0;

    /// Whole-message fused open. Only called when
    /// `msg.len() <= DIRECT_OPEN_MAX` (and `DIRECT_OPEN_MAX > 0`); must
    /// write the computed tag into `tag_out` and advance the counter by the
    /// blocks consumed. Default: no-op (never called).
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn open_direct(state: &mut State, aad: &[u8], msg: &mut [u8], tag_out: &mut [u8; 16]) {
        let _ = (state, aad, msg, tag_out);
    }

    /// Whether [`Ops::gen_key_ks_prefix`] is available for messages above
    /// the direct bands: the bulk prologue starts from a single 16-block
    /// kernel deriving the key and the first message-keystream blocks.
    const K1_PREFIX: bool = false;

    /// Derive the Poly1305 one-time key (block 0's first 32 bytes) and the
    /// raw keystream for the first `ks.len() / BLOCK` message blocks in one
    /// 16-block kernel; `ks.len()` is a nonzero multiple of `BLOCK` with
    /// `ks.len() <= 15 * BLOCK`. Advances the counter by `ks.len() / BLOCK + 1`.
    /// Default: no-op (never called).
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn gen_key_ks_prefix(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8]) {
        let _ = (state, key_out, ks);
    }
}

/// Largest message the IETF 32-bit counter can address (256 GiB - 64 KiB).
/// Enforced at the public API layer ([`crate::ChaCha20Poly1305`]); the engine
/// only keeps a `debug_assert`.
pub(crate) const MAX_LEN: usize = u32::MAX as usize * BLOCK;

/// Constant-time tag comparison.
#[inline]
fn ct_eq(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut acc = 0u8;
    for i in 0..16 {
        acc |= a[i] ^ b[i];
    }
    acc == 0
}

/// Largest message handled by the small-message fast path (the OpenSSL
/// `chacha20_poly1305_tls_cipher` XOR128 threshold: 3 blocks).
pub(crate) const SMALL_MAX: usize = 3 * BLOCK;

/// Init the Poly1305 state from the one-time key (scrubbed afterwards when
/// `zeroize` is on) and absorb the zero-padded AAD. Constructs directly in
/// `slot`: a by-value `Poly` return lowers to a whole-struct libc memcpy
/// for the wide SIMD backends (~60 cycles per seal).
///
/// # Safety
///
/// The caller must guarantee the backend's CPU features (runtime dispatch
/// does at the public API boundary).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn poly_with_aad_at<B: crate::poly1305::Backend>(
    slot: &mut core::mem::MaybeUninit<Poly<B>>,
    key: &mut [u8; 32],
    aad: &[u8],
) {
    unsafe {
        Poly::<B>::new_at(slot.as_mut_ptr(), key);
        let poly = &mut *slot.as_mut_ptr();
        crate::poly1305::clear_key(key);
        poly.update(aad);
        let aad_pad = (16 - aad.len() % 16) % 16;
        if aad_pad > 0 {
            poly.update(&[0u8; 16][..aad_pad]);
        }
    }
}

/// Small-path MAC sweep: absorb `data` (the ≤ [`SMALL_MAX`]-byte ciphertext)
/// plus the trailing zero-pad and length block in one aligned pass — the
/// engine-side mirror of OpenSSL's contiguous `tohash` region
/// (`AAD‖CT‖pad‖len` assembled so one `Poly1305_Update` covers it). Brings
/// the stream to a 64-byte boundary, drains `absorb4` windows over the
/// message, then folds the assembled `[ct remainder ‖ zero pad][lengths]`
/// tail as whole blocks.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn mac_small_sweep<B: crate::poly1305::Backend>(
    poly: &mut Poly<B>,
    data: &[u8],
    aad_len: usize,
) {
    debug_assert!(data.len() <= SMALL_MAX);
    let m = poly.pending_blocks();
    let mut off = 0usize;
    let s = (4 - m % 4) % 4 * 16;
    // BUGFIX: skip the 64-byte alignment update when the message is shorter
    // than the window remainder — clamping `s` to data.len() instead would
    // park a partial block in the wrapper's pending buffer that the tail
    // assembly below never zero-pads. No absorb4 window fits either way.
    if data.len() >= s {
        poly.update(&data[..s]);
        off = s;
        while data.len() - off >= BLOCK {
            poly.absorb4(data[off..off + BLOCK].try_into().unwrap());
            off += BLOCK;
        }
    }
    while data.len() - off >= 16 {
        poly.update(&data[off..off + 16]);
        off += 16;
    }
    // [ct remainder ‖ zero pad to 16] then [aad_len ‖ ct_len], at most two
    // assembled blocks — no separate pad / length update calls needed.
    let mut tail = [0u8; 32];
    tail[16..24].copy_from_slice(&(aad_len as u64).to_le_bytes());
    tail[24..32].copy_from_slice(&(data.len() as u64).to_le_bytes());
    let rem = data.len() - off;
    if rem > 0 {
        tail[..rem].copy_from_slice(&data[off..]);
        poly.update(&tail[..16]);
    }
    poly.update(&tail[16..32]);
}

/// Absorb the ciphertext zero-padding and the AAD/message lengths, then
/// emit the tag (shared by every path's epilogue).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn finish_tag<B: crate::poly1305::Backend>(
    poly: &mut Poly<B>,
    aad_len: usize,
    ct_len: usize,
    out: &mut [u8; 16],
) {
    let ct_pad = (16 - ct_len % 16) % 16;
    if ct_pad > 0 {
        poly.update(&[0u8; 16][..ct_pad]);
    }
    let mut lengths = [0u8; 16];
    lengths[..8].copy_from_slice(&(aad_len as u64).to_le_bytes());
    lengths[8..].copy_from_slice(&(ct_len as u64).to_le_bytes());
    poly.update(&lengths);
    // A full 8-block IFMA cache (exactly 8 pending blocks) would otherwise
    // fold scalar-side inside finalize; an empty `absorb_blocks` drains it
    // through the wide 8-lane round instead. Guarded to sizes past the
    // small-path band, where wide rounds already built the power table.
    if ct_len > SMALL_MAX && poly.pending_blocks() == 8 {
        unsafe { poly.absorb_blocks(&[]) };
    }
    poly.finalize_into(out);
}

/// Fused seal (encrypt + MAC). Writes the tag into `tag_out`.
// The engine must inline into the backend's #[target_feature] entry: in a
// feature-less context every SIMD intrinsic would degrade to an out-of-line
// call (observed as ~30 cycles/byte — see the note in backend/*).
#[cfg_attr(feature = "hotpath", hotpath::measure)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn seal<O: Ops>(state: &mut State, aad: &[u8], msg: &mut [u8], tag_out: &mut [u8; 16]) {
    debug_assert!(
        msg.len() < MAX_LEN,
        "message exceeds ChaCha20 counter space"
    );
    // SAFETY: caller (backend entry) ensured the required target features.
    unsafe { process::<O, true>(state, aad, msg, tag_out) };
}

/// Fused open (MAC + decrypt). Returns `false` on tag mismatch; `buf`
/// contents are unspecified in that case.
#[cfg_attr(feature = "hotpath", hotpath::measure)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn open<O: Ops>(state: &mut State, aad: &[u8], buf: &mut [u8], tag: &[u8; 16]) -> bool {
    debug_assert!(
        buf.len() < MAX_LEN,
        "message exceeds ChaCha20 counter space"
    );
    let mut computed = [0u8; 16];
    // SAFETY: see seal.
    unsafe { process::<O, false>(state, aad, buf, &mut computed) };
    ct_eq(&computed, tag)
}

/// Choose the k1 prefix block count (1..=15) for an open message so the
/// 16-block bulk grid leaves the smallest medium tail after accounting for
/// the MAC's post-prefix alignment overshoot.
#[cfg_attr(not(debug_assertions), inline(always))]
fn k1_open_blocks(aad_len: usize, msg_len: usize) -> usize {
    let a = aad_len.div_ceil(16);
    let m = if a == 0 {
        0
    } else if a.is_multiple_of(8) {
        8
    } else {
        a % 8
    };
    let s = (4 - m % 4) % 4 * 16;
    let off0 = match m + s / 16 {
        0 => 0,
        8 => s,
        _ => s + 64,
    };
    let mut best = 15usize;
    let mut best_rem = usize::MAX;
    for n1 in 1..=15usize {
        let prefix = n1 * BLOCK;
        let off = if off0 < prefix {
            off0 + ((prefix - off0 + 127) & !127)
        } else {
            off0
        };
        let lag = off - prefix;
        let r0 = (msg_len - prefix) % 1024;
        let rem = if r0 >= lag {
            r0
        } else {
            r0 + 1024
        };
        if rem < best_rem {
            best_rem = rem;
            best = n1;
        }
    }
    best
}

/// Shared fused pipeline. `SEAL` selects the per-chunk phase order:
/// seal = xor then MAC (MAC eats the produced ciphertext), open = MAC then
/// xor (MAC eats the received ciphertext).
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn process<O: Ops, const SEAL: bool>(
    state: &mut State,
    aad: &[u8],
    msg: &mut [u8],
    tag_out: &mut [u8; 16],
) {
    // SAFETY: callers (seal/open) received target-feature guarantees from the
    // backend entry points.
    unsafe {
        // ── Tiny-message path (≤ 1 block): quad key gen + plain updates ──
        // Structurally the pre-fusion tiny branch: the sweep machinery of
        // the small path measurably hurts sub-block sizes (code layout
        // around the rounds loop), so keep the minimal shape. Measured
        // boundary: 64 bytes is also faster here than in the sweep path.
        if msg.len() <= BLOCK {
            let mut key32 = [0u8; 32];
            let mut ks1 = core::mem::MaybeUninit::<[u8; BLOCK]>::uninit();
            // SAFETY: gen_key_ks writes all BLOCK bytes of `ks1`.
            let ks1 = ks1.assume_init_mut();
            O::gen_key_ks(state, &mut key32, ks1);
            if O::TINY_SCALAR && aad.len() <= 64 {
                if SEAL {
                    crate::chacha::xor_bytes(msg, &ks1[..msg.len()]);
                    crate::poly1305::tiny::mac_padded(&mut key32, aad, msg, tag_out);
                } else {
                    crate::poly1305::tiny::mac_padded(&mut key32, aad, msg, tag_out);
                    crate::chacha::xor_bytes(msg, &ks1[..msg.len()]);
                }
                return;
            }
            let mut poly_slot = core::mem::MaybeUninit::<Poly<O::Poly>>::uninit();
            poly_with_aad_at(&mut poly_slot, &mut key32, aad);
            let poly = &mut *poly_slot.as_mut_ptr();
            if !SEAL {
                poly.update(msg);
            }
            crate::chacha::xor_bytes(msg, &ks1[..msg.len()]);
            if SEAL {
                poly.update(msg);
            }
            finish_tag(poly, aad.len(), msg.len(), tag_out);
            return;
        }

        // ── Small-message fast path (1..=3 blocks) ──
        // OpenSSL's `chacha20_poly1305_tls_cipher` shape: ONE kernel call
        // covers the one-time key AND the whole message; the MAC then runs
        // as a single sweep over the contiguous message buffer (mac_small_sweep).
        if msg.len() <= SMALL_MAX {
            let mut key32 = [0u8; 32];
            // `ks` is write-only before the XOR: `gen_ks_small` fills the
            // first `n` bytes, only `msg.len() ≤ n` are read — skip the
            // 192-byte stack zeroing (3 zmm stores on the hot path).
            let mut ks = core::mem::MaybeUninit::<[u8; SMALL_MAX]>::uninit();
            // SAFETY: gen_ks_small writes exactly the first `n ≥ msg.len()`
            // bytes; nothing reads past `msg.len()`.
            let ks = ks.assume_init_mut();
            let n = msg.len().div_ceil(BLOCK) * BLOCK;
            O::gen_ks_small(state, &mut key32, &mut ks[..n]);
            if O::TINY_SCALAR && aad.len() <= 64 && msg.len() <= O::TINY_SCALAR_MAX {
                if SEAL {
                    crate::chacha::xor_bytes(msg, &ks[..msg.len()]);
                    crate::poly1305::tiny::mac_padded(&mut key32, aad, msg, tag_out);
                } else {
                    crate::poly1305::tiny::mac_padded(&mut key32, aad, msg, tag_out);
                    crate::chacha::xor_bytes(msg, &ks[..msg.len()]);
                }
                return;
            }
            let mut poly_slot = core::mem::MaybeUninit::<Poly<O::Poly>>::uninit();
            poly_with_aad_at(&mut poly_slot, &mut key32, aad);
            let poly = &mut *poly_slot.as_mut_ptr();
            // The xor lands on whichever side of the MAC sweep the pipeline
            // stage requires: seal MACs the produced ciphertext (xor first),
            // open MACs the received ciphertext (xor after).
            if SEAL {
                crate::chacha::xor_bytes(msg, &ks[..msg.len()]);
                mac_small_sweep(poly, msg, aad.len());
            } else {
                mac_small_sweep(poly, msg, aad.len());
                crate::chacha::xor_bytes(msg, &ks[..msg.len()]);
            }
            poly.finalize_into(tag_out);
            return;
        }

        // ── Whole-message direct seal/open ──
        // Backends with a dedicated kernel family (16-block batches from
        // counter 0, key extraction included) handle the entire message in
        // one or two passes; the generic prologue's separate 2-block key
        // kernel + medium batches would serialize instead.
        if SEAL && O::DIRECT_SEAL_MAX > 0 && msg.len() <= O::DIRECT_SEAL_MAX {
            O::seal_direct(state, aad, msg, tag_out);
            return;
        }
        if !SEAL && O::DIRECT_OPEN_MAX > 0 && msg.len() <= O::DIRECT_OPEN_MAX {
            O::open_direct(state, aad, msg, tag_out);
            return;
        }

        // ── Blocks 0 + 1 in ONE kernel call (bulk prologue) ──
        // Block 0's first 32 bytes are the Poly1305 one-time key, block 1 is
        // the first message keystream. A single quad serves both (the old
        // shape computed 3 blocks to use 2: one 2-block call for the key
        // discarding block 1, then a separate call for the message).
        // Seal XORs block 1 straight into the message; open parks the
        // keystream in `ks1` — the MAC must read pristine ciphertext before
        // the XOR destroys it, so it is applied after absorbing msg[..BLOCK].
        //
        // Backends with `K1_PREFIX` start messages above the direct bands
        // from a 16-block kernel instead: block 0 yields the key and blocks
        // 1..=n1 the first n1 message blocks. Open absorbs the prefix as
        // pristine ciphertext before applying the stacked keystream; seal
        // applies it first and absorbs only written ciphertext.
        let mut key32 = [0u8; 32];
        let mut ks1 = [0u8; BLOCK];
        let mut poly_slot = core::mem::MaybeUninit::<Poly<O::Poly>>::uninit();
        let mut off;
        let mut poly_off;
        let batch = O::CHACHA_BATCH * BLOCK;
        // The k1 kernel always computes 16 blocks, so a short prefix wastes
        // the unused lanes; keep the generic 2-block prologue below 10
        // prefix blocks.
        let k1_min = 10;
        let k1_open_n1 = if !SEAL && O::K1_PREFIX && msg.len() > O::DIRECT_OPEN_MAX {
            debug_assert_eq!(batch, 16 * BLOCK);
            k1_open_blocks(aad.len(), msg.len())
        } else {
            0
        };
        let k1_seal_n1 = if SEAL && O::K1_PREFIX && msg.len() > O::DIRECT_SEAL_MAX {
            let k1_mod = (msg.len() % batch) / BLOCK;
            if k1_mod == 0 {
                batch / BLOCK - 1
            } else {
                k1_mod
            }
        } else {
            0
        };
        if k1_open_n1 >= k1_min {
            let prefix = k1_open_n1 * BLOCK;
            let mut ks0 = core::mem::MaybeUninit::<[u8; 15 * BLOCK]>::uninit();
            // SAFETY: gen_key_ks_prefix fills the first `prefix` bytes.
            let ks0 = ks0.assume_init_mut();
            O::gen_key_ks_prefix(state, &mut key32, &mut ks0[..prefix]);
            poly_with_aad_at(&mut poly_slot, &mut key32, aad);
            let poly = &mut *poly_slot.as_mut_ptr();
            let m = poly.pending_blocks();
            let s = (4 - m % 4) % 4 * 16;
            if s > 0 {
                poly.update(&msg[..s]);
            }
            poly_off = s;
            match poly.pending_blocks() {
                8 => poly.absorb_blocks(&[]),
                4 => {
                    poly.absorb_blocks(&msg[poly_off..poly_off + BLOCK]);
                    poly_off += BLOCK;
                },
                _ => {},
            }
            // Pristine ciphertext through the aligned stream boundary past
            // the prefix, then XOR the stack keystream; the MAC leads `off`
            // by the alignment shift.
            if poly_off < prefix {
                let n = (prefix - poly_off).div_ceil(128) * 128;
                poly.absorb_blocks(&msg[poly_off..poly_off + n]);
                poly_off += n;
            }
            crate::chacha::xor_bytes(&mut msg[..prefix], &ks0[..prefix]);
            off = prefix;
        } else if k1_seal_n1 >= k1_min {
            let prefix = k1_seal_n1 * BLOCK;
            let mut ks0 = core::mem::MaybeUninit::<[u8; 15 * BLOCK]>::uninit();
            // SAFETY: gen_key_ks_prefix fills the first `prefix` bytes.
            let ks0 = ks0.assume_init_mut();
            O::gen_key_ks_prefix(state, &mut key32, &mut ks0[..prefix]);
            crate::chacha::xor_bytes(&mut msg[..prefix], &ks0[..prefix]);
            poly_with_aad_at(&mut poly_slot, &mut key32, aad);
            let poly = &mut *poly_slot.as_mut_ptr();
            let m = poly.pending_blocks();
            let s = (4 - m % 4) % 4 * 16;
            if s > 0 {
                poly.update(&msg[..s]);
            }
            poly_off = s;
            match poly.pending_blocks() {
                8 => poly.absorb_blocks(&[]),
                4 if poly_off + BLOCK <= prefix => {
                    poly.absorb_blocks(&msg[poly_off..poly_off + BLOCK]);
                    poly_off += BLOCK;
                },
                _ => {},
            }
            // Seal absorbs only ciphertext already written by the prefix.
            if poly.pending_blocks() == 0 && poly_off + 2 * BLOCK <= prefix {
                let n = (prefix - poly_off) & !(2 * BLOCK - 1);
                poly.absorb_blocks(&msg[poly_off..poly_off + n]);
                poly_off += n;
            }
            off = prefix;
        } else {
            if SEAL {
                O::gen_key_xor2(state, &mut key32, &mut msg[..BLOCK]);
            } else {
                O::gen_key_xor2(state, &mut key32, &mut ks1);
            }
            poly_with_aad_at(&mut poly_slot, &mut key32, aad);
            let poly = &mut *poly_slot.as_mut_ptr();

            // ── MAC/keystream interleave ──
            // The Poly1305 stream (AAD zero-padded) is generally NOT aligned with the
            // ChaCha block grid: the AAD shifts the 4-block absorb windows by
            // `s = (-aad_total) mod 64` bytes relative to message byte 0. The two
            // cursors below absorb that shift:
            //   `off`      — keystream cursor (always ChaCha-block aligned);
            //   `poly_off` — ciphertext cursor fed into Poly1305.
            // seal keeps poly at or behind the xor cursor; open keeps it at or ahead
            // (it must read unmodified ciphertext).
            let m = poly.pending_blocks(); // whole blocks buffered (≤ 8)
            // Prologue absorbs just enough message bytes to bring the poly stream
            // to a 64-byte boundary (`pending_blocks % 4 == 0`) before `absorb4`.
            let s = (4 - m % 4) % 4 * 16;

            // (msg.len() > SMALL_MAX ≥ BLOCK + s always holds: no tiny branch.)
            // Prologue: the poly alignment window. Block 1 was consumed by
            // the fused call above; when s > 0 the first 4-block window
            // straddles blocks 1 and 2.
            if SEAL {
                // (block 1 was xored into msg by the fused call)
                poly.update(&msg[..s]);
                poly_off = s;
            } else {
                poly.update(&msg[..s]);
                poly.absorb4(msg[s..s + BLOCK].try_into().unwrap());
                crate::chacha::xor_bytes(&mut msg[..BLOCK], &ks1);
                poly_off = s + BLOCK;
            }
            off = BLOCK;
        }
        let poly = &mut *poly_slot.as_mut_ptr();
        // Fused bulk loop.
        while msg.len() - off >= batch {
            if SEAL {
                // Ciphertext from earlier batches not yet absorbed.
                let avail = off - poly_off;
                if poly.pending_blocks() == 0 && avail >= batch {
                    // Fused bulk run: the MAC over earlier batches is
                    // interleaved with the cipher batch-by-batch.
                    let (no, np) = O::seal_bulk(state, msg, off, poly_off, poly);
                    off = no;
                    poly_off = np;
                } else {
                    O::chacha_xor_batch(state, &mut msg[off..off + batch]);
                    off += batch;
                    // Absorb only up to the START of the batch just written:
                    // reading freshly-stored zmm lines immediately stalls on
                    // store→load forwarding; lagging one batch lets the
                    // stores retire first (OpenSSL's fused loop pipelines
                    // the same way).
                    let target = off - batch;
                    let base = (target - poly_off) & !(BLOCK - 1);
                    // Choose n so the MAC's window cache ends EMPTY —
                    // a later iteration can then take the fused step.
                    let n = if poly.pending_blocks() % 8 == 4 && base >= BLOCK {
                        ((base - BLOCK) & !(2 * BLOCK - 1)) + BLOCK
                    } else {
                        base & !(2 * BLOCK - 1)
                    };
                    if n > 0 {
                        poly.absorb_blocks(&msg[poly_off..poly_off + n]);
                        poly_off += n;
                    }
                }
            } else {
                // Open: poly must lead the xor cursor — every window it
                // absorbs must still be unmodified ciphertext. Poly
                // windows sit on an `s`-shifted grid that never aligns
                // with the ChaCha 64-byte grid (s ≠ 0), so the xor cursor
                // only ever advances up to the largest 64-byte boundary
                // the poly has already absorbed past.
                if O::FUSED_OPEN {
                    // Normalize the MAC window cache: absorb one extra
                    // 64-byte window (still pristine ciphertext — the xor
                    // cursor is behind it) so the wide batching aligns,
                    // then run the fused bulk loop.
                    if poly.pending_blocks() % 8 == 4 && poly_off + BLOCK <= msg.len() {
                        poly.absorb_blocks(&msg[poly_off..poly_off + BLOCK]);
                        poly_off += BLOCK;
                    }
                    if poly.pending_blocks() == 0
                        && msg.len() - off >= batch
                        && msg.len() - poly_off >= batch
                    {
                        let (no, np) = O::open_bulk(state, msg, off, poly_off, poly);
                        off = no;
                        poly_off = np;
                        continue;
                    }
                }
                // Poly-leads step (the whole body for non-fused backends).
                if O::FUSED_MEDIUM {
                    // The medium fused path below interleaves the rest with
                    // a tighter 512-byte cadence; skip the generic catch-up.
                    break;
                }
                let ahead = (off + 2 * batch).min(msg.len());
                if poly_off < ahead {
                    let n = (ahead - poly_off) & !(BLOCK - 1);
                    if n > 0 {
                        poly.absorb_blocks(&msg[poly_off..poly_off + n]);
                        poly_off += n;
                    }
                }
                let xor_end = (off + batch).min(poly_off & !(BLOCK - 1));
                if xor_end <= off {
                    // Defense in depth: unreachable while the loop
                    // condition holds (poly then leads the xor cursor by
                    // more than `batch` bytes), but if the invariant ever
                    // breaks the tail still finishes the message
                    // correctly.
                    break;
                }
                if xor_end - off == batch {
                    O::chacha_xor_batch(state, &mut msg[off..off + batch]);
                } else {
                    O::chacha_xor(state, &mut msg[off..xor_end]);
                }
                off = xor_end;
            }
        }

        // ── Medium fused path ──
        // The 16-block bulk loop above only fuses when ≥ batch bytes remain
        // (message ≳ 2 KiB); below that the generic tail would run cipher
        // and MAC serially. Backends with a 512-byte fused medium take over
        // here (BoringSSL's sub-batch shape: cipher-ahead, then
        // interleaved iterations whose MAC lags one batch).
        if O::FUSED_MEDIUM && (off < msg.len() || (!SEAL && poly_off < msg.len())) {
            let (no, np) = if SEAL {
                O::seal_medium(state, msg, off, poly_off, poly)
            } else {
                O::open_medium(state, msg, off, poly_off, poly)
            };
            off = no;
            poly_off = np;
        }

        // Tail: xor / absorb the remainder (may be up to batch-1 bytes).
        // First drain the bulk windows the pipelined seal absorb deferred
        // (poly_off may lag `off` by up to one batch).
        if poly_off < off {
            let n = (off - poly_off) & !(BLOCK - 1);
            if n > 0 {
                poly.absorb_blocks(&msg[poly_off..poly_off + n]);
                poly_off += n;
            }
        }
        if off < msg.len() {
            if SEAL {
                O::chacha_xor(state, &mut msg[off..]);
            }
            poly.update_tail(&msg[poly_off..]);
            if !SEAL {
                O::chacha_xor(state, &mut msg[off..]);
            }
            off = msg.len();
            poly_off = msg.len();
        } else if poly_off < msg.len() {
            poly.update_tail(&msg[poly_off..]);
            poly_off = msg.len();
        }
        debug_assert_eq!(off, msg.len());
        debug_assert_eq!(poly_off, msg.len());

        // ── Zero-pad the ciphertext, absorb lengths, emit tag ──
        finish_tag(poly, aad.len(), msg.len(), tag_out);
    }
}
