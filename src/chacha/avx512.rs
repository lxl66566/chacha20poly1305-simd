//! AVX-512VL ChaCha20 kernel (YMM-wide, `vprold` rotations).
//!
//! Zen 4 executes 256-bit vector ops at full rate while 512-bit ops are
//! double-pumped, so the fastest shape on that uarch is 8 blocks spread over
//! 16 YMM registers with single-instruction rotations — AVX-512VL gives both
//! the 32 registers and `vprold` without paying 512-bit dispatch.
//!
//! Layout per quad `k` (2 blocks): `a|b|c|d` row registers where each 128-bit
//! lane holds one block's row; the classic rows↔cols shuffle trick turns
//! column rounds into diagonal rounds.

// ChaCha quarter-round rows are conventionally named a/b/c/d; state loads use
// unaligned `_mm_loadu_si128`, so the stricter pointer alignment is intentional.
#![allow(clippy::many_single_char_names, clippy::cast_ptr_alignment)]

use core::arch::x86_64::*;

use crate::chacha::{BLOCK, State};

/// Blocks per bulk batch (word-major zmm kernel).
pub(crate) const BATCH_BLOCKS: usize = 16;

/// Largest message handled by the direct wide path (32..=128 message blocks).
pub(crate) const DIRECT_WIDE_MAX: usize = 128 * BLOCK;

/// Largest message handled by the whole-message direct seal: past this the
/// direct wide loop's per-batch runtime round count costs ~0.3% against the
/// fixed 8-round bulk loop, beyond the prologue savings.
pub(crate) const DIRECT_SEAL_MAX: usize = 128 * 1024;

/// Load the constant/key rows of `state` broadcast into both 128-bit lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rows(state: &State) -> [__m256i; 3] {
    let p = state.words.as_ptr().cast::<__m128i>();
    [
        _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(0))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(1))),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(2))),
    ]
}

/// Counter row for quad `k`: `[c0, w13, w14, w15 | c0+1, w13, w14, w15]`
/// where `c0 = base + 2k`. Built directly (the broadcast+add form double
/// counts `w12`, which only worked by accident at counter 0).
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn ctr_row(state: &State, base: u32, k: usize) -> __m256i {
    let w = state.words;
    let c0 = base.wrapping_add(2 * k as u32);
    _mm256_setr_epi32(
        c0 as i32,
        w[13] as i32,
        w[14] as i32,
        w[15] as i32,
        c0.wrapping_add(1) as i32,
        w[13] as i32,
        w[14] as i32,
        w[15] as i32,
    )
}

/// A full quarter round (rotations 16/12/8/7) on explicit row registers.
///
/// Macro form is load-bearing: the 8-block kernel keeps 16 YMM rows live, and
/// the previous array-based formulation (`[[__m256i; 4]; N]` + helper fns)
/// made LLVM spill the whole state to the stack on every double round.
///
/// Splitting the QR into (16,12) + lane shuffle + (8,7) is INVALID for
/// ChaCha (that shape belongs to BLAKE2's half-rounds): the whole QR must
/// run on the same word grouping before the rows↔cols shuffle.
macro_rules! qr {
    ($a:ident, $b:ident, $c:ident, $d:ident) => {{
        $a = _mm256_add_epi32($a, $b);
        $d = _mm256_rol_epi32::<16>(_mm256_xor_si256($d, $a));
        $c = _mm256_add_epi32($c, $d);
        $b = _mm256_rol_epi32::<12>(_mm256_xor_si256($b, $c));
        $a = _mm256_add_epi32($a, $b);
        $d = _mm256_rol_epi32::<8>(_mm256_xor_si256($d, $a));
        $c = _mm256_add_epi32($c, $d);
        $b = _mm256_rol_epi32::<7>(_mm256_xor_si256($b, $c));
    }};
}

/// Rotate rows to columns and back (the blake2-avx2 lane-shuffle trick):
/// shuffles are 128-bit-lane local, so they commute with the quad layout.
macro_rules! to_cols {
    ($a:ident, $b:ident, $c:ident, $d:ident) => {{
        let _ = $b;
        $c = _mm256_shuffle_epi32::<0b_00_11_10_01>($c);
        $d = _mm256_shuffle_epi32::<0b_01_00_11_10>($d);
        $a = _mm256_shuffle_epi32::<0b_10_01_00_11>($a);
    }};
}

macro_rules! to_rows {
    ($a:ident, $b:ident, $c:ident, $d:ident) => {{
        let _ = $b;
        $c = _mm256_shuffle_epi32::<0b_10_01_00_11>($c);
        $d = _mm256_shuffle_epi32::<0b_01_00_11_10>($d);
        $a = _mm256_shuffle_epi32::<0b_00_11_10_01>($a);
    }};
}

/// Full 20 rounds + feed-forward add on 4 quads (8 blocks), state held in
/// 16 explicit locals so it stays in registers.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rounds4(v: &[__m256i; 3], ctrs: &[__m256i; 4]) -> [[__m256i; 4]; 4] {
    let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctrs[0]);
    let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctrs[1]);
    let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], ctrs[2]);
    let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], ctrs[3]);
    for _ in 0..10 {
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        qr!(a3, b3, c3, d3);
        to_cols!(a0, b0, c0, d0);
        to_cols!(a1, b1, c1, d1);
        to_cols!(a2, b2, c2, d2);
        to_cols!(a3, b3, c3, d3);
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        qr!(a3, b3, c3, d3);
        to_rows!(a0, b0, c0, d0);
        to_rows!(a1, b1, c1, d1);
        to_rows!(a2, b2, c2, d2);
        to_rows!(a3, b3, c3, d3);
    }
    [
        [
            _mm256_add_epi32(a0, v[0]),
            _mm256_add_epi32(b0, v[1]),
            _mm256_add_epi32(c0, v[2]),
            _mm256_add_epi32(d0, ctrs[0]),
        ],
        [
            _mm256_add_epi32(a1, v[0]),
            _mm256_add_epi32(b1, v[1]),
            _mm256_add_epi32(c1, v[2]),
            _mm256_add_epi32(d1, ctrs[1]),
        ],
        [
            _mm256_add_epi32(a2, v[0]),
            _mm256_add_epi32(b2, v[1]),
            _mm256_add_epi32(c2, v[2]),
            _mm256_add_epi32(d2, ctrs[2]),
        ],
        [
            _mm256_add_epi32(a3, v[0]),
            _mm256_add_epi32(b3, v[1]),
            _mm256_add_epi32(c3, v[2]),
            _mm256_add_epi32(d3, ctrs[3]),
        ],
    ]
}

/// Single-quad (2-block) variant of [`rounds4`].
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rounds1(v: &[__m256i; 3], ctr: __m256i) -> [__m256i; 4] {
    let (mut a, mut b, mut c, mut d) = (v[0], v[1], v[2], ctr);
    for _ in 0..10 {
        qr!(a, b, c, d);
        to_cols!(a, b, c, d);
        qr!(a, b, c, d);
        to_rows!(a, b, c, d);
    }
    [
        _mm256_add_epi32(a, v[0]),
        _mm256_add_epi32(b, v[1]),
        _mm256_add_epi32(c, v[2]),
        _mm256_add_epi32(d, ctr),
    ]
}

/// Three-quad (6-block) variant of [`rounds4`] — the 193..=320-byte
/// `seal_direct` band needs 5..=6 blocks (key + message + masked partial);
/// jumping straight to the 8-block ladder wastes ~2 blocks of rounds there.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rounds3(v: &[__m256i; 3], ctrs: &[__m256i; 3]) -> [[__m256i; 4]; 3] {
    let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctrs[0]);
    let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctrs[1]);
    let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], ctrs[2]);
    for _ in 0..10 {
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        to_cols!(a0, b0, c0, d0);
        to_cols!(a1, b1, c1, d1);
        to_cols!(a2, b2, c2, d2);
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        to_rows!(a0, b0, c0, d0);
        to_rows!(a1, b1, c1, d1);
        to_rows!(a2, b2, c2, d2);
    }
    [
        [
            _mm256_add_epi32(a0, v[0]),
            _mm256_add_epi32(b0, v[1]),
            _mm256_add_epi32(c0, v[2]),
            _mm256_add_epi32(d0, ctrs[0]),
        ],
        [
            _mm256_add_epi32(a1, v[0]),
            _mm256_add_epi32(b1, v[1]),
            _mm256_add_epi32(c1, v[2]),
            _mm256_add_epi32(d1, ctrs[1]),
        ],
        [
            _mm256_add_epi32(a2, v[0]),
            _mm256_add_epi32(b2, v[1]),
            _mm256_add_epi32(c2, v[2]),
            _mm256_add_epi32(d2, ctrs[2]),
        ],
    ]
}

/// Five-quad (10-block) variant of [`rounds4`] — covers 449..=576-byte
/// direct messages (key + 9..=10 message blocks) without the 16-block zmm
/// kernel's discarded blocks.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rounds5(v: &[__m256i; 3], ctrs: &[__m256i; 5]) -> [[__m256i; 4]; 5] {
    let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctrs[0]);
    let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctrs[1]);
    let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], ctrs[2]);
    let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], ctrs[3]);
    let (mut a4, mut b4, mut c4, mut d4) = (v[0], v[1], v[2], ctrs[4]);
    for _ in 0..10 {
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        qr!(a3, b3, c3, d3);
        qr!(a4, b4, c4, d4);
        to_cols!(a0, b0, c0, d0);
        to_cols!(a1, b1, c1, d1);
        to_cols!(a2, b2, c2, d2);
        to_cols!(a3, b3, c3, d3);
        to_cols!(a4, b4, c4, d4);
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        qr!(a3, b3, c3, d3);
        qr!(a4, b4, c4, d4);
        to_rows!(a0, b0, c0, d0);
        to_rows!(a1, b1, c1, d1);
        to_rows!(a2, b2, c2, d2);
        to_rows!(a3, b3, c3, d3);
        to_rows!(a4, b4, c4, d4);
    }
    [
        [
            _mm256_add_epi32(a0, v[0]),
            _mm256_add_epi32(b0, v[1]),
            _mm256_add_epi32(c0, v[2]),
            _mm256_add_epi32(d0, ctrs[0]),
        ],
        [
            _mm256_add_epi32(a1, v[0]),
            _mm256_add_epi32(b1, v[1]),
            _mm256_add_epi32(c1, v[2]),
            _mm256_add_epi32(d1, ctrs[1]),
        ],
        [
            _mm256_add_epi32(a2, v[0]),
            _mm256_add_epi32(b2, v[1]),
            _mm256_add_epi32(c2, v[2]),
            _mm256_add_epi32(d2, ctrs[2]),
        ],
        [
            _mm256_add_epi32(a3, v[0]),
            _mm256_add_epi32(b3, v[1]),
            _mm256_add_epi32(c3, v[2]),
            _mm256_add_epi32(d3, ctrs[3]),
        ],
        [
            _mm256_add_epi32(a4, v[0]),
            _mm256_add_epi32(b4, v[1]),
            _mm256_add_epi32(c4, v[2]),
            _mm256_add_epi32(d4, ctrs[4]),
        ],
    ]
}

/// Six-quad (12-block) variant of [`rounds4`] — covers 577..=704-byte
/// direct messages (key + 10..=11 message blocks).
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rounds6(v: &[__m256i; 3], ctrs: &[__m256i; 6]) -> [[__m256i; 4]; 6] {
    let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctrs[0]);
    let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctrs[1]);
    let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], ctrs[2]);
    let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], ctrs[3]);
    let (mut a4, mut b4, mut c4, mut d4) = (v[0], v[1], v[2], ctrs[4]);
    let (mut a5, mut b5, mut c5, mut d5) = (v[0], v[1], v[2], ctrs[5]);
    for _ in 0..10 {
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        qr!(a3, b3, c3, d3);
        qr!(a4, b4, c4, d4);
        qr!(a5, b5, c5, d5);
        to_cols!(a0, b0, c0, d0);
        to_cols!(a1, b1, c1, d1);
        to_cols!(a2, b2, c2, d2);
        to_cols!(a3, b3, c3, d3);
        to_cols!(a4, b4, c4, d4);
        to_cols!(a5, b5, c5, d5);
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        qr!(a2, b2, c2, d2);
        qr!(a3, b3, c3, d3);
        qr!(a4, b4, c4, d4);
        qr!(a5, b5, c5, d5);
        to_rows!(a0, b0, c0, d0);
        to_rows!(a1, b1, c1, d1);
        to_rows!(a2, b2, c2, d2);
        to_rows!(a3, b3, c3, d3);
        to_rows!(a4, b4, c4, d4);
        to_rows!(a5, b5, c5, d5);
    }
    [
        [
            _mm256_add_epi32(a0, v[0]),
            _mm256_add_epi32(b0, v[1]),
            _mm256_add_epi32(c0, v[2]),
            _mm256_add_epi32(d0, ctrs[0]),
        ],
        [
            _mm256_add_epi32(a1, v[0]),
            _mm256_add_epi32(b1, v[1]),
            _mm256_add_epi32(c1, v[2]),
            _mm256_add_epi32(d1, ctrs[1]),
        ],
        [
            _mm256_add_epi32(a2, v[0]),
            _mm256_add_epi32(b2, v[1]),
            _mm256_add_epi32(c2, v[2]),
            _mm256_add_epi32(d2, ctrs[2]),
        ],
        [
            _mm256_add_epi32(a3, v[0]),
            _mm256_add_epi32(b3, v[1]),
            _mm256_add_epi32(c3, v[2]),
            _mm256_add_epi32(d3, ctrs[3]),
        ],
        [
            _mm256_add_epi32(a4, v[0]),
            _mm256_add_epi32(b4, v[1]),
            _mm256_add_epi32(c4, v[2]),
            _mm256_add_epi32(d4, ctrs[4]),
        ],
        [
            _mm256_add_epi32(a5, v[0]),
            _mm256_add_epi32(b5, v[1]),
            _mm256_add_epi32(c5, v[2]),
            _mm256_add_epi32(d5, ctrs[5]),
        ],
    ]
}

/// Two-quad (4-block) variant of [`rounds4`] — the OpenSSL 4x ladder tier
/// for 256..511-byte tails.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn rounds2(v: &[__m256i; 3], ctrs: &[__m256i; 2]) -> [[__m256i; 4]; 2] {
    let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctrs[0]);
    let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctrs[1]);
    for _ in 0..10 {
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        to_cols!(a0, b0, c0, d0);
        to_cols!(a1, b1, c1, d1);
        qr!(a0, b0, c0, d0);
        qr!(a1, b1, c1, d1);
        to_rows!(a0, b0, c0, d0);
        to_rows!(a1, b1, c1, d1);
    }
    [
        [
            _mm256_add_epi32(a0, v[0]),
            _mm256_add_epi32(b0, v[1]),
            _mm256_add_epi32(c0, v[2]),
            _mm256_add_epi32(d0, ctrs[0]),
        ],
        [
            _mm256_add_epi32(a1, v[0]),
            _mm256_add_epi32(b1, v[1]),
            _mm256_add_epi32(c1, v[2]),
            _mm256_add_epi32(d1, ctrs[1]),
        ],
    ]
}

/// Assemble one 64-byte block from finalized rows: `[a|b]` and `[c|d]`.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn emit_lo(a: __m256i, b: __m256i, block: usize) -> __m256i {
    match block {
        0 => _mm256_permute2f128_si256::<0x20>(a, b),
        _ => _mm256_permute2f128_si256::<0x31>(a, b),
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn emit_hi(c: __m256i, d: __m256i, block: usize) -> __m256i {
    match block {
        0 => _mm256_permute2f128_si256::<0x20>(c, d),
        _ => _mm256_permute2f128_si256::<0x31>(c, d),
    }
}

/// Generate `BATCH_BLOCKS` keystream blocks and XOR them into `buf`
/// (`buf.len() == BATCH_BLOCKS * BLOCK`), advancing the counter.
///
/// Counter wrap-around mirrors upstream wrapping semantics at u32.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn xor_batch8(state: &mut State, buf: *mut u8) {
    let v = rows(state);
    let base = state.words[12];
    let ctrs = [
        ctr_row(state, base, 0),
        ctr_row(state, base, 1),
        ctr_row(state, base, 2),
        ctr_row(state, base, 3),
    ];
    state.advance(8);
    let vs = rounds4(&v, &ctrs);

    let mut p = buf;
    for quad in &vs {
        let [a, b, c, d] = *quad;
        for blk in 0..2 {
            let lo = emit_lo(a, b, blk);
            let hi = emit_hi(c, d, blk);
            let pt_lo = _mm256_loadu_si256(p.cast());
            let pt_hi = _mm256_loadu_si256(p.add(32).cast());
            _mm256_storeu_si256(p.cast(), _mm256_xor_si256(pt_lo, lo));
            _mm256_storeu_si256(p.add(32).cast(), _mm256_xor_si256(pt_hi, hi));
            p = p.add(BLOCK);
        }
    }
}

/// Two-block (128-byte) batch for mid-size tails.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn xor_quad(state: &mut State, mut buf: *mut u8) {
    let v = rows(state);
    let c = ctr_row(state, state.words[12], 0);
    state.advance(2);
    let [a, b, cc, d] = rounds1(&v, c);
    for blk in 0..2 {
        let lo = emit_lo(a, b, blk);
        let hi = emit_hi(cc, d, blk);
        let pt_lo = _mm256_loadu_si256(buf.cast());
        let pt_hi = _mm256_loadu_si256(buf.add(32).cast());
        _mm256_storeu_si256(buf.cast(), _mm256_xor_si256(pt_lo, lo));
        _mm256_storeu_si256(buf.add(32).cast(), _mm256_xor_si256(pt_hi, hi));
        buf = buf.add(BLOCK);
    }
}

/// Four-block (256-byte) batch — 2 interleaved quads in one kernel call.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn xor_quad2(state: &mut State, mut buf: *mut u8) {
    let v = rows(state);
    let base = state.words[12];
    let ctrs = [ctr_row(state, base, 0), ctr_row(state, base, 1)];
    state.advance(4);
    let vs = rounds2(&v, &ctrs);
    for quad in &vs {
        let [a, b, cc, d] = *quad;
        for blk in 0..2 {
            let lo = emit_lo(a, b, blk);
            let hi = emit_hi(cc, d, blk);
            let pt_lo = _mm256_loadu_si256(buf.cast());
            let pt_hi = _mm256_loadu_si256(buf.add(32).cast());
            _mm256_storeu_si256(buf.cast(), _mm256_xor_si256(pt_lo, lo));
            _mm256_storeu_si256(buf.add(32).cast(), _mm256_xor_si256(pt_hi, hi));
            buf = buf.add(BLOCK);
        }
    }
}

/// One quad (blocks 0 and 1) from the current state, advancing by 2.
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn key_quad(state: &mut State) -> [__m256i; 4] {
    let v = rows(state);
    let c = ctr_row(state, state.words[12], 0);
    state.advance(2);
    rounds1(&v, c)
}

/// Fused prologue: blocks 0 and 1 in one quad call — block 0's first 32
/// bytes (the Poly1305 one-time key) to `key_out`, block 1's keystream
/// XORed into `b1` (a zeroed buffer yields the raw keystream).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn gen_key_xor2(state: &mut State, key_out: &mut [u8; 32], b1: &mut [u8; BLOCK]) {
    let [a, b, cc, d] = key_quad(state);
    // block 0 words 0..7 (bytes 0..31) = [a|b] lane 0
    _mm256_storeu_si256(
        key_out.as_mut_ptr().cast(),
        _mm256_permute2f128_si256::<0x20>(a, b),
    );
    // block 1 = [a|b|c|d] lane 1, xored into b1
    let p = b1.as_mut_ptr().cast::<__m256i>();
    _mm256_storeu_si256(
        p,
        _mm256_xor_si256(
            _mm256_loadu_si256(p),
            _mm256_permute2f128_si256::<0x31>(a, b),
        ),
    );
    _mm256_storeu_si256(
        p.add(1),
        _mm256_xor_si256(
            _mm256_loadu_si256(p.add(1)),
            _mm256_permute2f128_si256::<0x31>(cc, d),
        ),
    );
}

/// Fused prologue writing block 0's key and block 1's raw keystream.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn gen_key_ks(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8; BLOCK]) {
    let [a, b, cc, d] = key_quad(state);
    _mm256_storeu_si256(
        key_out.as_mut_ptr().cast(),
        _mm256_permute2f128_si256::<0x20>(a, b),
    );
    let p = ks.as_mut_ptr().cast::<__m256i>();
    _mm256_storeu_si256(p, _mm256_permute2f128_si256::<0x31>(a, b));
    _mm256_storeu_si256(p.add(1), _mm256_permute2f128_si256::<0x31>(cc, d));
}

/// Small-message fused op — same contract as the avx2 kernel's
/// `gen_ks_small` (block 0's first 32 bytes → one-time key, raw message
/// keystream blocks written to `ks`, one kernel call).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn gen_ks_small(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8]) {
    debug_assert!(ks.len() <= 3 * BLOCK && ks.len().is_multiple_of(BLOCK));
    if ks.is_empty() {
        let v = rows(state);
        let c = ctr_row(state, state.words[12], 0);
        state.advance(1);
        let [a, b, _, _] = rounds1(&v, c);
        _mm256_storeu_si256(
            key_out.as_mut_ptr().cast(),
            _mm256_permute2f128_si256::<0x20>(a, b),
        );
        return;
    }
    let v = rows(state);
    if ks.len() == BLOCK {
        let c = ctr_row(state, state.words[12], 0);
        state.advance(2);
        let [a, b, cc, d] = rounds1(&v, c);
        _mm256_storeu_si256(
            key_out.as_mut_ptr().cast(),
            _mm256_permute2f128_si256::<0x20>(a, b),
        );
        let p = ks.as_mut_ptr().cast::<__m256i>();
        _mm256_storeu_si256(p, _mm256_permute2f128_si256::<0x31>(a, b));
        _mm256_storeu_si256(p.add(1), _mm256_permute2f128_si256::<0x31>(cc, d));
    } else {
        let base = state.words[12];
        let ctrs = [ctr_row(state, base, 0), ctr_row(state, base, 1)];
        state.advance(4);
        let vs = rounds2(&v, &ctrs);
        let [a0, b0, c0, d0] = vs[0];
        _mm256_storeu_si256(
            key_out.as_mut_ptr().cast(),
            _mm256_permute2f128_si256::<0x20>(a0, b0),
        );
        let p = ks.as_mut_ptr().cast::<__m256i>();
        // block 1 = quad 0 lane 1, blocks 2/3 = quad 1
        _mm256_storeu_si256(p, _mm256_permute2f128_si256::<0x31>(a0, b0));
        _mm256_storeu_si256(p.add(1), _mm256_permute2f128_si256::<0x31>(c0, d0));
        let [a1, b1, c1, d1] = vs[1];
        if ks.len() > BLOCK {
            _mm256_storeu_si256(p.add(2), _mm256_permute2f128_si256::<0x20>(a1, b1));
            _mm256_storeu_si256(p.add(3), _mm256_permute2f128_si256::<0x20>(c1, d1));
        }
        if ks.len() > 2 * BLOCK {
            _mm256_storeu_si256(p.add(4), _mm256_permute2f128_si256::<0x31>(a1, b1));
            _mm256_storeu_si256(p.add(5), _mm256_permute2f128_si256::<0x31>(c1, d1));
        }
    }
}

// ── 16-block word-major zmm kernel (OpenSSL `ChaCha20_16x` shape) ──
//
// Word `w` of the 16 block states lives broadcast across the 16 dword lanes
// of register `x_w` (lane = block index), so the diagonal round needs NO
// shuffles at all — diagonals are just different register indices. The
// YMM quad kernels above pay 6 shuffles per double round (~25% of their
// instruction mix on Zen 4); this layout pays a single 16×16 dword
// transpose at the end (~80 shuffle ops per KiB, amortized to noise).

/// Full quarter round on word-major zmm registers.
macro_rules! qrz {
    ($a:ident, $b:ident, $c:ident, $d:ident) => {{
        $a = _mm512_add_epi32($a, $b);
        $d = _mm512_rol_epi32::<16>(_mm512_xor_si512($d, $a));
        $c = _mm512_add_epi32($c, $d);
        $b = _mm512_rol_epi32::<12>(_mm512_xor_si512($b, $c));
        $a = _mm512_add_epi32($a, $b);
        $d = _mm512_rol_epi32::<8>(_mm512_xor_si512($d, $a));
        $c = _mm512_add_epi32($c, $d);
        $b = _mm512_rol_epi32::<7>(_mm512_xor_si512($b, $c));
    }};
}

/// In-lane 4×4 dword transpose of four word-major registers: afterwards
/// `$w_j`'s 128-bit lane ℓ holds words 4g..4g+3 of block 4ℓ+j (g = group).
macro_rules! tr4z {
    ($w0:ident, $w1:ident, $w2:ident, $w3:ident) => {{
        let t0 = _mm512_unpacklo_epi32($w0, $w1);
        let t1 = _mm512_unpackhi_epi32($w0, $w1);
        let t2 = _mm512_unpacklo_epi32($w2, $w3);
        let t3 = _mm512_unpackhi_epi32($w2, $w3);
        $w0 = _mm512_unpacklo_epi64(t0, t2);
        $w1 = _mm512_unpackhi_epi64(t0, t2);
        $w2 = _mm512_unpacklo_epi64(t1, t3);
        $w3 = _mm512_unpackhi_epi64(t1, t3);
    }};
}

/// Generate 16 keystream blocks and XOR them into `buf`
/// (`buf.len() == 16 * BLOCK`), advancing the counter.
// NOTE: #[inline(never)] + explicit target_feature — inlined into the fused
// engine, the 16 live zmm state vectors (plus the Poly1305 zmm state) exceed
// LLVM's register budget and it spills the whole state to the stack every
// round (~950 stack movs in seal_ifma). A standalone function gets the full
// register file; the per-1024-byte call is noise next to the batch cost.
/// One double round on sixteen word-major zmm locals.
macro_rules! dr16 {
    (
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {{
        qrz!($x0, $x4, $x8, $x12);
        qrz!($x1, $x5, $x9, $x13);
        qrz!($x2, $x6, $x10, $x14);
        qrz!($x3, $x7, $x11, $x15);
        qrz!($x0, $x5, $x10, $x15);
        qrz!($x1, $x6, $x11, $x12);
        qrz!($x2, $x7, $x8, $x13);
        qrz!($x3, $x4, $x9, $x14);
    }};
}

/// XOR-store one assembled 16-word keystream block at `b` in `buf`.
macro_rules! xor_store_block {
    ($buf:expr, $b:expr, $ks:expr) => {{
        let p = $buf.add($b * BLOCK);
        _mm512_storeu_si512(
            p.cast(),
            _mm512_xor_si512(_mm512_loadu_si512(p.cast()), $ks),
        );
    }};
}

/// Emit the four blocks `j, 4+j, 8+j, 12+j` from the four word groups
/// `$a,$b,$c,$d`: after [`tr4z`], register `x_{4g+j}` holds words `4g..4g+3`
/// of block `4ℓ+j` in its 128-bit lane ℓ, so for fixed `j` a 4×4 transpose
/// of 128-bit lanes yields all four blocks. `vshufi32x4` does it in two
/// shuffles per block with immediate indices instead of the three
/// `vpermt2d` gathers (and two index vectors) the block-at-a-time gather
/// required.
macro_rules! emit_lane_group {
    ($buf:expr, $j:expr, $a:ident, $b:ident, $c:ident, $d:ident) => {{
        let p01_0 = _mm512_shuffle_i32x4::<0x44>($a, $b);
        let p01_1 = _mm512_shuffle_i32x4::<0xee>($a, $b);
        let p23_0 = _mm512_shuffle_i32x4::<0x44>($c, $d);
        let p23_1 = _mm512_shuffle_i32x4::<0xee>($c, $d);
        xor_store_block!($buf, $j, _mm512_shuffle_i32x4::<0x88>(p01_0, p23_0));
        xor_store_block!($buf, $j + 4, _mm512_shuffle_i32x4::<0xdd>(p01_0, p23_0));
        xor_store_block!($buf, $j + 8, _mm512_shuffle_i32x4::<0x88>(p01_1, p23_1));
        xor_store_block!($buf, $j + 12, _mm512_shuffle_i32x4::<0xdd>(p01_1, p23_1));
    }};
}

/// Feed-forward add ($bc = word broadcast closure, $ctr = original counter
/// row), 16×16 dword transpose, XOR into `buf`, store.
macro_rules! emit16 {
    (
        $buf:expr,
        $bc:expr,
        $ctr:expr,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {{
        $x0 = _mm512_add_epi32($x0, ($bc)(0));
        $x1 = _mm512_add_epi32($x1, ($bc)(1));
        $x2 = _mm512_add_epi32($x2, ($bc)(2));
        $x3 = _mm512_add_epi32($x3, ($bc)(3));
        $x4 = _mm512_add_epi32($x4, ($bc)(4));
        $x5 = _mm512_add_epi32($x5, ($bc)(5));
        $x6 = _mm512_add_epi32($x6, ($bc)(6));
        $x7 = _mm512_add_epi32($x7, ($bc)(7));
        $x8 = _mm512_add_epi32($x8, ($bc)(8));
        $x9 = _mm512_add_epi32($x9, ($bc)(9));
        $x10 = _mm512_add_epi32($x10, ($bc)(10));
        $x11 = _mm512_add_epi32($x11, ($bc)(11));
        $x12 = _mm512_add_epi32($x12, $ctr);
        $x13 = _mm512_add_epi32($x13, ($bc)(13));
        $x14 = _mm512_add_epi32($x14, ($bc)(14));
        $x15 = _mm512_add_epi32($x15, ($bc)(15));

        // 16×16 dword transpose: in-lane 4×4 per word group, then one
        // 4×4 lane transpose per word position.
        tr4z!($x0, $x1, $x2, $x3);
        tr4z!($x4, $x5, $x6, $x7);
        tr4z!($x8, $x9, $x10, $x11);
        tr4z!($x12, $x13, $x14, $x15);

        let buf = $buf;
        emit_lane_group!(buf, 0, $x0, $x4, $x8, $x12);
        emit_lane_group!(buf, 1, $x1, $x5, $x9, $x13);
        emit_lane_group!(buf, 2, $x2, $x6, $x10, $x14);
        emit_lane_group!(buf, 3, $x3, $x7, $x11, $x15);
    }};
}

/// Broadcast the state into word-major locals x0..x15 + the counter row.
/// x0..x15 ← the (already broadcast) originals o0..o15 with the counter
/// row from `ctr`. Register-to-register copies only — the rename is free.
macro_rules! reload16 {
    (
        $o0:ident,
        $o1:ident,
        $o2:ident,
        $o3:ident,
        $o4:ident,
        $o5:ident,
        $o6:ident,
        $o7:ident,
        $o8:ident,
        $o9:ident,
        $o10:ident,
        $o11:ident,
        $o12:ident,
        $o13:ident,
        $o14:ident,
        $o15:ident,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {
        let (mut $x0, mut $x1, mut $x2, mut $x3) = ($o0, $o1, $o2, $o3);
        let (mut $x4, mut $x5, mut $x6, mut $x7) = ($o4, $o5, $o6, $o7);
        let (mut $x8, mut $x9, mut $x10, mut $x11) = ($o8, $o9, $o10, $o11);
        let (mut $x12, mut $x13, mut $x14, mut $x15) = ($o12, $o13, $o14, $o15);
    };
}

/// emit16 variant taking the broadcast originals as registers (o12 = the
/// CURRENT iteration's counter row).
macro_rules! emit16o {
    (
        $buf:expr,
        $o0:ident,
        $o1:ident,
        $o2:ident,
        $o3:ident,
        $o4:ident,
        $o5:ident,
        $o6:ident,
        $o7:ident,
        $o8:ident,
        $o9:ident,
        $o10:ident,
        $o11:ident,
        $o12:ident,
        $o13:ident,
        $o14:ident,
        $o15:ident,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {{
        $x0 = _mm512_add_epi32($x0, $o0);
        $x1 = _mm512_add_epi32($x1, $o1);
        $x2 = _mm512_add_epi32($x2, $o2);
        $x3 = _mm512_add_epi32($x3, $o3);
        $x4 = _mm512_add_epi32($x4, $o4);
        $x5 = _mm512_add_epi32($x5, $o5);
        $x6 = _mm512_add_epi32($x6, $o6);
        $x7 = _mm512_add_epi32($x7, $o7);
        $x8 = _mm512_add_epi32($x8, $o8);
        $x9 = _mm512_add_epi32($x9, $o9);
        $x10 = _mm512_add_epi32($x10, $o10);
        $x11 = _mm512_add_epi32($x11, $o11);
        $x12 = _mm512_add_epi32($x12, $o12);
        $x13 = _mm512_add_epi32($x13, $o13);
        $x14 = _mm512_add_epi32($x14, $o14);
        $x15 = _mm512_add_epi32($x15, $o15);
        tr4z!($x0, $x1, $x2, $x3);
        tr4z!($x4, $x5, $x6, $x7);
        tr4z!($x8, $x9, $x10, $x11);
        tr4z!($x12, $x13, $x14, $x15);
        let buf = $buf;
        emit_lane_group!(buf, 0, $x0, $x4, $x8, $x12);
        emit_lane_group!(buf, 1, $x1, $x5, $x9, $x13);
        emit_lane_group!(buf, 2, $x2, $x6, $x10, $x14);
        emit_lane_group!(buf, 3, $x3, $x7, $x11, $x15);
    }};
}

// NOTE: no wrapping block — the `let` bindings must escape into the
// caller's scope (a `{{ }}` body would scope them to the block).
macro_rules! setup16 {
    (
        $state:expr,
        $w:ident,
        $bc:ident,
        $ctr:ident,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {
        let $w = $state.words;
        let $bc = |i: usize| _mm512_set1_epi32($w[i] as i32);
        // x12 lane L = base + L; the other words are uniform across lanes.
        let $ctr = _mm512_add_epi32(
            $bc(12),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        );
        $state.advance(16);
        let (mut $x0, mut $x1, mut $x2, mut $x3) = ($bc(0), $bc(1), $bc(2), $bc(3));
        let (mut $x4, mut $x5, mut $x6, mut $x7) = ($bc(4), $bc(5), $bc(6), $bc(7));
        let (mut $x8, mut $x9, mut $x10, mut $x11) = ($bc(8), $bc(9), $bc(10), $bc(11));
        let (mut $x12, mut $x13, mut $x14, mut $x15) = ($ctr, $bc(13), $bc(14), $bc(15));
    };
}

// NOTE: #[inline(never)] + explicit target_feature — inlined into the fused
// engine, the 16 live zmm state vectors (plus the Poly1305 zmm state) exceed
// LLVM's register budget and it spills the whole state to the stack every
// round (~950 stack movs in seal_ifma). A standalone function gets the full
// register file; the per-1024-byte call is noise next to the batch cost.
#[target_feature(enable = "avx512f")]
#[inline(never)]
pub(crate) unsafe fn xor_batch16(state: &mut State, buf: *mut u8) {
    setup16!(
        state, w, bcast, ctr, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    // Fully unrolled: the rolled loop's back-edge broke LLVM's scheduling
    // of the 16 independent register chains.
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    emit16!(
        buf, bcast, ctr, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
}

/// Compile-time scheduling fence. LLVM's machine scheduler reorders the
/// straight-line zmm arithmetic in a block and sunk all eight Poly1305
/// rounds after the ChaCha rounds, serializing two independent dependency
/// chains (and spilling the 1 KiB keystream to the stack in between). Tying
/// the live zmm state through an empty `inout` asm creates scheduling edges
/// that pin one Poly1305 round between consecutive ChaCha double rounds,
/// without emitting any instruction (the hardware sees no new dependency).
/// Zen 4 measurements: narrowing the operand list (x0..x3) or fencing one
/// side of the round is within noise; removing the fence lets LLVM cluster
/// all eight rounds after ChaCha (~7% slower).
macro_rules! sched_fence {
    ($($v:ident),+ $(,)?) => {
        core::arch::asm!(
            concat!("/* ", $("{", stringify!($v), "}"),+, "*/"),
            $($v = inout(zmm_reg) $v),+,
            options(nostack, preserves_flags),
        )
    };
}

/// Fused seal bulk: loops [`xor_batch16_fused_seal`]'s interleave over the
/// whole bulk region, keeping the Poly1305 H/powers and (via the macro
/// expansion) the cipher schedule entirely in registers across batches —
/// no per-batch call, state reload, or loop-branch in between. Covers
/// `[off, len)` in 1024-byte steps while `poly_off + 1024 <= off` (the MAC
/// only reads ciphertext written by earlier iterations).
///
/// Caller contract: `off`/`poly_off` 64-byte aligned, poly window cache
/// empty (`pending_blocks() == 0`).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline(never)]
pub(crate) unsafe fn xor_batch16_seal_bulk(
    state: &mut State,
    msg: *mut u8,
    mut off: usize,
    mut poly_off: usize,
    len: usize,
    poly: &mut crate::poly1305::ifma::IfmaPoly,
) -> (usize, usize) {
    use crate::poly1305::ifma::{load8, mul_reduce_add};

    poly.ensure_stream();
    let (mut h0, mut h1, mut h2) = (poly.h0, poly.h1, poly.h2);
    let (ra, rb, rc) = poly.r8_limbs();
    let (r0, r1, r2, s1, s2) = (
        _mm512_set1_epi64(ra as i64),
        _mm512_set1_epi64(rb as i64),
        _mm512_set1_epi64(rc as i64),
        _mm512_set1_epi64((20 * rb) as i64),
        _mm512_set1_epi64((20 * rc) as i64),
    );

    // Hoisted broadcast state: only the counter row changes per iteration.
    // (LLVM rematerializes these `o` registers into folded broadcast
    // load-ops instead of occupying 16 registers.)
    let w = state.words;
    let bcast = |i: usize| _mm512_set1_epi32(w[i] as i32);
    let (o0, o1, o2, o3) = (bcast(0), bcast(1), bcast(2), bcast(3));
    let (o4, o5, o6, o7) = (bcast(4), bcast(5), bcast(6), bcast(7));
    let (o8, o9, o10, o11) = (bcast(8), bcast(9), bcast(10), bcast(11));
    let (o13, o14, o15) = (bcast(13), bcast(14), bcast(15));
    let mut ctr = _mm512_add_epi32(
        bcast(12),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    );
    let sixteen = _mm512_set1_epi32(16);
    let mut iters = 0u32;

    while len - off >= 1024 && poly_off + 1024 <= off {
        let mut pptr = msg.add(poly_off);
        reload16!(
            o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, ctr, o13, o14, o15, x0, x1, x2, x3,
            x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );

        macro_rules! poly_round {
            () => {{
                let (t0, t1, t2) = load8(pptr, pptr.add(64));
                let (g0, g1, g2) = mul_reduce_add(h0, h1, h2, r0, r1, r2, s1, s2, t0, t1, t2);
                h0 = g0;
                h1 = g1;
                h2 = g2;
                pptr = pptr.add(128);
            }};
        }

        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        let _ = pptr;

        emit16o!(
            msg.add(off),
            o0,
            o1,
            o2,
            o3,
            o4,
            o5,
            o6,
            o7,
            o8,
            o9,
            o10,
            o11,
            ctr,
            o13,
            o14,
            o15,
            x0,
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15
        );
        off += 1024;
        poly_off += 1024;
        iters += 1;
        ctr = _mm512_add_epi32(ctr, sixteen);
    }

    state.advance(16u32.wrapping_mul(iters));
    poly.h0 = h0;
    poly.h1 = h1;
    poly.h2 = h2;
    (off, poly_off)
}

/// Fused open bulk: same interleave as [`xor_batch16_seal_bulk`], but the
/// MAC reads `[poly_off, poly_off + 1024)` — which overlaps the region THIS
/// call is about to overwrite. Sound because every poly load happens before
/// the terminal emit stores (in program order), and it never reads bytes
/// already overwritten by earlier calls (the cursor relation `poly_off >
/// off` is maintained by the engine's open prologue).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline(never)]
pub(crate) unsafe fn xor_batch16_open_bulk(
    state: &mut State,
    msg: *mut u8,
    mut off: usize,
    mut poly_off: usize,
    len: usize,
    poly: &mut crate::poly1305::ifma::IfmaPoly,
) -> (usize, usize) {
    use crate::poly1305::ifma::{load8, mul_reduce_add};

    poly.ensure_stream();
    let (mut h0, mut h1, mut h2) = (poly.h0, poly.h1, poly.h2);
    let (ra, rb, rc) = poly.r8_limbs();
    let (r0, r1, r2, s1, s2) = (
        _mm512_set1_epi64(ra as i64),
        _mm512_set1_epi64(rb as i64),
        _mm512_set1_epi64(rc as i64),
        _mm512_set1_epi64((20 * rb) as i64),
        _mm512_set1_epi64((20 * rc) as i64),
    );

    let w = state.words;
    let bcast = |i: usize| _mm512_set1_epi32(w[i] as i32);
    let (o0, o1, o2, o3) = (bcast(0), bcast(1), bcast(2), bcast(3));
    let (o4, o5, o6, o7) = (bcast(4), bcast(5), bcast(6), bcast(7));
    let (o8, o9, o10, o11) = (bcast(8), bcast(9), bcast(10), bcast(11));
    let (o13, o14, o15) = (bcast(13), bcast(14), bcast(15));
    let mut ctr = _mm512_add_epi32(
        bcast(12),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    );
    let sixteen = _mm512_set1_epi32(16);
    let mut iters = 0u32;

    while len - off >= 1024 && len - poly_off >= 1024 {
        let mut pptr = msg.add(poly_off);
        reload16!(
            o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, ctr, o13, o14, o15, x0, x1, x2, x3,
            x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );

        macro_rules! poly_round {
            () => {{
                let (t0, t1, t2) = load8(pptr, pptr.add(64));
                let (g0, g1, g2) = mul_reduce_add(h0, h1, h2, r0, r1, r2, s1, s2, t0, t1, t2);
                h0 = g0;
                h1 = g1;
                h2 = g2;
                pptr = pptr.add(128);
            }};
        }

        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        poly_round!();
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        let _ = pptr;

        emit16o!(
            msg.add(off),
            o0,
            o1,
            o2,
            o3,
            o4,
            o5,
            o6,
            o7,
            o8,
            o9,
            o10,
            o11,
            ctr,
            o13,
            o14,
            o15,
            x0,
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15
        );
        off += 1024;
        poly_off += 1024;
        iters += 1;
        ctr = _mm512_add_epi32(ctr, sixteen);
    }

    state.advance(16u32.wrapping_mul(iters));
    poly.h0 = h0;
    poly.h1 = h1;
    poly.h2 = h2;
    (off, poly_off)
}

// ── Fused medium-size kernels (512-byte quad batches + IFMA MAC) ──
//
// The 16-block fused loops above only engage once ≥ 1024 bytes remain past
// the engine prologue (message ≳ 2 KiB); below that the generic tail ran
// cipher and MAC serially — the dominant sub-2 KiB cost (see
// perf/1kib-gap-analysis.md). These kernels port BoringSSL's
// `chacha20_poly1305_seal_avx2` sub-batch shape: a cipher-ahead batch seeds
// a one-batch MAC lag, then 8-block quad rounds run with IFMA `mul_reduce`
// rounds woven between the double rounds, reading only ciphertext written
// by earlier batches (no store→load-forwarding hazards). A final partial
// batch stores through byte masks, so any tail length is covered without a
// scalar fallback.

/// One double round over four quads (8 blocks) — the [`rounds4`] loop body.
macro_rules! dr8q {
    (
        $a0:ident,
        $b0:ident,
        $c0:ident,
        $d0:ident,
        $a1:ident,
        $b1:ident,
        $c1:ident,
        $d1:ident,
        $a2:ident,
        $b2:ident,
        $c2:ident,
        $d2:ident,
        $a3:ident,
        $b3:ident,
        $c3:ident,
        $d3:ident
    ) => {{
        qr!($a0, $b0, $c0, $d0);
        qr!($a1, $b1, $c1, $d1);
        qr!($a2, $b2, $c2, $d2);
        qr!($a3, $b3, $c3, $d3);
        to_cols!($a0, $b0, $c0, $d0);
        to_cols!($a1, $b1, $c1, $d1);
        to_cols!($a2, $b2, $c2, $d2);
        to_cols!($a3, $b3, $c3, $d3);
        qr!($a0, $b0, $c0, $d0);
        qr!($a1, $b1, $c1, $d1);
        qr!($a2, $b2, $c2, $d2);
        qr!($a3, $b3, $c3, $d3);
        to_rows!($a0, $b0, $c0, $d0);
        to_rows!($a1, $b1, $c1, $d1);
        to_rows!($a2, $b2, $c2, $d2);
        to_rows!($a3, $b3, $c3, $d3);
    }};
}

/// 8-block quad rounds with up to eight IFMA poly rounds woven after
/// double-rounds 1..=8, then the feed-forward against the original row and
/// counter registers. `$n` (runtime, 0..=8) of the `$pr` slots fire; `$pr`
/// is the caller's poly-round macro (capturing `pptr`, `h0..h2` and the
/// hoisted power registers).
macro_rules! rounds8_fused {
    (
        $n:expr,
        $v0:expr,
        $v1:expr,
        $v2:expr,
        $pr:ident,
        $od0:expr,
        $od1:expr,
        $od2:expr,
        $od3:expr,
        $a0:ident,
        $b0:ident,
        $c0:ident,
        $d0:ident,
        $a1:ident,
        $b1:ident,
        $c1:ident,
        $d1:ident,
        $a2:ident,
        $b2:ident,
        $c2:ident,
        $d2:ident,
        $a3:ident,
        $b3:ident,
        $c3:ident,
        $d3:ident
    ) => {{
        let n = $n;
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 0 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 1 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 2 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 3 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 4 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 5 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 6 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        if n > 7 {
            $pr!();
        }
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        dr8q!(
            $a0, $b0, $c0, $d0, $a1, $b1, $c1, $d1, $a2, $b2, $c2, $d2, $a3, $b3, $c3, $d3
        );
        $a0 = _mm256_add_epi32($a0, $v0);
        $b0 = _mm256_add_epi32($b0, $v1);
        $c0 = _mm256_add_epi32($c0, $v2);
        $d0 = _mm256_add_epi32($d0, $od0);
        $a1 = _mm256_add_epi32($a1, $v0);
        $b1 = _mm256_add_epi32($b1, $v1);
        $c1 = _mm256_add_epi32($c1, $v2);
        $d1 = _mm256_add_epi32($d1, $od1);
        $a2 = _mm256_add_epi32($a2, $v0);
        $b2 = _mm256_add_epi32($b2, $v1);
        $c2 = _mm256_add_epi32($c2, $v2);
        $d2 = _mm256_add_epi32($d2, $od2);
        $a3 = _mm256_add_epi32($a3, $v0);
        $b3 = _mm256_add_epi32($b3, $v1);
        $c3 = _mm256_add_epi32($c3, $v2);
        $d3 = _mm256_add_epi32($d3, $od3);
    }};
}

/// Variable-quad variant of [`rounds8_fused`]: one double round per quad
/// list entry (`qr` row, `to_cols`, `qr`, `to_rows`), up to eight woven
/// `$pr` slots between the ten double rounds, then feed-forward. Used by
/// the 1..=2-quad direct tail so its MAC windows overlap the final blocks.
macro_rules! rounds_k_fused {
    (
        $n:expr,
        $v0:expr,
        $v1:expr,
        $v2:expr,
        $pr:ident,
        $(($a:ident, $b:ident, $c:ident, $d:ident, $ctr:ident)),+ $(,)?
    ) => {{
        let n = $n;
        macro_rules! drk {
            () => {{
                $(
                    qr!($a, $b, $c, $d);
                    to_cols!($a, $b, $c, $d);
                    qr!($a, $b, $c, $d);
                    to_rows!($a, $b, $c, $d);
                )+
            }};
        }
        drk!();
        if n > 0 {
            $pr!();
        }
        drk!();
        if n > 1 {
            $pr!();
        }
        drk!();
        if n > 2 {
            $pr!();
        }
        drk!();
        if n > 3 {
            $pr!();
        }
        drk!();
        if n > 4 {
            $pr!();
        }
        drk!();
        if n > 5 {
            $pr!();
        }
        drk!();
        if n > 6 {
            $pr!();
        }
        drk!();
        if n > 7 {
            $pr!();
        }
        drk!();
        drk!();
        $(
            $a = _mm256_add_epi32($a, $v0);
            $b = _mm256_add_epi32($b, $v1);
            $c = _mm256_add_epi32($c, $v2);
            $d = _mm256_add_epi32($d, $ctr);
        )+
    }};
}

/// XOR-store one 64-byte block (row registers of one quad, `lane` 0|1) with
/// `k` bytes written (`k == BLOCK`: plain stores; `k < BLOCK`: AVX-512VL
/// masked stores, so partial tails never touch memory past the message).
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn store_blk(
    buf: *mut u8,
    idx: usize,
    a: __m256i,
    b: __m256i,
    c: __m256i,
    d: __m256i,
    lane: usize,
    k: usize,
) {
    unsafe {
        let lo = emit_lo(a, b, lane);
        let hi = emit_hi(c, d, lane);
        let p = buf.add(idx * BLOCK);
        if k == BLOCK {
            _mm256_storeu_si256(p.cast(), _mm256_xor_si256(_mm256_loadu_si256(p.cast()), lo));
            _mm256_storeu_si256(
                p.add(32).cast(),
                _mm256_xor_si256(_mm256_loadu_si256(p.add(32).cast()), hi),
            );
        } else {
            let (k0, k1) = (k.min(32), k - k.min(32));
            if k0 > 0 {
                let m = ((1u64 << k0) - 1) as __mmask32;
                _mm256_mask_storeu_epi8(
                    p.cast(),
                    m,
                    _mm256_xor_si256(_mm256_loadu_si256(p.cast()), lo),
                );
            }
            if k1 > 0 {
                let m = ((1u64 << k1) - 1) as __mmask32;
                _mm256_mask_storeu_epi8(
                    p.add(32).cast(),
                    m,
                    _mm256_xor_si256(_mm256_loadu_si256(p.add(32).cast()), hi),
                );
            }
        }
    }
}

/// Raw-store one 64-byte block (row registers of one quad, `lane` 0|1) with
/// `k` bytes written: keystream without touching `buf` (`k < BLOCK` uses
/// AVX-512VL masked stores). Mirror of [`store_blk`] for the open direct path.
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
unsafe fn store_blk_raw(
    buf: *mut u8,
    idx: usize,
    a: __m256i,
    b: __m256i,
    c: __m256i,
    d: __m256i,
    lane: usize,
    k: usize,
) {
    unsafe {
        let lo = emit_lo(a, b, lane);
        let hi = emit_hi(c, d, lane);
        let p = buf.add(idx * BLOCK);
        if k == BLOCK {
            _mm256_storeu_si256(p.cast(), lo);
            _mm256_storeu_si256(p.add(32).cast(), hi);
        } else {
            let (k0, k1) = (k.min(32), k - k.min(32));
            if k0 > 0 {
                let m = ((1u64 << k0) - 1) as __mmask32;
                _mm256_mask_storeu_epi8(p.cast(), m, lo);
            }
            if k1 > 0 {
                let m = ((1u64 << k1) - 1) as __mmask32;
                _mm256_mask_storeu_epi8(p.add(32).cast(), m, hi);
            }
        }
    }
}

/// XOR-store both blocks of one finalized quad (128 bytes at `buf`).
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn store_quad(buf: *mut u8, a: __m256i, b: __m256i, c: __m256i, d: __m256i) {
    unsafe {
        store_blk(buf, 0, a, b, c, d, 0, BLOCK);
        store_blk(buf, 1, a, b, c, d, 1, BLOCK);
    }
}

/// XOR-store (or raw-store when `RAW`) `nfull` whole blocks plus a `k`-byte
/// masked partial block (`k < 64`) from four finalized quads, covering any
/// 1..=511-byte tail. The runtime `nfull` indexing forces a one-time
/// register spill — fine at once per message.
#[cfg_attr(not(debug_assertions), inline(always))]
#[allow(clippy::too_many_arguments)]
unsafe fn emit_partial<const RAW: bool>(
    buf: *mut u8,
    nfull: usize,
    k: usize,
    a0: __m256i,
    b0: __m256i,
    c0: __m256i,
    d0: __m256i,
    a1: __m256i,
    b1: __m256i,
    c1: __m256i,
    d1: __m256i,
    a2: __m256i,
    b2: __m256i,
    c2: __m256i,
    d2: __m256i,
    a3: __m256i,
    b3: __m256i,
    c3: __m256i,
    d3: __m256i,
) {
    let quads: [(__m256i, __m256i, __m256i, __m256i); 4] = [
        (a0, b0, c0, d0),
        (a1, b1, c1, d1),
        (a2, b2, c2, d2),
        (a3, b3, c3, d3),
    ];
    for b in 0..nfull {
        let (a, bb, c, d) = quads[b / 2];
        unsafe {
            if RAW {
                store_blk_raw(buf, b, a, bb, c, d, b % 2, BLOCK);
            } else {
                store_blk(buf, b, a, bb, c, d, b % 2, BLOCK);
            }
        }
    }
    if k > 0 {
        let (a, bb, c, d) = quads[nfull / 2];
        unsafe {
            if RAW {
                store_blk_raw(buf, nfull, a, bb, c, d, nfull % 2, k);
            } else {
                store_blk(buf, nfull, a, bb, c, d, nfull % 2, k);
            }
        }
    }
}

/// Fused medium-size seal (requires AVX-512F+VL+IFMA at runtime).
///
/// Phase A encrypts one 512-byte batch ahead (seeding the one-batch MAC lag
/// BoringSSL's assembly uses), the cached MAC blocks are folded against
/// already-written ciphertext, and a final partial batch runs the quad
/// rounds with the remaining IFMA MAC rounds woven between the double
/// rounds. Its last block stores through a byte mask, so any tail length is
/// covered without a scalar fallback; the counter advances by the blocks
/// actually stored.
///
/// Caller contract (engine-maintained): `off < len`, `poly_off <= off`, the
/// whole-block cache is a multiple of 4, and the MAC stream sits at a
/// 64-byte boundary at `poly_off`.
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
pub(crate) unsafe fn seal_medium(
    state: &mut State,
    msg: *mut u8,
    mut off: usize,
    mut poly_off: usize,
    len: usize,
    poly: &mut crate::poly1305::ifma::IfmaPoly,
) -> (usize, usize) {
    use crate::poly1305::{
        Backend,
        ifma::{load8, mul_reduce},
    };

    // Phase A: cipher-ahead.
    if len - off >= 512 {
        unsafe { xor_batch8(state, msg.add(off)) };
        off += 512;
    }

    // Fold the cached half/whole group so the fused rounds below load
    // straight off the message buffer. The pairing window must already be
    // ciphertext — written by the prologue or phase A — hence the `<= off`
    // guard (without phase A there is nothing fresh to pair with; the
    // generic tail folds the cache instead).
    match poly.pending_blocks() {
        4 if poly_off + 64 <= off => {
            poly.absorb_blocks(unsafe { core::slice::from_raw_parts(msg.add(poly_off), 64) });
            poly_off += 64;
        },
        8 => {
            poly.absorb_blocks(unsafe { core::slice::from_raw_parts(msg.add(poly_off), 0) });
        },
        _ => {},
    }
    // Create the streaming state (r^8 powers) up front: the key-power
    // computation is independent of the cipher, so out-of-order execution
    // hides it under the kernel rounds below instead of sitting serially
    // between the cipher and the first MAC fold.
    poly.ensure_stream();

    let r = len - off;
    if r == 0 {
        return (off, poly_off);
    }
    let nfull = r / BLOCK;
    let k = r % BLOCK;
    let blocks = nfull + usize::from(k > 0);
    let rounds = ((off - poly_off) / 128).min((len - poly_off) / 128).min(8);
    // Below ~3 stored blocks the cascade tail beats an 8-block computation
    // with most of its results discarded.
    if r < 192 && rounds == 0 {
        return (off, poly_off);
    }
    // SAFETY: stream ensured above.
    let (mut h0, mut h1, mut h2, r0, r1, r2, s1, s2) = {
        let (ra, rb, rc) = poly.r8_limbs();
        (
            poly.h0,
            poly.h1,
            poly.h2,
            _mm512_set1_epi64(ra as i64),
            _mm512_set1_epi64(rb as i64),
            _mm512_set1_epi64(rc as i64),
            _mm512_set1_epi64((20 * rb) as i64),
            _mm512_set1_epi64((20 * rc) as i64),
        )
    };
    let v = rows(state);
    let mut pptr = msg.add(poly_off);
    macro_rules! pr {
        () => {{
            let (g0, g1, g2) = mul_reduce(h0, h1, h2, r0, r1, r2, s1, s2);
            let (t0, t1, t2) = load8(pptr, pptr.add(64));
            h0 = _mm512_add_epi64(g0, t0);
            h1 = _mm512_add_epi64(g1, t1);
            h2 = _mm512_add_epi64(g2, t2);
            pptr = pptr.add(128);
        }};
    }
    let base = state.words[12];
    state.advance(blocks as u32);
    if blocks <= 4 {
        let out = msg.add(off);
        if blocks <= 2 {
            let ctr = ctr_row(state, base, 0);
            let (mut a, mut b, mut c, mut d) = (v[0], v[1], v[2], ctr);
            rounds_k_fused!(rounds, v[0], v[1], v[2], pr, (a, b, c, d, ctr));
            unsafe {
                for i in 0..nfull {
                    store_blk(out, i, a, b, c, d, i % 2, BLOCK);
                }
                if k > 0 {
                    store_blk(out, nfull, a, b, c, d, nfull % 2, k);
                }
            }
        } else {
            let ctr0 = ctr_row(state, base, 0);
            let ctr1 = ctr_row(state, base, 1);
            let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctr0);
            let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctr1);
            rounds_k_fused!(
                rounds,
                v[0],
                v[1],
                v[2],
                pr,
                (a0, b0, c0, d0, ctr0),
                (a1, b1, c1, d1, ctr1)
            );
            unsafe {
                for i in 0..nfull {
                    let (a, b, c, d) = if i < 2 {
                        (a0, b0, c0, d0)
                    } else {
                        (a1, b1, c1, d1)
                    };
                    store_blk(out, i, a, b, c, d, i % 2, BLOCK);
                }
                if k > 0 {
                    let (a, b, c, d) = if nfull < 2 {
                        (a0, b0, c0, d0)
                    } else {
                        (a1, b1, c1, d1)
                    };
                    store_blk(out, nfull, a, b, c, d, nfull % 2, k);
                }
            }
        }
        let _ = pptr;
    } else {
        let od0 = ctr_row(state, base, 0);
        let od1 = ctr_row(state, base, 1);
        let od2 = ctr_row(state, base, 2);
        let od3 = ctr_row(state, base, 3);
        let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], od0);
        let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], od1);
        let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], od2);
        let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], od3);
        rounds8_fused!(
            rounds, v[0], v[1], v[2], pr, od0, od1, od2, od3, a0, b0, c0, d0, a1, b1, c1, d1, a2,
            b2, c2, d2, a3, b3, c3, d3
        );
        let _ = pptr;
        emit_partial::<false>(
            msg.add(off),
            nfull,
            k,
            a0,
            b0,
            c0,
            d0,
            a1,
            b1,
            c1,
            d1,
            a2,
            b2,
            c2,
            d2,
            a3,
            b3,
            c3,
            d3,
        );
    }
    off = len;
    poly_off += 128 * rounds;
    poly.h0 = h0;
    poly.h1 = h1;
    poly.h2 = h2;
    (off, poly_off)
}

/// Fused medium-size open (requires AVX-512F+VL+IFMA at runtime). The MAC
/// leads (loads pristine ciphertext before the xor cursor reaches it), so
/// the steady iterations have no ordering hazards at all: poly rounds woven
/// into the cipher rounds load windows at/past `off` that this iteration's
/// stores only touch afterwards. When the MAC runs dry before the cipher,
/// its 64-aligned bulk is absorbed wholesale and plain 8-block batches
/// finish the encryption; a masked partial batch covers the tail.
///
/// Caller contract: `poly_off >= off`, whole-block cache `% 4 == 0`, MAC
/// stream at a 64-byte boundary at `poly_off`.
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
pub(crate) unsafe fn open_medium(
    state: &mut State,
    msg: *mut u8,
    mut off: usize,
    mut poly_off: usize,
    len: usize,
    poly: &mut crate::poly1305::ifma::IfmaPoly,
) -> (usize, usize) {
    use crate::poly1305::{
        Backend,
        ifma::{load8, mul_reduce},
    };

    // Fold the cached half/whole group; the pairing window is pristine
    // ciphertext (the MAC leads the xor cursor).
    match poly.pending_blocks() {
        4 if poly_off + 64 <= len => {
            poly.absorb_blocks(unsafe { core::slice::from_raw_parts(msg.add(poly_off), 64) });
            poly_off += 64;
        },
        8 => {
            poly.absorb_blocks(unsafe { core::slice::from_raw_parts(msg.add(poly_off), 0) });
        },
        _ => {},
    }
    // See seal_medium: create the streaming state up front so the r^8
    // powers overlap the cipher rounds.
    poly.ensure_stream();

    // SAFETY: stream ensured above.
    let (mut h0, mut h1, mut h2, r0, r1, r2, s1, s2) = {
        let (ra, rb, rc) = poly.r8_limbs();
        (
            poly.h0,
            poly.h1,
            poly.h2,
            _mm512_set1_epi64(ra as i64),
            _mm512_set1_epi64(rb as i64),
            _mm512_set1_epi64(rc as i64),
            _mm512_set1_epi64((20 * rb) as i64),
            _mm512_set1_epi64((20 * rc) as i64),
        )
    };
    let v = rows(state);
    let mut pptr = msg.add(poly_off);
    macro_rules! pr {
        () => {{
            let (g0, g1, g2) = mul_reduce(h0, h1, h2, r0, r1, r2, s1, s2);
            let (t0, t1, t2) = load8(pptr, pptr.add(64));
            h0 = _mm512_add_epi64(g0, t0);
            h1 = _mm512_add_epi64(g1, t1);
            h2 = _mm512_add_epi64(g2, t2);
            pptr = pptr.add(128);
        }};
    }

    // Steady fused iterations: 4 MAC windows (512 bytes) per 512 cipher
    // bytes, 1:1 like the 16-block loop. Each iteration is self-covering:
    // its loads ([poly_off, poly_off+512)) precede its stores
    // ([off, off+512)) in program order, and everything the stores touch
    // below `poly_off` was absorbed by earlier iterations — so the MAC
    // never reads decrypted bytes. `pptr` stays in lockstep with `poly_off`.
    while len - off >= 512 && len - poly_off >= 512 {
        let base = state.words[12];
        let od0 = ctr_row(state, base, 0);
        let od1 = ctr_row(state, base, 1);
        let od2 = ctr_row(state, base, 2);
        let od3 = ctr_row(state, base, 3);
        state.advance(8);
        let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], od0);
        let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], od1);
        let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], od2);
        let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], od3);
        rounds8_fused!(
            4, v[0], v[1], v[2], pr, od0, od1, od2, od3, a0, b0, c0, d0, a1, b1, c1, d1, a2, b2,
            c2, d2, a3, b3, c3, d3
        );
        unsafe {
            store_quad(msg.add(off), a0, b0, c0, d0);
            store_quad(msg.add(off + 128), a1, b1, c1, d1);
            store_quad(msg.add(off + 256), a2, b2, c2, d2);
            store_quad(msg.add(off + 384), a3, b3, c3, d3);
        }
        off += 512;
        poly_off += 512;
    }

    // Partial tail batch. Open-side ordering invariant: the xor cursor may
    // only cross a byte AFTER the MAC absorbed it, so this batch's stores
    // stop at the MAC coverage boundary `poly_off + 128·rounds` (everything
    // in [off, poly_off) was absorbed by earlier rounds). A mid-batch stop
    // must land on a block boundary — the engine tail continues the cipher
    // from `off` with the block counter — so a masked partial store is only
    // legal when it ends the message; anything else is left to the tail,
    // which absorbs before it xors.
    let r = len - off;
    if r > 0 && r <= 512 {
        let rounds = ((len - poly_off) / 128).min(4);
        let stored_end = (poly_off + 128 * rounds).min(len);
        if stored_end - off >= 384 || rounds > 0 {
            // Re-sync after the steady loop advanced pptr per iteration.
            pptr = msg.add(poly_off);
            let stored = stored_end - off;
            let k = if stored_end == len {
                stored % BLOCK
            } else {
                0
            };
            let nfull = stored / BLOCK;
            let blocks = nfull + usize::from(k > 0);
            let base = state.words[12];
            state.advance(blocks as u32);
            if blocks <= 4 {
                let out = msg.add(off);
                if blocks <= 2 {
                    let ctr = ctr_row(state, base, 0);
                    let (mut a, mut b, mut c, mut d) = (v[0], v[1], v[2], ctr);
                    rounds_k_fused!(rounds, v[0], v[1], v[2], pr, (a, b, c, d, ctr));
                    unsafe {
                        for i in 0..nfull {
                            store_blk(out, i, a, b, c, d, i % 2, BLOCK);
                        }
                        if k > 0 {
                            store_blk(out, nfull, a, b, c, d, nfull % 2, k);
                        }
                    }
                } else {
                    let ctr0 = ctr_row(state, base, 0);
                    let ctr1 = ctr_row(state, base, 1);
                    let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctr0);
                    let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctr1);
                    rounds_k_fused!(
                        rounds,
                        v[0],
                        v[1],
                        v[2],
                        pr,
                        (a0, b0, c0, d0, ctr0),
                        (a1, b1, c1, d1, ctr1)
                    );
                    unsafe {
                        for i in 0..nfull {
                            let (a, b, c, d) = if i < 2 {
                                (a0, b0, c0, d0)
                            } else {
                                (a1, b1, c1, d1)
                            };
                            store_blk(out, i, a, b, c, d, i % 2, BLOCK);
                        }
                        if k > 0 {
                            let (a, b, c, d) = if nfull < 2 {
                                (a0, b0, c0, d0)
                            } else {
                                (a1, b1, c1, d1)
                            };
                            store_blk(out, nfull, a, b, c, d, nfull % 2, k);
                        }
                    }
                }
            } else {
                let od0 = ctr_row(state, base, 0);
                let od1 = ctr_row(state, base, 1);
                let od2 = ctr_row(state, base, 2);
                let od3 = ctr_row(state, base, 3);
                let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], od0);
                let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], od1);
                let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], od2);
                let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], od3);
                rounds8_fused!(
                    rounds, v[0], v[1], v[2], pr, od0, od1, od2, od3, a0, b0, c0, d0, a1, b1, c1,
                    d1, a2, b2, c2, d2, a3, b3, c3, d3
                );
                emit_partial::<false>(
                    msg.add(off),
                    nfull,
                    k,
                    a0,
                    b0,
                    c0,
                    d0,
                    a1,
                    b1,
                    c1,
                    d1,
                    a2,
                    b2,
                    c2,
                    d2,
                    a3,
                    b3,
                    c3,
                    d3,
                );
            }
            off += nfull * BLOCK + k;
            poly_off += 128 * rounds;
        }
    }
    // pptr's final increment (inside `pr`) has no later consumer.
    let _ = pptr;

    poly.h0 = h0;
    poly.h1 = h1;
    poly.h2 = h2;
    (off, poly_off)
}

// ── Whole-message direct seal (16-block zmm batches from counter 0) ──
//
// The engine's generic prologue pays a serialized 2-block key kernel
// (gen_key_xor2) before any bulk kernel; below 2 KiB the medium path adds
// another quad batch, and with no ciphertext lag the MAC runs fully serial
// after the cipher. Here kernel 1 derives the Poly1305 key from block 0
// AND encrypts blocks 1..=15 (masked partial store for the final block);
// messages past 960 bytes continue with fused 16-block zmm batches
// (`fused16_run`) weaving up to eight IFMA MAC rounds between the double
// rounds, then a quad tail covering the last < 1024 bytes.

/// emit16 variant for kernel 1: block 0 goes (raw keystream) to `key64`,
/// blocks `1..=n1` XOR-store at `(b-1)*BLOCK`, plus a `k1`-byte masked
/// partial at block `n1+1` — runtime `n1`/`k1`, so any length ≤ 15 blocks
/// is covered by the single kernel.
macro_rules! emit16k {
    (
        $buf:expr,
        $key64:expr,
        $bc:expr,
        $ctr:expr,
        $n1:expr,
        $k1:expr,
        $raw:expr,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {{
        $x0 = _mm512_add_epi32($x0, ($bc)(0));
        $x1 = _mm512_add_epi32($x1, ($bc)(1));
        $x2 = _mm512_add_epi32($x2, ($bc)(2));
        $x3 = _mm512_add_epi32($x3, ($bc)(3));
        $x4 = _mm512_add_epi32($x4, ($bc)(4));
        $x5 = _mm512_add_epi32($x5, ($bc)(5));
        $x6 = _mm512_add_epi32($x6, ($bc)(6));
        $x7 = _mm512_add_epi32($x7, ($bc)(7));
        $x8 = _mm512_add_epi32($x8, ($bc)(8));
        $x9 = _mm512_add_epi32($x9, ($bc)(9));
        $x10 = _mm512_add_epi32($x10, ($bc)(10));
        $x11 = _mm512_add_epi32($x11, ($bc)(11));
        $x12 = _mm512_add_epi32($x12, $ctr);
        $x13 = _mm512_add_epi32($x13, ($bc)(13));
        $x14 = _mm512_add_epi32($x14, ($bc)(14));
        $x15 = _mm512_add_epi32($x15, ($bc)(15));

        tr4z!($x0, $x1, $x2, $x3);
        tr4z!($x4, $x5, $x6, $x7);
        tr4z!($x8, $x9, $x10, $x11);
        tr4z!($x12, $x13, $x14, $x15);

        let buf = $buf;
        let key64 = $key64;
        let n1 = $n1;
        let k1 = $k1;
        let raw: bool = $raw;
        macro_rules! emitk {
            ($idx: expr,$ks: expr) => {{
                let block = $ks;
                let b: usize = $idx;
                if b == 0 {
                    _mm512_storeu_si512(key64.as_mut_ptr().cast(), block);
                } else {
                    let bi = b - 1;
                    let p = buf.add(bi * BLOCK);
                    if bi < n1 {
                        if raw {
                            _mm512_storeu_si512(p.cast(), block);
                        } else {
                            _mm512_storeu_si512(
                                p.cast(),
                                _mm512_xor_si512(_mm512_loadu_si512(p.cast()), block),
                            );
                        }
                    } else if bi == n1 && k1 > 0 {
                        let m = ((1u64 << k1) - 1) as __mmask64;
                        if raw {
                            _mm512_mask_storeu_epi8(p.cast(), m, block);
                        } else {
                            _mm512_mask_storeu_epi8(
                                p.cast(),
                                m,
                                _mm512_xor_si512(_mm512_loadu_si512(p.cast()), block),
                            );
                        }
                    }
                }
            }};
        }
        macro_rules! lane_group_k {
            ($j: expr,$a: ident,$b: ident,$c: ident,$d: ident) => {{
                let p01_0 = _mm512_shuffle_i32x4::<0x44>($a, $b);
                let p01_1 = _mm512_shuffle_i32x4::<0xee>($a, $b);
                let p23_0 = _mm512_shuffle_i32x4::<0x44>($c, $d);
                let p23_1 = _mm512_shuffle_i32x4::<0xee>($c, $d);
                emitk!($j, _mm512_shuffle_i32x4::<0x88>(p01_0, p23_0));
                emitk!($j + 4, _mm512_shuffle_i32x4::<0xdd>(p01_0, p23_0));
                emitk!($j + 8, _mm512_shuffle_i32x4::<0x88>(p01_1, p23_1));
                emitk!($j + 12, _mm512_shuffle_i32x4::<0xdd>(p01_1, p23_1));
            }};
        }
        lane_group_k!(0, $x0, $x4, $x8, $x12);
        lane_group_k!(1, $x1, $x5, $x9, $x13);
        lane_group_k!(2, $x2, $x6, $x10, $x14);
        lane_group_k!(3, $x3, $x7, $x11, $x15);
    }};
}

/// Feed-forward, transpose, and store all sixteen blocks from the broadcast
/// originals (`$o12` is the current counter row). `$raw` stores keystream
/// directly instead of XORing into the buffer.
macro_rules! emit16x {
    (
        $buf:expr,
        $raw:expr,
        $o0:ident,
        $o1:ident,
        $o2:ident,
        $o3:ident,
        $o4:ident,
        $o5:ident,
        $o6:ident,
        $o7:ident,
        $o8:ident,
        $o9:ident,
        $o10:ident,
        $o11:ident,
        $o12:ident,
        $o13:ident,
        $o14:ident,
        $o15:ident,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {{
        $x0 = _mm512_add_epi32($x0, $o0);
        $x1 = _mm512_add_epi32($x1, $o1);
        $x2 = _mm512_add_epi32($x2, $o2);
        $x3 = _mm512_add_epi32($x3, $o3);
        $x4 = _mm512_add_epi32($x4, $o4);
        $x5 = _mm512_add_epi32($x5, $o5);
        $x6 = _mm512_add_epi32($x6, $o6);
        $x7 = _mm512_add_epi32($x7, $o7);
        $x8 = _mm512_add_epi32($x8, $o8);
        $x9 = _mm512_add_epi32($x9, $o9);
        $x10 = _mm512_add_epi32($x10, $o10);
        $x11 = _mm512_add_epi32($x11, $o11);
        $x12 = _mm512_add_epi32($x12, $o12);
        $x13 = _mm512_add_epi32($x13, $o13);
        $x14 = _mm512_add_epi32($x14, $o14);
        $x15 = _mm512_add_epi32($x15, $o15);
        tr4z!($x0, $x1, $x2, $x3);
        tr4z!($x4, $x5, $x6, $x7);
        tr4z!($x8, $x9, $x10, $x11);
        tr4z!($x12, $x13, $x14, $x15);
        let buf = $buf;
        let raw: bool = $raw;
        macro_rules! store_blk17 {
            ($idx: expr,$ks: expr) => {{
                let ks = $ks;
                let p = buf.add($idx * BLOCK);
                if raw {
                    _mm512_storeu_si512(p.cast(), ks);
                } else {
                    _mm512_storeu_si512(
                        p.cast(),
                        _mm512_xor_si512(_mm512_loadu_si512(p.cast()), ks),
                    );
                }
            }};
        }
        macro_rules! lane_group {
            ($j: expr,$a: ident,$b: ident,$c: ident,$d: ident) => {{
                let p01_0 = _mm512_shuffle_i32x4::<0x44>($a, $b);
                let p01_1 = _mm512_shuffle_i32x4::<0xee>($a, $b);
                let p23_0 = _mm512_shuffle_i32x4::<0x44>($c, $d);
                let p23_1 = _mm512_shuffle_i32x4::<0xee>($c, $d);
                store_blk17!($j, _mm512_shuffle_i32x4::<0x88>(p01_0, p23_0));
                store_blk17!($j + 4, _mm512_shuffle_i32x4::<0xdd>(p01_0, p23_0));
                store_blk17!($j + 8, _mm512_shuffle_i32x4::<0x88>(p01_1, p23_1));
                store_blk17!($j + 12, _mm512_shuffle_i32x4::<0xdd>(p01_1, p23_1));
            }};
        }
        lane_group!(0, $x0, $x4, $x8, $x12);
        lane_group!(1, $x1, $x5, $x9, $x13);
        lane_group!(2, $x2, $x6, $x10, $x14);
        lane_group!(3, $x3, $x7, $x11, $x15);
    }};
}

/// Partial 16-block store from broadcast originals: writes `nfull` whole
/// blocks plus a `k`-byte masked partial block (if `k > 0`); `$raw` stores
/// keystream instead of XORing. Used by the final 9..=16-block direct batch.
macro_rules! emit16p {
    (
        $buf:expr,
        $nfull:expr,
        $k:expr,
        $raw:expr,
        $o0:ident,
        $o1:ident,
        $o2:ident,
        $o3:ident,
        $o4:ident,
        $o5:ident,
        $o6:ident,
        $o7:ident,
        $o8:ident,
        $o9:ident,
        $o10:ident,
        $o11:ident,
        $o12:ident,
        $o13:ident,
        $o14:ident,
        $o15:ident,
        $x0:ident,
        $x1:ident,
        $x2:ident,
        $x3:ident,
        $x4:ident,
        $x5:ident,
        $x6:ident,
        $x7:ident,
        $x8:ident,
        $x9:ident,
        $x10:ident,
        $x11:ident,
        $x12:ident,
        $x13:ident,
        $x14:ident,
        $x15:ident
    ) => {{
        $x0 = _mm512_add_epi32($x0, $o0);
        $x1 = _mm512_add_epi32($x1, $o1);
        $x2 = _mm512_add_epi32($x2, $o2);
        $x3 = _mm512_add_epi32($x3, $o3);
        $x4 = _mm512_add_epi32($x4, $o4);
        $x5 = _mm512_add_epi32($x5, $o5);
        $x6 = _mm512_add_epi32($x6, $o6);
        $x7 = _mm512_add_epi32($x7, $o7);
        $x8 = _mm512_add_epi32($x8, $o8);
        $x9 = _mm512_add_epi32($x9, $o9);
        $x10 = _mm512_add_epi32($x10, $o10);
        $x11 = _mm512_add_epi32($x11, $o11);
        $x12 = _mm512_add_epi32($x12, $o12);
        $x13 = _mm512_add_epi32($x13, $o13);
        $x14 = _mm512_add_epi32($x14, $o14);
        $x15 = _mm512_add_epi32($x15, $o15);
        tr4z!($x0, $x1, $x2, $x3);
        tr4z!($x4, $x5, $x6, $x7);
        tr4z!($x8, $x9, $x10, $x11);
        tr4z!($x12, $x13, $x14, $x15);
        let buf = $buf;
        let n = $nfull;
        let k = $k;
        let raw: bool = $raw;
        macro_rules! store_blk16 {
            ($idx: expr,$ks: expr) => {{
                let ks = $ks;
                let i: usize = $idx;
                let p = buf.add(i * BLOCK);
                if i < n {
                    if raw {
                        _mm512_storeu_si512(p.cast(), ks);
                    } else {
                        _mm512_storeu_si512(
                            p.cast(),
                            _mm512_xor_si512(_mm512_loadu_si512(p.cast()), ks),
                        );
                    }
                } else if i == n && k > 0 {
                    let m = ((1u64 << k) - 1) as __mmask64;
                    if raw {
                        _mm512_mask_storeu_epi8(p.cast(), m, ks);
                    } else {
                        _mm512_mask_storeu_epi8(
                            p.cast(),
                            m,
                            _mm512_xor_si512(_mm512_loadu_si512(p.cast()), ks),
                        );
                    }
                }
            }};
        }
        macro_rules! lane_group_p {
            ($j: expr,$a: ident,$b: ident,$c: ident,$d: ident) => {{
                let p01_0 = _mm512_shuffle_i32x4::<0x44>($a, $b);
                let p01_1 = _mm512_shuffle_i32x4::<0xee>($a, $b);
                let p23_0 = _mm512_shuffle_i32x4::<0x44>($c, $d);
                let p23_1 = _mm512_shuffle_i32x4::<0xee>($c, $d);
                store_blk16!($j, _mm512_shuffle_i32x4::<0x88>(p01_0, p23_0));
                store_blk16!($j + 4, _mm512_shuffle_i32x4::<0xdd>(p01_0, p23_0));
                store_blk16!($j + 8, _mm512_shuffle_i32x4::<0x88>(p01_1, p23_1));
                store_blk16!($j + 12, _mm512_shuffle_i32x4::<0xdd>(p01_1, p23_1));
            }};
        }
        lane_group_p!(0, $x0, $x4, $x8, $x12);
        lane_group_p!(1, $x1, $x5, $x9, $x13);
        lane_group_p!(2, $x2, $x6, $x10, $x14);
        lane_group_p!(3, $x3, $x7, $x11, $x15);
    }};
}

/// Kernel-1 prefix for messages past the direct bands: block 0's first
/// 32 bytes → `key_out`, raw keystream blocks 1..=n → `ks`
/// (`ks.len() == n * BLOCK`, 1..=15). Advances the counter by n + 1.
#[target_feature(enable = "avx512f")]
#[inline(never)]
pub(crate) unsafe fn gen_key_ks_prefix(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8]) {
    debug_assert!(!ks.is_empty() && ks.len() <= 15 * BLOCK && ks.len().is_multiple_of(BLOCK));
    let mut key64 = [0u8; 64];
    unsafe { seal_direct_k1::<true>(state, ks.as_mut_ptr(), &mut key64, ks.len() / BLOCK, 0) };
    key_out.copy_from_slice(&key64[..32]);
}

/// Kernel 1 of [`seal_direct`]: 16 blocks from the initial counter; block
/// 0 → `key64` (raw keystream), blocks `1..=n1` (+`k1` partial) → message.
/// Advances the counter by the blocks actually stored.
#[target_feature(enable = "avx512f")]
#[inline(never)]
unsafe fn seal_direct_k1<const RAW: bool>(
    state: &mut State,
    msg: *mut u8,
    key64: &mut [u8; 64],
    n1: usize,
    k1: usize,
) {
    let w = state.words;
    let bcast = |i: usize| _mm512_set1_epi32(w[i] as i32);
    let ctr = _mm512_add_epi32(
        bcast(12),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    );
    let (mut x0, mut x1, mut x2, mut x3) = (bcast(0), bcast(1), bcast(2), bcast(3));
    let (mut x4, mut x5, mut x6, mut x7) = (bcast(4), bcast(5), bcast(6), bcast(7));
    let (mut x8, mut x9, mut x10, mut x11) = (bcast(8), bcast(9), bcast(10), bcast(11));
    let (mut x12, mut x13, mut x14, mut x15) = (ctr, bcast(13), bcast(14), bcast(15));
    state.words[12] = 1 + n1 as u32 + u32::from(k1 > 0);
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    dr16!(
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    );
    emit16k!(
        msg, key64, bcast, ctr, n1, k1, RAW, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,
        x13, x14, x15
    );
}

/// Whole-message direct cipher: derives the Poly1305 one-time key from
/// block 0 and encrypts/keystreams the message blocks in one pass (quad
/// batch ≤ 448 B, 16-block word-major zmm batch above). `RAW` selects raw
/// keystream stores into `out` (open: MAC reads pristine ciphertext first)
/// instead of in-place XOR (seal).
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
unsafe fn direct_cipher<const RAW: bool>(
    state: &mut State,
    out: *mut u8,
    len: usize,
    key32: &mut [u8; 32],
) {
    debug_assert!(len > crate::aead::SMALL_MAX);
    debug_assert!(len <= 15 * BLOCK);
    let nfull = len / BLOCK; // 4..=15 whole message blocks
    let k = len % BLOCK;

    if len <= 11 * BLOCK {
        // Quad batch: blocks 0..12 (key + up to 11 message blocks). ≤ 320 B
        // needs ≤ 6 blocks (`rounds3`), 321..=448 B ≤ 8 (`rounds4`),
        // 449..=576 B ≤ 10 (`rounds5`), and 577..=704 B ≤ 12 (`rounds6`).
        // Emit per quad with a compile-time state-block index so the
        // finalized rows store straight from registers instead of spilling
        // the whole quad array.
        let v = rows(state);
        let base = state.words[12];
        state.words[12] = 1 + nfull as u32 + u32::from(k > 0);
        macro_rules! store_pair {
            ($sb:literal, $q:expr) => {{
                let (a, bb, c, d) = $q;
                let sb: usize = $sb;
                if sb == 0 {
                    _mm256_storeu_si256(
                        key32.as_mut_ptr().cast(),
                        _mm256_permute2f128_si256::<0x20>(a, bb),
                    );
                } else if sb <= nfull {
                    if RAW {
                        store_blk_raw(out, sb - 1, a, bb, c, d, 0, BLOCK);
                    } else {
                        store_blk(out, sb - 1, a, bb, c, d, 0, BLOCK);
                    }
                } else if sb == nfull + 1 && k > 0 {
                    if RAW {
                        store_blk_raw(out, nfull, a, bb, c, d, 0, k);
                    } else {
                        store_blk(out, nfull, a, bb, c, d, 0, k);
                    }
                }
                if sb + 1 <= nfull {
                    if RAW {
                        store_blk_raw(out, sb, a, bb, c, d, 1, BLOCK);
                    } else {
                        store_blk(out, sb, a, bb, c, d, 1, BLOCK);
                    }
                } else if sb + 1 == nfull + 1 && k > 0 {
                    if RAW {
                        store_blk_raw(out, nfull, a, bb, c, d, 1, k);
                    } else {
                        store_blk(out, nfull, a, bb, c, d, 1, k);
                    }
                }
            }};
        }
        macro_rules! store_quads {
            ($vs:expr, $($i:literal => $sb:literal),+) => {{ $(
                store_pair!($sb, ($vs[$i][0], $vs[$i][1], $vs[$i][2], $vs[$i][3]));
            )+ }};
        }
        if len <= 5 * BLOCK {
            let ctrs = [
                ctr_row(state, base, 0),
                ctr_row(state, base, 1),
                ctr_row(state, base, 2),
            ];
            let vs = rounds3(&v, &ctrs);
            store_quads!(vs, 0 => 0, 1 => 2, 2 => 4);
        } else if len <= 7 * BLOCK {
            let ctrs = [
                ctr_row(state, base, 0),
                ctr_row(state, base, 1),
                ctr_row(state, base, 2),
                ctr_row(state, base, 3),
            ];
            let vs = rounds4(&v, &ctrs);
            store_quads!(vs, 0 => 0, 1 => 2, 2 => 4, 3 => 6);
        } else if len <= 9 * BLOCK {
            let ctrs = [
                ctr_row(state, base, 0),
                ctr_row(state, base, 1),
                ctr_row(state, base, 2),
                ctr_row(state, base, 3),
                ctr_row(state, base, 4),
            ];
            let vs = rounds5(&v, &ctrs);
            store_quads!(vs, 0 => 0, 1 => 2, 2 => 4, 3 => 6, 4 => 8);
        } else {
            let ctrs = [
                ctr_row(state, base, 0),
                ctr_row(state, base, 1),
                ctr_row(state, base, 2),
                ctr_row(state, base, 3),
                ctr_row(state, base, 4),
                ctr_row(state, base, 5),
            ];
            let vs = rounds6(&v, &ctrs);
            store_quads!(vs, 0 => 0, 1 => 2, 2 => 4, 3 => 6, 4 => 8, 5 => 10);
        }
    } else {
        let mut key64 = [0u8; 64];
        unsafe { seal_direct_k1::<RAW>(state, out, &mut key64, nfull, k) };
        key32.copy_from_slice(&key64[..32]);
    }
}

/// Whole-message fused seal for the IFMA tier (requires AVX-512F+VL+IFMA).
///
/// Two kernel shapes cover the single-pass band (measured on Zen 4, where
/// 512-bit ops are double-pumped and quads beat zmm per block at small
/// counts):
///
/// - ≤ 704 B: one quad batch from counter 0 — `rounds3` (6 blocks) for ≤ 320 B, `rounds4` (8
///   blocks) for ≤ 448 B, `rounds5` (10 blocks) for ≤ 576 B, `rounds6` (12 blocks) above — block 0
///   yields the key, blocks 1..N (+ masked partial) the message.
/// - ≤ 960 B: one word-major zmm batch (16 blocks) via [`seal_direct_k1`] — the wider batch
///   amortizes its shuffle-free rounds from ~11 blocks on.
///
/// Longer messages up to [`DIRECT_WIDE_MAX`] delegate to [`direct_wide`]
/// (kernel 1 then fused 16-block zmm batches with a fused quad tail).
/// Either way the generic prologue's separate 2-block key kernel disappears
/// and the MAC folds through the wide absorb path.
///
/// Engine contract: `SMALL_MAX < len <= DIRECT_WIDE_MAX` (192 < len ≤ 8192).
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
pub(crate) unsafe fn seal_direct(
    state: &mut State,
    aad: &[u8],
    msg: *mut u8,
    len: usize,
    tag_out: &mut [u8; 16],
) {
    debug_assert!(len > crate::aead::SMALL_MAX);
    if len > 15 * BLOCK {
        return unsafe { direct_wide::<false>(state, aad, msg, msg, len, tag_out) };
    }
    let mut key32 = [0u8; 32];
    unsafe { direct_cipher::<false>(state, msg, len, &mut key32) };
    if aad.len() <= 64 && len <= 4 * BLOCK {
        let ct = unsafe { core::slice::from_raw_parts(msg, len) };
        crate::poly1305::tiny::mac_padded(&mut key32, aad, ct, tag_out);
        return;
    }
    if wide_tail(aad.len(), len) {
        let mut poly_slot =
            core::mem::MaybeUninit::<crate::poly1305::ifma_tail::IfmaTailPoly>::uninit();
        // SAFETY: callers reached this through the ifma entry points.
        unsafe { crate::poly1305::ifma_tail::IfmaTailPoly::new_at(poly_slot.as_mut_ptr(), &key32) };
        crate::poly1305::clear_key(&mut key32);
        let poly = unsafe { &mut *poly_slot.as_mut_ptr() };
        let ct = unsafe { core::slice::from_raw_parts(msg, len) };
        unsafe {
            poly.absorb_padded(aad);
            poly.absorb_padded(ct);
            poly.absorb_lengths(aad.len(), len);
            poly.finalize_tag(tag_out);
        }
        return;
    }
    let mut poly_slot =
        core::mem::MaybeUninit::<crate::poly1305::Poly<crate::poly1305::ifma::IfmaPoly>>::uninit();
    // SAFETY: callers reached this through the ifma entry points.
    unsafe { crate::aead::poly_with_aad_at(&mut poly_slot, &mut key32, aad) };
    let poly = unsafe { &mut *poly_slot.as_mut_ptr() };
    let m = poly.pending_blocks();
    let s = (4 - m % 4) % 4 * 16;
    if s > 0 {
        unsafe { poly.update(core::slice::from_raw_parts(msg, s)) };
    }
    unsafe { poly.update_tail(core::slice::from_raw_parts(msg.add(s), len - s)) };
    unsafe { crate::aead::finish_tag(poly, aad.len(), len, tag_out) };
}

/// Whole-message fused open for the IFMA tier (requires AVX-512F+VL+IFMA).
/// Mirrors [`seal_direct`] over the same length band: one direct cipher pass
/// writes raw keystream to a stack buffer, the MAC sweeps the pristine
/// ciphertext, and the xor lands last. Saves the generic prologue's key
/// kernel plus the medium ladder on 193..=960 B opens; longer messages up to
/// [`DIRECT_WIDE_MAX`] delegate to [`direct_wide`].
///
/// Engine contract: `SMALL_MAX < len <= DIRECT_WIDE_MAX` (192 < len ≤ 8192).
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
pub(crate) unsafe fn open_direct(
    state: &mut State,
    aad: &[u8],
    msg: *mut u8,
    len: usize,
    tag_out: &mut [u8; 16],
) {
    debug_assert!(len > crate::aead::SMALL_MAX && len <= DIRECT_WIDE_MAX);
    if len > 32 * BLOCK {
        return unsafe { open_direct_wide::<DIRECT_WIDE_MAX>(state, aad, msg, len, tag_out) };
    }
    if len > 15 * BLOCK {
        return unsafe { open_direct_wide::<{ 32 * BLOCK }>(state, aad, msg, len, tag_out) };
    }
    let mut ks = core::mem::MaybeUninit::<[u8; 15 * BLOCK]>::uninit();
    let mut key32 = [0u8; 32];
    unsafe { direct_cipher::<true>(state, ks.as_mut_ptr().cast(), len, &mut key32) };
    // SAFETY: direct_cipher wrote the first `len` bytes of `ks`.
    let ks = unsafe { &*ks.as_ptr() };

    if aad.len() <= 64 && len <= 4 * BLOCK {
        let ct = unsafe { core::slice::from_raw_parts(msg, len) };
        crate::poly1305::tiny::mac_padded(&mut key32, aad, ct, tag_out);
        unsafe { crate::chacha::xor_bytes(core::slice::from_raw_parts_mut(msg, len), &ks[..len]) };
        return;
    }
    if wide_tail(aad.len(), len) {
        let mut poly_slot =
            core::mem::MaybeUninit::<crate::poly1305::ifma_tail::IfmaTailPoly>::uninit();
        // SAFETY: callers reached this through the ifma entry points.
        unsafe { crate::poly1305::ifma_tail::IfmaTailPoly::new_at(poly_slot.as_mut_ptr(), &key32) };
        crate::poly1305::clear_key(&mut key32);
        let poly = unsafe { &mut *poly_slot.as_mut_ptr() };
        let ct = unsafe { core::slice::from_raw_parts(msg, len) };
        unsafe {
            poly.absorb_padded(aad);
            poly.absorb_padded(ct);
            poly.absorb_lengths(aad.len(), len);
        }
        // XOR after the MAC read pristine ciphertext; overlap it with finalize.
        unsafe { crate::chacha::xor_bytes(core::slice::from_raw_parts_mut(msg, len), &ks[..len]) };
        unsafe { poly.finalize_tag(tag_out) };
        return;
    }
    let mut poly_slot =
        core::mem::MaybeUninit::<crate::poly1305::Poly<crate::poly1305::ifma::IfmaPoly>>::uninit();
    // SAFETY: callers reached this through the ifma entry points.
    unsafe { crate::aead::poly_with_aad_at(&mut poly_slot, &mut key32, aad) };
    let poly = unsafe { &mut *poly_slot.as_mut_ptr() };
    let m = poly.pending_blocks();
    let s = (4 - m % 4) % 4 * 16;
    if s > 0 {
        unsafe { poly.update(core::slice::from_raw_parts(msg, s)) };
    }
    unsafe { poly.update_tail(core::slice::from_raw_parts(msg.add(s), len - s)) };
    // XOR after the MAC read pristine ciphertext; overlap it with finalize.
    unsafe { crate::chacha::xor_bytes(core::slice::from_raw_parts_mut(msg, len), &ks[..len]) };
    unsafe { crate::aead::finish_tag(poly, aad.len(), len, tag_out) };
}

/// Whether the MAC stream (`AAD ‖ CT ‖ lengths`) leaves a remainder past
/// its last 8-block group that gains from the wide tail fold: 7-block
/// remainders everywhere, and 5/6-block remainders once at least one full
/// group has built the power table.
#[cfg_attr(not(debug_assertions), inline(always))]
fn wide_tail(aad_len: usize, msg_len: usize) -> bool {
    let blocks = aad_len.div_ceil(16) + msg_len.div_ceil(16) + 1;
    let r = blocks % 8;
    r == 7 || (blocks >= 8 && r >= crate::poly1305::ifma_tail::TAIL_WIDE_MIN)
}

/// MAC stream state shared by the two direct_wide paths: the bulk
/// [`IfmaPoly`](crate::poly1305::ifma::IfmaPoly) wrapper for most lengths and
/// the wide-tail [`IfmaTailPoly`](crate::poly1305::ifma_tail::IfmaTailPoly)
/// when the stream leaves 7 blocks past the last 8-block group.
#[derive(Clone, Copy)]
enum WidePoly {
    Old(*mut crate::poly1305::Poly<crate::poly1305::ifma::IfmaPoly>),
    Tail(*mut crate::poly1305::ifma_tail::IfmaTailPoly),
}

impl WidePoly {
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn ensure_stream(self) {
        match self {
            Self::Old(p) => unsafe { (*p).inner_mut().ensure_stream() },
            Self::Tail(p) => unsafe { (*p).ensure_stream() },
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn r8_limbs(self) -> (u64, u64, u64) {
        match self {
            Self::Old(p) => unsafe { (*p).inner_mut().r8_limbs() },
            Self::Tail(p) => unsafe { (*p).r8_limbs() },
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn h(self) -> (__m512i, __m512i, __m512i) {
        match self {
            Self::Old(p) => unsafe {
                let q = (*p).inner_mut();
                (q.h0, q.h1, q.h2)
            },
            Self::Tail(p) => unsafe { ((*p).h0, (*p).h1, (*p).h2) },
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn set_h(self, h0: __m512i, h1: __m512i, h2: __m512i) {
        match self {
            Self::Old(p) => unsafe {
                let q = (*p).inner_mut();
                q.h0 = h0;
                q.h1 = h1;
                q.h2 = h2;
            },
            Self::Tail(p) => unsafe {
                (*p).h0 = h0;
                (*p).h1 = h1;
                (*p).h2 = h2;
            },
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn end_absorb(self, rest: &[u8], aad_len: usize, msg_len: usize) {
        match self {
            Self::Old(p) => {
                if !rest.is_empty() {
                    unsafe { (*p).update_tail(rest) };
                }
            },
            Self::Tail(p) => unsafe {
                (*p).absorb_padded(rest);
                (*p).absorb_lengths(aad_len, msg_len);
            },
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn end_finalize(self, aad_len: usize, msg_len: usize, tag_out: &mut [u8; 16]) {
        match self {
            Self::Old(p) => unsafe { crate::aead::finish_tag(&mut *p, aad_len, msg_len, tag_out) },
            Self::Tail(p) => unsafe { (*p).finalize_tag(tag_out) },
        }
    }
}

/// Fused 16-block zmm batches with a runtime MAC-round count (0..=8).
///
/// Emits full 1024-byte batches plus one final 9..=16-block partial batch
/// at `out.add(off)` (`RAW` stores keystream instead of XORing) from the
/// current counter and weaves up to eight IFMA MAC windows per batch at
/// `mac.add(poly_off)`. Seal bounds the MAC to written ciphertext (`off`);
/// open reads pristine ciphertext (`len`). Returns with ≤ 8 blocks left.
/// Caller contract: `off` and `poly_off` 64-byte aligned, cache empty.
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
unsafe fn fused16_run<const RAW: bool>(
    state: &mut State,
    out: *mut u8,
    mac: *const u8,
    mut off: usize,
    mut poly_off: usize,
    len: usize,
    poly: WidePoly,
) -> (usize, usize) {
    use crate::poly1305::ifma::{load8, mul_reduce};
    unsafe { poly.ensure_stream() };
    let (mut h0, mut h1, mut h2) = poly.h();
    let (ra, rb, rc) = poly.r8_limbs();
    let (r0, r1, r2, s1, s2) = (
        _mm512_set1_epi64(ra as i64),
        _mm512_set1_epi64(rb as i64),
        _mm512_set1_epi64(rc as i64),
        _mm512_set1_epi64((20 * rb) as i64),
        _mm512_set1_epi64((20 * rc) as i64),
    );
    let w = state.words;
    let bcast = |i: usize| _mm512_set1_epi32(w[i] as i32);
    let (o0, o1, o2, o3) = (bcast(0), bcast(1), bcast(2), bcast(3));
    let (o4, o5, o6, o7) = (bcast(4), bcast(5), bcast(6), bcast(7));
    let (o8, o9, o10, o11) = (bcast(8), bcast(9), bcast(10), bcast(11));
    let (o13, o14, o15) = (bcast(13), bcast(14), bcast(15));
    let mut ctr = _mm512_add_epi32(
        bcast(12),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    );
    let sixteen = _mm512_set1_epi32(16);
    let mut advanced = 0u32;

    loop {
        let rem = len - off;
        if rem <= 512 {
            break;
        }
        let full = rem >= 1024;
        let nfull = if full {
            16
        } else {
            rem / BLOCK
        };
        let k = if full {
            0
        } else {
            rem % BLOCK
        };
        let blocks = if full {
            16usize
        } else {
            nfull + usize::from(k > 0)
        };
        let avail = if RAW {
            len - poly_off
        } else {
            off - poly_off
        };
        let rounds = (avail / 128).min(8);
        let mut pptr = mac.add(poly_off);
        reload16!(
            o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, ctr, o13, o14, o15, x0, x1, x2, x3,
            x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        macro_rules! pr {
            () => {{
                let (g0, g1, g2) = mul_reduce(h0, h1, h2, r0, r1, r2, s1, s2);
                let (t0, t1, t2) = load8(pptr, pptr.add(64));
                h0 = _mm512_add_epi64(g0, t0);
                h1 = _mm512_add_epi64(g1, t1);
                h2 = _mm512_add_epi64(g2, t2);
                pptr = pptr.add(128);
            }};
        }
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 0 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 1 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 2 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 3 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 4 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 5 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 6 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        if rounds > 7 {
            pr!();
        }
        sched_fence!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, h0, h1, h2
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        dr16!(
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
        );
        let _ = pptr;
        if full {
            emit16x!(
                out.add(off),
                RAW,
                o0,
                o1,
                o2,
                o3,
                o4,
                o5,
                o6,
                o7,
                o8,
                o9,
                o10,
                o11,
                ctr,
                o13,
                o14,
                o15,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                x8,
                x9,
                x10,
                x11,
                x12,
                x13,
                x14,
                x15
            );
        } else {
            emit16p!(
                out.add(off),
                nfull,
                k,
                RAW,
                o0,
                o1,
                o2,
                o3,
                o4,
                o5,
                o6,
                o7,
                o8,
                o9,
                o10,
                o11,
                ctr,
                o13,
                o14,
                o15,
                x0,
                x1,
                x2,
                x3,
                x4,
                x5,
                x6,
                x7,
                x8,
                x9,
                x10,
                x11,
                x12,
                x13,
                x14,
                x15
            );
        }
        off += if full {
            1024
        } else {
            rem
        };
        poly_off += 128 * rounds;
        advanced = advanced.wrapping_add(blocks as u32);
        if !full {
            break;
        }
        ctr = _mm512_add_epi32(ctr, sixteen);
    }
    state.advance(advanced);
    unsafe { poly.set_h(h0, h1, h2) };
    (off, poly_off)
}

/// Whole-message direct path for `32·BLOCK < len <= DIRECT_WIDE_MAX`.
///
/// Kernel 1 derives the one-time key and the first 15 message blocks in one
/// zmm pass; [`fused16_run`] covers the rest in 16-block batches with woven
/// IFMA rounds, then a quad tail finishes the last < 1024 bytes. `OPEN`
/// writes raw keystream into `out_base` and keeps `msg` pristine for the
/// MAC; seal XORs in place (`out_base == msg`).
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
unsafe fn direct_wide<const OPEN: bool>(
    state: &mut State,
    aad: &[u8],
    out_base: *mut u8,
    msg: *mut u8,
    len: usize,
    tag_out: &mut [u8; 16],
) {
    use crate::poly1305::{
        ifma::{load8, mul_reduce},
        ifma_tail::IfmaTailPoly,
    };
    debug_assert!(len > 15 * BLOCK);
    debug_assert!(!OPEN || len <= DIRECT_WIDE_MAX);

    let mut key64 = [0u8; 64];
    unsafe { seal_direct_k1::<OPEN>(state, out_base, &mut key64, 15, 0) };
    let mut key32 = [0u8; 32];
    key32.copy_from_slice(&key64[..32]);

    let tail7 = wide_tail(aad.len(), len);
    let mut old_slot =
        core::mem::MaybeUninit::<crate::poly1305::Poly<crate::poly1305::ifma::IfmaPoly>>::uninit();
    let mut tail_slot = core::mem::MaybeUninit::<IfmaTailPoly>::uninit();
    let mut poly_off;
    let poly = if tail7 {
        // SAFETY: callers reached this through the ifma entry points.
        unsafe { IfmaTailPoly::new_at(tail_slot.as_mut_ptr(), &key32) };
        crate::poly1305::clear_key(&mut key32);
        let p = unsafe { &mut *tail_slot.as_mut_ptr() };
        // Absorb the AAD-shift window and pair the cache so the woven rounds
        // below start on a group boundary with an empty pending buffer.
        unsafe { p.absorb_padded(aad) };
        let m = p.pending_blocks();
        let s = (4 - m % 4) % 4 * 16;
        if s > 0 {
            unsafe { p.absorb_aligned(core::slice::from_raw_parts(msg, s)) };
        }
        poly_off = s;
        if p.pending_blocks() == 4 {
            unsafe {
                p.absorb_aligned(core::slice::from_raw_parts(msg.add(poly_off), BLOCK));
            }
            poly_off += BLOCK;
        }
        WidePoly::Tail(p)
    } else {
        // SAFETY: callers reached this through the ifma entry points.
        unsafe { crate::aead::poly_with_aad_at(&mut old_slot, &mut key32, aad) };
        let p = unsafe { &mut *old_slot.as_mut_ptr() };
        let m = p.pending_blocks();
        let s = (4 - m % 4) % 4 * 16;
        if s > 0 {
            unsafe { p.update(core::slice::from_raw_parts(msg, s)) };
        }
        poly_off = s;
        match p.pending_blocks() {
            8 => unsafe { p.absorb_blocks(&[]) },
            4 => unsafe {
                p.absorb_blocks(core::slice::from_raw_parts(msg.add(poly_off), BLOCK));
                poly_off += BLOCK;
            },
            _ => {},
        }
        WidePoly::Old(p)
    };

    let mut off = 15 * BLOCK;
    if len - off > 512 {
        let (no, np) =
            unsafe { fused16_run::<OPEN>(state, out_base, msg, off, poly_off, len, poly) };
        off = no;
        poly_off = np;
    }

    let (mut h0, mut h1, mut h2, r0, r1, r2, s1, s2) = {
        unsafe { poly.ensure_stream() };
        let (ra, rb, rc) = poly.r8_limbs();
        let (h0, h1, h2) = poly.h();
        (
            h0,
            h1,
            h2,
            _mm512_set1_epi64(ra as i64),
            _mm512_set1_epi64(rb as i64),
            _mm512_set1_epi64(rc as i64),
            _mm512_set1_epi64((20 * rb) as i64),
            _mm512_set1_epi64((20 * rc) as i64),
        )
    };
    let v = rows(state);
    let mut pptr = msg;
    macro_rules! pr {
        () => {{
            let (g0, g1, g2) = mul_reduce(h0, h1, h2, r0, r1, r2, s1, s2);
            let (t0, t1, t2) = load8(pptr, pptr.add(64));
            h0 = _mm512_add_epi64(g0, t0);
            h1 = _mm512_add_epi64(g1, t1);
            h2 = _mm512_add_epi64(g2, t2);
            pptr = pptr.add(128);
        }};
    }
    while off < len {
        let rem = len - off;
        let full = rem / BLOCK;
        let k = rem % BLOCK;
        if full + usize::from(k > 0) <= 4 {
            break;
        }
        let nfull = full.min(8);
        let kb = if full < 8 {
            k
        } else {
            0
        };
        let emitted = nfull + usize::from(kb > 0);
        let lag = if OPEN {
            len - poly_off
        } else {
            off - poly_off
        };
        let rounds = (lag / 128).min((len - poly_off) / 128).min(8);
        let base = state.words[12];
        let od0 = ctr_row(state, base, 0);
        let od1 = ctr_row(state, base, 1);
        let od2 = ctr_row(state, base, 2);
        let od3 = ctr_row(state, base, 3);
        state.words[12] = base.wrapping_add(emitted as u32);
        pptr = msg.add(poly_off);
        let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], od0);
        let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], od1);
        let (mut a2, mut b2, mut c2, mut d2) = (v[0], v[1], v[2], od2);
        let (mut a3, mut b3, mut c3, mut d3) = (v[0], v[1], v[2], od3);
        rounds8_fused!(
            rounds, v[0], v[1], v[2], pr, od0, od1, od2, od3, a0, b0, c0, d0, a1, b1, c1, d1, a2,
            b2, c2, d2, a3, b3, c3, d3
        );
        emit_partial::<OPEN>(
            out_base.add(off),
            nfull,
            kb,
            a0,
            b0,
            c0,
            d0,
            a1,
            b1,
            c1,
            d1,
            a2,
            b2,
            c2,
            d2,
            a3,
            b3,
            c3,
            d3,
        );
        off += nfull * BLOCK + kb;
        poly_off += 128 * rounds;
    }
    let _ = pptr;

    if off < len {
        let rem = len - off;
        let blocks = rem.div_ceil(BLOCK);
        let k = rem % BLOCK;
        let base = state.words[12];
        let out = out_base.add(off);
        let avail = if OPEN {
            len - poly_off
        } else {
            off - poly_off
        };
        let rounds = (avail / 128).min((len - poly_off) / 128).min(8);
        pptr = msg.add(poly_off);
        if blocks <= 2 {
            let ctr = ctr_row(state, base, 0);
            let (mut a, mut b, mut c, mut d) = (v[0], v[1], v[2], ctr);
            rounds_k_fused!(rounds, v[0], v[1], v[2], pr, (a, b, c, d, ctr));
            for i in 0..blocks {
                let kk = if i + 1 == blocks && k > 0 {
                    k
                } else {
                    BLOCK
                };
                if OPEN {
                    unsafe { store_blk_raw(out, i, a, b, c, d, i % 2, kk) };
                } else {
                    unsafe { store_blk(out, i, a, b, c, d, i % 2, kk) };
                }
            }
        } else {
            let ctr0 = ctr_row(state, base, 0);
            let ctr1 = ctr_row(state, base, 1);
            let (mut a0, mut b0, mut c0, mut d0) = (v[0], v[1], v[2], ctr0);
            let (mut a1, mut b1, mut c1, mut d1) = (v[0], v[1], v[2], ctr1);
            rounds_k_fused!(
                rounds,
                v[0],
                v[1],
                v[2],
                pr,
                (a0, b0, c0, d0, ctr0),
                (a1, b1, c1, d1, ctr1)
            );
            for i in 0..blocks {
                let (a, b, c, d) = if i < 2 {
                    (a0, b0, c0, d0)
                } else {
                    (a1, b1, c1, d1)
                };
                let kk = if i + 1 == blocks && k > 0 {
                    k
                } else {
                    BLOCK
                };
                if OPEN {
                    unsafe { store_blk_raw(out, i, a, b, c, d, i % 2, kk) };
                } else {
                    unsafe { store_blk(out, i, a, b, c, d, i % 2, kk) };
                }
            }
        }
        state.words[12] = base.wrapping_add(blocks as u32);
        poly_off += 128 * rounds;
        off = len;
    }
    let _ = pptr;
    let _ = off;

    unsafe { poly.set_h(h0, h1, h2) };
    let rest = if poly_off < len {
        unsafe { core::slice::from_raw_parts(msg.add(poly_off), len - poly_off) }
    } else {
        &[]
    };
    unsafe { poly.end_absorb(rest, aad.len(), len) };
    if OPEN {
        // SAFETY: the caller's stack buffer holds `len` keystream bytes.
        let ks = unsafe { core::slice::from_raw_parts(out_base, len) };
        unsafe { crate::chacha::xor_bytes(core::slice::from_raw_parts_mut(msg, len), ks) };
    }
    unsafe { poly.end_finalize(aad.len(), len, tag_out) };
}

/// Direct wide open entry: owns the keystream stack buffer for [`direct_wide`].
#[target_feature(enable = "avx512f,avx512vl,avx512ifma")]
#[inline(never)]
unsafe fn open_direct_wide<const N: usize>(
    state: &mut State,
    aad: &[u8],
    msg: *mut u8,
    len: usize,
    tag_out: &mut [u8; 16],
) {
    let mut ks = core::mem::MaybeUninit::<[u8; N]>::uninit();
    unsafe { direct_wide::<true>(state, aad, ks.as_mut_ptr().cast(), msg, len, tag_out) };
}

/// Single-block (64-byte) kernel in XMM registers.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn xor_single(state: &mut State, buf: *mut u8) {
    let p = state.words.as_ptr().cast::<__m128i>();
    let v0 = _mm_loadu_si128(p.add(0));
    let v1 = _mm_loadu_si128(p.add(1));
    let v2 = _mm_loadu_si128(p.add(2));
    let v3 = _mm_loadu_si128(p.add(3));
    let mut a = v0;
    let mut b = v1;
    let mut c = v2;
    let mut d = v3;
    for _ in 0..10 {
        // column + diagonal rounds, diagonal via the same lane shuffles
        quarter(&mut a, &mut b, &mut c, &mut d);
        c = _mm_shuffle_epi32::<0b_00_11_10_01>(c);
        d = _mm_shuffle_epi32::<0b_01_00_11_10>(d);
        a = _mm_shuffle_epi32::<0b_10_01_00_11>(a);
        quarter(&mut a, &mut b, &mut c, &mut d);
        c = _mm_shuffle_epi32::<0b_10_01_00_11>(c);
        d = _mm_shuffle_epi32::<0b_01_00_11_10>(d);
        a = _mm_shuffle_epi32::<0b_00_11_10_01>(a);
    }
    a = _mm_add_epi32(a, v0);
    b = _mm_add_epi32(b, v1);
    c = _mm_add_epi32(c, v2);
    d = _mm_add_epi32(d, v3);
    state.advance(1);

    // rows hold contiguous words already: block = [a|b|c|d] sequentially
    let pt0 = _mm_loadu_si128(buf.cast());
    let pt1 = _mm_loadu_si128(buf.add(16).cast());
    let pt2 = _mm_loadu_si128(buf.add(32).cast());
    let pt3 = _mm_loadu_si128(buf.add(48).cast());
    _mm_storeu_si128(buf.cast(), _mm_xor_si128(pt0, a));
    _mm_storeu_si128(buf.add(16).cast(), _mm_xor_si128(pt1, b));
    _mm_storeu_si128(buf.add(32).cast(), _mm_xor_si128(pt2, c));
    _mm_storeu_si128(buf.add(48).cast(), _mm_xor_si128(pt3, d));
}

#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn quarter(a: &mut __m128i, b: &mut __m128i, c: &mut __m128i, d: &mut __m128i) {
    *a = _mm_add_epi32(*a, *b);
    *d = _mm_xor_si128(*d, *a);
    *d = _mm_rol_epi32::<16>(*d);
    *c = _mm_add_epi32(*c, *d);
    *b = _mm_xor_si128(*b, *c);
    *b = _mm_rol_epi32::<12>(*b);
    *a = _mm_add_epi32(*a, *b);
    *d = _mm_xor_si128(*d, *a);
    *d = _mm_rol_epi32::<8>(*d);
    *c = _mm_add_epi32(*c, *d);
    *b = _mm_xor_si128(*b, *c);
    *b = _mm_rol_epi32::<7>(*b);
}

/// Generate exactly one keystream block (no XOR, no advance). Test
/// reference target only — the engine uses the fused [`gen_key_xor2`].
#[cfg(test)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) unsafe fn gen_block(state: &State, out: &mut [u8; BLOCK]) {
    let p = state.words.as_ptr().cast::<__m128i>();
    let v0 = _mm_loadu_si128(p.add(0));
    let v1 = _mm_loadu_si128(p.add(1));
    let v2 = _mm_loadu_si128(p.add(2));
    let v3 = _mm_loadu_si128(p.add(3));
    let mut a = v0;
    let mut b = v1;
    let mut c = v2;
    let mut d = v3;
    for _ in 0..10 {
        quarter(&mut a, &mut b, &mut c, &mut d);
        c = _mm_shuffle_epi32::<0b_00_11_10_01>(c);
        d = _mm_shuffle_epi32::<0b_01_00_11_10>(d);
        a = _mm_shuffle_epi32::<0b_10_01_00_11>(a);
        quarter(&mut a, &mut b, &mut c, &mut d);
        c = _mm_shuffle_epi32::<0b_10_01_00_11>(c);
        d = _mm_shuffle_epi32::<0b_01_00_11_10>(d);
        a = _mm_shuffle_epi32::<0b_00_11_10_01>(a);
    }
    a = _mm_add_epi32(a, v0);
    b = _mm_add_epi32(b, v1);
    c = _mm_add_epi32(c, v2);
    d = _mm_add_epi32(d, v3);
    _mm_storeu_si128(out.as_mut_ptr().cast(), a);
    _mm_storeu_si128(out.as_mut_ptr().add(16).cast(), b);
    _mm_storeu_si128(out.as_mut_ptr().add(32).cast(), c);
    _mm_storeu_si128(out.as_mut_ptr().add(48).cast(), d);
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::chacha::State;

    /// Tests below call AVX-512 kernels directly (bypassing runtime dispatch);
    /// skip on CPUs without the features instead of executing illegal
    /// instructions.
    fn skip_unsupported() -> bool {
        !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl"))
    }

    #[test]
    fn gen_block_matches_soft() {
        if skip_unsupported() {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 7 + 3) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 11 + 1) as u8);
        for ctr in [0u32, 1, 2, 0xffff_ffffu32.wrapping_add(1)] {
            let mut st = State::new_ietf(&key, &nonce);
            st.words[12] = ctr;
            let mut soft = [0u8; 64];
            let mut fast = [0u8; 64];
            unsafe {
                crate::chacha::soft::gen_block(&st, &mut soft);
                gen_block(&st, &mut fast);
            }
            assert_eq!(soft, fast, "ctr {ctr}");
        }
    }

    #[test]
    fn xor_batch16_matches_soft() {
        if skip_unsupported() {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 17 + 9) as u8);
        for skip in [0u32, 1, 7] {
            let mut st = State::new_ietf(&key, &nonce);
            st.advance(skip);
            let mut ref_buf: Vec<u8> = (0..1024u32).map(|i| (i * 31 + 7) as u8).collect();
            let mut fast_buf = ref_buf.clone();
            let mut ref_st = st.clone_struct();
            unsafe {
                crate::chacha::soft::xor(&mut ref_st, &mut ref_buf);
                xor_batch16(&mut st, fast_buf.as_mut_ptr());
            }
            for b in 0..16 {
                assert_eq!(
                    &ref_buf[b * 64..(b + 1) * 64],
                    &fast_buf[b * 64..(b + 1) * 64],
                    "skip {skip} block {b}"
                );
            }
            assert_eq!(ref_st.words, st.words);
        }
    }

    #[test]
    fn xor_batch8_matches_soft() {
        if skip_unsupported() {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 17 + 9) as u8);
        let mut st = State::new_ietf(&key, &nonce);
        let mut ref_buf: Vec<u8> = (0..512u32).map(|i| (i * 31 + 7) as u8).collect();
        let mut fast_buf = ref_buf.clone();
        let mut ref_st = st.clone_struct();
        unsafe {
            crate::chacha::soft::xor(&mut ref_st, &mut ref_buf);
            xor_batch8(&mut st, fast_buf.as_mut_ptr());
        }
        assert_eq!(ref_buf, fast_buf);
        assert_eq!(ref_st.words, st.words);
    }

    #[test]
    fn xor_quad_and_single_match_soft() {
        if skip_unsupported() {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 17 + 9) as u8);
        let mut st = State::new_ietf(&key, &nonce);
        let mut ref_buf: Vec<u8> = (0..192u32).map(|i| (i * 31 + 7) as u8).collect();
        let mut fast_buf = ref_buf.clone();
        let mut ref_st = st.clone_struct();
        unsafe {
            crate::chacha::soft::xor(&mut ref_st, &mut ref_buf[..128]);
            xor_quad(&mut st, fast_buf.as_mut_ptr());
        }
        assert_eq!(&ref_buf[..128], &fast_buf[..128]);
        unsafe {
            crate::chacha::soft::xor(&mut ref_st, &mut ref_buf[128..]);
            xor_single(&mut st, fast_buf.as_mut_ptr().add(128));
        }
        assert_eq!(ref_buf, fast_buf);
        assert_eq!(ref_st.words, st.words);
    }

    #[test]
    fn xor_quad2_matches_soft() {
        if skip_unsupported() {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 17 + 9) as u8);
        for (skip, len) in [(0usize, 256usize), (3, 256), (5, 448)] {
            let mut st = State::new_ietf(&key, &nonce);
            st.advance(skip as u32);
            let mut ref_st = st.clone_struct();
            let mut fast: Vec<u8> = (0..len).map(|i| (i * 37 + 3) as u8).collect();
            let mut expect = fast.clone();
            unsafe {
                let mut off = 0usize;
                while fast.len() - off >= 256 {
                    xor_quad2(&mut st, fast[off..].as_mut_ptr());
                    off += 256;
                }
                while fast.len() - off >= 128 {
                    xor_quad(&mut st, fast[off..].as_mut_ptr());
                    off += 128;
                }
                while fast.len() - off >= BLOCK {
                    xor_single(&mut st, fast[off..].as_mut_ptr());
                    off += BLOCK;
                }
                crate::chacha::soft::xor(&mut ref_st, &mut expect);
            }
            assert_eq!(expect, fast, "skip {skip} len {len}");
            assert_eq!(ref_st.words, st.words);
        }
    }
}

#[cfg(test)]
mod tail_tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::chacha::State;

    /// Reproduce the engine's 66-byte tail: 48-byte alignment chunk then
    /// chacha_xor on the remaining 66 bytes.
    #[test]
    fn tail_66() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl"))
        {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 13 + 5) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 17 + 9) as u8);
        let mut st = State::new_ietf(&key, &nonce);
        st.advance(1);
        let mut ref_st = st.clone_struct();
        let data: Vec<u8> = (0..114u32).map(|i| (i * 31 + 7) as u8).collect();
        let mut ref_buf = data.clone();
        let mut fast_buf = data;
        unsafe {
            crate::chacha::soft::xor(&mut ref_st, &mut ref_buf[..48]);
            crate::chacha::soft::xor(&mut ref_st, &mut ref_buf[48..]);
            // fast: engine prologue XORs the 48-byte alignment chunk through
            // chacha_xor (which falls back to soft for sub-block sizes)
            let buf = &mut fast_buf;
            crate::chacha::soft::xor(&mut st, &mut buf[..48]);
            let mut off = 48;
            while buf.len() - off >= 512 {
                xor_batch8(&mut st, buf[off..].as_mut_ptr());
                off += 512;
            }
            while buf.len() - off >= 128 {
                xor_quad(&mut st, buf[off..].as_mut_ptr());
                off += 128;
            }
            while buf.len() - off >= 64 {
                xor_single(&mut st, buf[off..].as_mut_ptr());
                off += 64;
            }
            if off < buf.len() {
                crate::chacha::soft::xor(&mut st, &mut buf[off..]);
            }
        }
        assert_eq!(ref_buf, fast_buf);
    }
}

#[cfg(test)]
mod quad_ctr_tests {
    use super::*;
    use crate::chacha::State;

    #[test]
    fn quad_at_various_counters() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl"))
        {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 7 + 11) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 5 + 2) as u8);
        for ctr in [0u32, 1, 2, 5, 0x7fff_ffff] {
            let mut st = State::new_ietf(&key, &nonce);
            st.words[12] = ctr;
            let mut ref_st = st.clone_struct();
            let mut fast = [0u8; 128];
            let mut expect = [0u8; 128];
            unsafe {
                xor_quad(&mut st, fast.as_mut_ptr());
                crate::chacha::soft::xor(&mut ref_st, &mut expect);
            }
            assert_eq!(expect, fast, "ctr {ctr}");
        }
    }

    #[test]
    fn three_quads_then_single() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl"))
        {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 7 + 11) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 5 + 2) as u8);
        let mut st = State::new_ietf(&key, &nonce);
        st.advance(2);
        let mut ref_st = st.clone_struct();
        let mut fast = [0u8; 448];
        let mut expect = [0u8; 448];
        unsafe {
            crate::chacha::soft::xor(&mut ref_st, &mut expect);
            xor_quad(&mut st, fast.as_mut_ptr());
            xor_quad(&mut st, fast.as_mut_ptr().add(128));
            xor_quad(&mut st, fast.as_mut_ptr().add(256));
            xor_single(&mut st, fast.as_mut_ptr().add(384));
        }
        assert_eq!(expect, fast);
    }
}
