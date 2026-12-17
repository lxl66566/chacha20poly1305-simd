//! AVX2 backend: 8-block ChaCha20 + Goll–Gueron batched Poly1305, fused.

use crate::{
    Tag,
    aead::Ops,
    chacha::{BLOCK, State},
};

pub(crate) struct Avx2Ops;

impl Ops for Avx2Ops {
    type Poly = crate::poly1305::avx2::Avx2Poly;

    const CHACHA_BATCH: usize = crate::chacha::avx2::BATCH_BLOCKS;
    const DIRECT_OPEN_MAX: usize = 16 * BLOCK;
    const DIRECT_SEAL_MAX: usize = 16 * BLOCK;
    const FUSED_MEDIUM: bool = true;
    const FUSED_OPEN: bool = true;
    const TINY_SCALAR: bool = true;
    const TINY_SCALAR_MAX: usize = crate::aead::SMALL_MAX;

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn gen_key_xor2(state: &mut State, key_out: &mut [u8; 32], b1: &mut [u8]) {
        debug_assert_eq!(b1.len(), BLOCK);
        crate::chacha::avx2::gen_key_xor2(state, key_out, b1.try_into().unwrap());
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn gen_key_ks(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8; BLOCK]) {
        crate::chacha::avx2::gen_key_ks(state, key_out, ks);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn gen_ks_small(state: &mut State, key_out: &mut [u8; 32], ks: &mut [u8]) {
        crate::chacha::avx2::gen_ks_small(state, key_out, ks);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn seal_direct(state: &mut State, aad: &[u8], msg: &mut [u8], tag_out: &mut [u8; 16]) {
        crate::chacha::avx2::seal_direct(state, aad, msg.as_mut_ptr(), msg.len(), tag_out);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn open_direct(state: &mut State, aad: &[u8], msg: &mut [u8], tag_out: &mut [u8; 16]) {
        crate::chacha::avx2::open_direct(state, aad, msg.as_mut_ptr(), msg.len(), tag_out);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn chacha_xor(state: &mut State, buf: &mut [u8]) {
        let mut off = 0usize;
        while buf.len() - off >= 512 {
            crate::chacha::avx2::xor_batch8(state, buf[off..].as_mut_ptr());
            off += 512;
        }
        while buf.len() - off >= 256 {
            crate::chacha::avx2::xor_quad2(state, buf[off..].as_mut_ptr());
            off += 256;
        }
        while buf.len() - off >= 128 {
            crate::chacha::avx2::xor_quad(state, buf[off..].as_mut_ptr());
            off += 128;
        }
        while buf.len() - off >= BLOCK {
            crate::chacha::avx2::xor_single(state, buf[off..].as_mut_ptr());
            off += BLOCK;
        }
        // scalar fallback for sub-block tails (never reached: callers feed
        // whole blocks through this path only via the alignment prologue)
        if off < buf.len() {
            crate::chacha::soft::xor(state, &mut buf[off..]);
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn chacha_xor_batch(state: &mut State, buf: &mut [u8]) {
        debug_assert_eq!(buf.len(), 512);
        crate::chacha::avx2::xor_batch8(state, buf.as_mut_ptr());
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn open_bulk(
        state: &mut State,
        msg: &mut [u8],
        mut off: usize,
        mut poly_off: usize,
        poly: &mut crate::poly1305::Poly<Self::Poly>,
    ) -> (usize, usize) {
        // Unfused per-batch open keeps the bulk loop identical to the
        // generic path; the sub-batch fused medium path handles the tail.
        while msg.len() - off >= 512 && msg.len() - poly_off >= 512 {
            unsafe {
                poly.absorb_blocks(&msg[poly_off..poly_off + 512]);
                crate::chacha::avx2::xor_batch8(state, msg[off..].as_mut_ptr());
            }
            off += 512;
            poly_off += 512;
        }
        (off, poly_off)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn seal_medium(
        state: &mut State,
        msg: &mut [u8],
        off: usize,
        poly_off: usize,
        poly: &mut crate::poly1305::Poly<Self::Poly>,
    ) -> (usize, usize) {
        unsafe {
            crate::chacha::avx2::seal_medium(
                state,
                msg.as_mut_ptr(),
                off,
                poly_off,
                msg.len(),
                poly.inner_mut(),
            )
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn open_medium(
        state: &mut State,
        msg: &mut [u8],
        off: usize,
        poly_off: usize,
        poly: &mut crate::poly1305::Poly<Self::Poly>,
    ) -> (usize, usize) {
        unsafe {
            crate::chacha::avx2::open_medium(
                state,
                msg.as_mut_ptr(),
                off,
                poly_off,
                msg.len(),
                poly.inner_mut(),
            )
        }
    }
}

/// Fused seal entry (requires AVX2 at runtime).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn seal(state: &mut State, aad: &[u8], msg: &mut [u8], tag: &mut Tag) {
    crate::aead::seal::<Avx2Ops>(state, aad, msg, tag);
}

/// Fused open entry (requires AVX2 at runtime).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn open(state: &mut State, aad: &[u8], buf: &mut [u8], tag: &Tag) -> bool {
    crate::aead::open::<Avx2Ops>(state, aad, buf, tag)
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::chacha::State;

    fn run_seal<O: Ops>(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], msg: &mut [u8]) -> [u8; 16] {
        let mut st = State::new_ietf(key, nonce);
        let mut tag = [0u8; 16];
        crate::aead::seal::<O>(&mut st, aad, msg, &mut tag);
        tag
    }

    fn run_open<O: Ops>(
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        buf: &mut [u8],
        tag: &[u8; 16],
    ) -> bool {
        let mut st = State::new_ietf(key, nonce);
        crate::aead::open::<O>(&mut st, aad, buf, tag)
    }

    #[test]
    fn seal_and_open_match_soft() {
        // Calls AVX2 kernels directly; skip on CPUs without AVX2.
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i * 23 + 5) as u8);
        let nonce: [u8; 12] = core::array::from_fn(|i| (i * 13 + 3) as u8);
        for (len, aad_len) in [
            (0usize, 0usize),
            (1, 0),
            (1, 1),
            (16, 12),
            (63, 0),
            (64, 0),
            (65, 16),
            (65, 64),
            (65, 65),
            (96, 0),
            (96, 64),
            (96, 65),
            (114, 12),
            (128, 16),
            (129, 33),
            (160, 48),
            (191, 0),
            (191, 16),
            (191, 64),
            (191, 65),
            (192, 16),
            (192, 64),
            (192, 65),
            // Direct band (193..=1024): quad/treble batch boundaries,
            // 2/4/6/8-block tail ladder steps and the 960/1024 grid edges.
            (193, 48),
            (224, 1),
            (255, 16),
            (256, 0),
            (257, 33),
            (319, 16),
            (320, 0),
            (321, 16),
            (383, 16),
            (384, 1),
            (447, 32),
            (448, 16),
            (449, 0),
            (511, 16),
            (512, 0),
            (513, 16),
            (575, 16),
            (576, 12),
            (577, 0),
            (639, 16),
            (640, 0),
            (641, 5),
            (703, 0),
            (704, 16),
            (705, 0),
            (768, 48),
            (832, 16),
            (960, 0),
            (961, 0),
            (961, 16),
            (1023, 16),
            (1024, 0),
            (1024, 16),
            (1024, 100),
            (1025, 12),
            (1087, 0),
            (1088, 16),
            (1089, 1),
            (1152, 16),
            (1216, 0),
            (1280, 32),
            (1472, 16),
            (1536, 16),
            (1600, 0),
            (1920, 48),
            (1984, 16),
            (2047, 16),
            (2048, 0),
            (2049, 16),
            (2112, 16),
            (2176, 0),
            (3072, 64),
            (4096, 16),
            (4097, 5),
            (8192, 48),
            (8193, 16),
            (16384, 0),
            (65536, 16),
            (65537, 1),
            // AAD lengths driving every alignment shift (s = 0/16/32/48)
            // and cached-cache fold path across the bulk hand-off.
            (1024, 3),
            (1024, 15),
            (1024, 17),
            (1024, 47),
            (1024, 49),
            (1024, 63),
            (1024, 65),
            (1216, 31),
            (1216, 33),
            (1216, 79),
            (4096, 81),
            (4096, 128),
        ] {
            let msg: Vec<u8> = (0..len).map(|i| (i * 37 + 3) as u8).collect();
            let aad: Vec<u8> = (0..aad_len).map(|i| (i * 41 + 1) as u8).collect();
            let mut soft_buf = msg.clone();
            let soft_tag =
                run_seal::<crate::backend::soft::SoftOps>(&key, &nonce, &aad, &mut soft_buf);
            let mut fast_buf = soft_buf.clone();
            assert!(
                run_open::<Avx2Ops>(&key, &nonce, &aad, &mut fast_buf, &soft_tag),
                "open len {len} aad {aad_len}"
            );
            assert_eq!(fast_buf, msg, "pt len {len} aad {aad_len}");
            let mut fast_buf = msg.clone();
            let fast_tag = run_seal::<Avx2Ops>(&key, &nonce, &aad, &mut fast_buf);
            assert_eq!(soft_buf, fast_buf, "ct len {len} aad {aad_len}");
            assert_eq!(soft_tag, fast_tag, "tag len {len} aad {aad_len}");
        }
    }
}
