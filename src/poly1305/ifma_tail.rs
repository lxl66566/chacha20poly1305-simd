//! IFMA Poly1305 with a wide arbitrary-count tail.
//!
//! [`crate::poly1305::ifma::IfmaPoly`] folds full 8-block lane groups and
//! finishes the `T mod 8` leftover blocks with a serial scalar `r^1` chain;
//! at lengths whose block count is not a multiple of eight that chain is a
//! visible per-message cliff. This variant keeps the same 8-lane IFMA rounds
//! but folds the final `r` (1..=7) blocks in one wide round: the accumulated
//! state advances by `r^r` while the tail blocks sit in the lane positions
//! whose collapse weight `r^(8-pos)` yields `r^(r-j)`.

use core::arch::x86_64::*;

use crate::poly1305::{
    ifma::{load8, mul_reduce},
    tiny::{clamp_r, finalize_limbs, mul44s},
};

const M44: u64 = (1 << 44) - 1;
const M42: u64 = (1 << 42) - 1;
const HIBIT: u64 = 1 << 40;

/// Leftover block count from which a wide tail round beats the serial
/// scalar chain.
pub(crate) const TAIL_WIDE_MIN: usize = 5;

/// Block position within an 8-block group held by zmm lane `l` after the
/// `vpunpck{l,h}qdq` transpose of the two 64-byte halves.
const LANE_POS: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// Lanes holding logical positions `8 - r .. 7` for a tail of `r` blocks.
const TAIL_MASK: [__mmask8; 8] = [0, 0x80, 0xa0, 0xa8, 0xaa, 0xea, 0xfa, 0xfe];

/// Lane whose stored power is `r^r` (`8 - LANE_POS[lane] == r`).
const TAIL_POW_LANE: [usize; 8] = [0, 7, 5, 3, 1, 6, 4, 2];

#[cfg_attr(not(debug_assertions), inline(always))]
fn mul44(a: [u64; 3], r: [u64; 3]) -> [u64; 3] {
    mul44s(a, r, 20 * r[1], 20 * r[2])
}

pub(crate) struct IfmaTailPoly {
    r: [u64; 3],
    pad: [u64; 2],
    pub(crate) h0: __m512i,
    pub(crate) h1: __m512i,
    pub(crate) h2: __m512i,
    /// Column-major `lane_cols[j][i]` = limb `j` of lane `i`'s
    /// `r^(8-LANE_POS[i])` (valid iff `has_lanes`).
    lane_cols: [[u64; 8]; 3],
    has_lanes: bool,
    has_h: bool,
    /// Whole blocks staged for the next 8-block group or final tail.
    pending: [u8; 128],
    pending_blocks: usize,
}

impl IfmaTailPoly {
    /// Initialize in place: only the key-derived fields are written;
    /// `lane_cols` and `pending` are written before their first read.
    ///
    /// # Safety
    ///
    /// `out` must be valid for writes and the caller must guarantee the
    /// AVX-512F+VL+IFMA features.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) unsafe fn new_at(out: *mut Self, key: &[u8; 32]) {
        unsafe {
            core::ptr::addr_of_mut!((*out).r).write(clamp_r(key[..16].try_into().unwrap()));
            core::ptr::addr_of_mut!((*out).pad).write([
                u64::from_le_bytes(key[16..24].try_into().unwrap()),
                u64::from_le_bytes(key[24..32].try_into().unwrap()),
            ]);
            core::ptr::addr_of_mut!((*out).h0).write(_mm512_setzero_si512());
            core::ptr::addr_of_mut!((*out).h1).write(_mm512_setzero_si512());
            core::ptr::addr_of_mut!((*out).h2).write(_mm512_setzero_si512());
            core::ptr::addr_of_mut!((*out).lane_cols).write([[0; 8]; 3]);
            core::ptr::addr_of_mut!((*out).has_lanes).write(false);
            core::ptr::addr_of_mut!((*out).has_h).write(false);
            core::ptr::addr_of_mut!((*out).pending).write([0; 128]);
            core::ptr::addr_of_mut!((*out).pending_blocks).write(0);
        }
    }

    /// Build the scalar `r^2..r^8` power table in place (depth-3 dependency
    /// tree, same as the bulk backend).
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn build_lanes(&mut self) {
        let r = self.r;
        let r2 = mul44(r, r);
        let r4 = mul44(r2, r2);
        let r8 = mul44(r4, r4);
        let r3 = mul44(r2, r);
        let r5 = mul44(r4, r);
        let r6 = mul44(r4, r2);
        let r7 = mul44(r4, r3);
        macro_rules! put {
            ($i:expr, $v:expr) => {{
                let v = $v;
                self.lane_cols[0][$i] = v[0];
                self.lane_cols[1][$i] = v[1];
                self.lane_cols[2][$i] = v[2];
            }};
        }
        put!(0, r8);
        put!(1, r4);
        put!(2, r7);
        put!(3, r3);
        put!(4, r6);
        put!(5, r2);
        put!(6, r5);
        put!(7, r);
        self.has_lanes = true;
    }

    /// Fused-kernel support: ensure the streaming state exists (zero H +
    /// power table). Idempotent.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) unsafe fn ensure_stream(&mut self) {
        if !self.has_lanes {
            self.build_lanes();
        }
        if !self.has_h {
            self.h0 = _mm512_setzero_si512();
            self.h1 = _mm512_setzero_si512();
            self.h2 = _mm512_setzero_si512();
            self.has_h = true;
        }
    }

    /// `r^8` limbs for the woven fused loops (requires `ensure_stream`).
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn r8_limbs(&self) -> (u64, u64, u64) {
        (
            self.lane_cols[0][0],
            self.lane_cols[1][0],
            self.lane_cols[2][0],
        )
    }

    /// Absorb one full 8-block group (`lo`..`hi` = 128 bytes in stream order).
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn round_group(&mut self, lo: *const u8, hi: *const u8) {
        let (t0, t1, t2) = unsafe { load8(lo, hi) };
        if self.has_h {
            let (ra, rb, rc) = self.r8_limbs();
            let (g0, g1, g2) = unsafe {
                mul_reduce(
                    self.h0,
                    self.h1,
                    self.h2,
                    _mm512_set1_epi64(ra as i64),
                    _mm512_set1_epi64(rb as i64),
                    _mm512_set1_epi64(rc as i64),
                    _mm512_set1_epi64((20 * rb) as i64),
                    _mm512_set1_epi64((20 * rc) as i64),
                )
            };
            self.h0 = _mm512_add_epi64(g0, t0);
            self.h1 = _mm512_add_epi64(g1, t1);
            self.h2 = _mm512_add_epi64(g2, t2);
        } else {
            unsafe { self.ensure_stream() };
            self.h0 = t0;
            self.h1 = t1;
            self.h2 = t2;
        }
    }

    /// Append one 16-byte block from raw memory, folding a full group.
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn push_block_ptr(&mut self, src: *const u8) {
        let idx = self.pending_blocks;
        let dst = unsafe { self.pending.as_mut_ptr().add(idx * 16) };
        unsafe {
            dst.cast::<u64>()
                .write_unaligned(src.cast::<u64>().read_unaligned());
            dst.add(8)
                .cast::<u64>()
                .write_unaligned(src.add(8).cast::<u64>().read_unaligned());
        }
        self.pending_blocks = idx + 1;
        if self.pending_blocks == 8 {
            let p = self.pending.as_ptr();
            unsafe { self.round_group(p, p.add(64)) };
            self.pending_blocks = 0;
        }
    }

    /// Absorb `data`, whose length must be a multiple of 16 bytes.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) unsafe fn absorb_aligned(&mut self, data: &[u8]) {
        debug_assert_eq!(data.len() % 16, 0);
        let mut p = data.as_ptr();
        let mut left = data.len();
        while self.pending_blocks != 0 && left > 0 {
            unsafe { self.push_block_ptr(p) };
            p = unsafe { p.add(16) };
            left -= 16;
        }
        while left >= 128 {
            unsafe { self.round_group(p, p.add(64)) };
            p = unsafe { p.add(128) };
            left -= 128;
        }
        while left > 0 {
            unsafe { self.push_block_ptr(p) };
            p = unsafe { p.add(16) };
            left -= 16;
        }
    }

    /// Absorb `data` followed by zero padding to a 16-byte boundary.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) unsafe fn absorb_padded(&mut self, data: &[u8]) {
        let full = data.len() & !15;
        unsafe { self.absorb_aligned(&data[..full]) };
        let rem = data.len() - full;
        if rem > 0 {
            let mut last = [0u8; 16];
            last[..rem].copy_from_slice(&data[full..]);
            unsafe { self.push_block_ptr(last.as_ptr()) };
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn pending_blocks(&self) -> usize {
        self.pending_blocks
    }

    /// Absorb the trailing `(aad_len, msg_len)` length block.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) unsafe fn absorb_lengths(&mut self, aad_len: usize, msg_len: usize) {
        let mut lengths = [0u8; 16];
        lengths[..8].copy_from_slice(&(aad_len as u64).to_le_bytes());
        lengths[8..].copy_from_slice(&(msg_len as u64).to_le_bytes());
        unsafe { self.push_block_ptr(lengths.as_ptr()) };
    }

    /// Scalar `r^1` fold of one 16-byte block (raw pointer source).
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn fold_scalar(acc: [u64; 3], src: *const u8, r: [u64; 3], s1: u64, s2: u64) -> [u64; 3] {
        let lo = unsafe { src.cast::<u64>().read_unaligned() };
        let hi = unsafe { src.add(8).cast::<u64>().read_unaligned() };
        let b = [
            lo & M44,
            ((lo >> 44) | (hi << 20)) & M44,
            (hi >> 24) | HIBIT,
        ];
        mul44s([acc[0] + b[0], acc[1] + b[1], acc[2] + b[2]], r, s1, s2)
    }

    /// Collapse the 8-lane state to scalar limbs.
    #[cfg_attr(not(debug_assertions), inline(always))]
    unsafe fn collapse(&mut self) -> [u64; 3] {
        if !self.has_h {
            return [0; 3];
        }
        let (c0, c1, c2) = unsafe {
            (
                _mm512_loadu_si512(self.lane_cols[0].as_ptr().cast()),
                _mm512_loadu_si512(self.lane_cols[1].as_ptr().cast()),
                _mm512_loadu_si512(self.lane_cols[2].as_ptr().cast()),
            )
        };
        let (d1, d2) = unsafe {
            (
                _mm512_add_epi64(_mm512_slli_epi64::<4>(c1), _mm512_slli_epi64::<2>(c1)),
                _mm512_add_epi64(_mm512_slli_epi64::<4>(c2), _mm512_slli_epi64::<2>(c2)),
            )
        };
        let (h0, h1, h2) = unsafe { mul_reduce(self.h0, self.h1, self.h2, c0, c1, c2, d1, d2) };
        let mut acc = unsafe {
            [
                _mm512_reduce_add_epi64(h0) as u64,
                _mm512_reduce_add_epi64(h1) as u64,
                _mm512_reduce_add_epi64(h2) as u64,
            ]
        };
        acc[1] += acc[0] >> 44;
        acc[0] &= M44;
        acc[2] += acc[1] >> 44;
        acc[1] &= M44;
        acc[0] += 5 * (acc[2] >> 42);
        acc[2] &= M42;
        acc
    }

    /// Fold the staged tail blocks, collapse the lanes and emit the tag.
    /// Large tails go through one padded wide round; small tails use the
    /// serial `r^1` scalar chain after the collapse.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) unsafe fn finalize_tag(&mut self, out: &mut [u8; 16]) {
        let r = self.pending_blocks;
        if r >= TAIL_WIDE_MIN {
            if !self.has_lanes {
                self.build_lanes();
            }
            let start = 8 - r;
            let mut tail = [0u64; 16];
            for j in 0..r {
                let src = unsafe { self.pending.as_ptr().add(j * 16).cast::<u64>() };
                let dst = (start + j) * 2;
                unsafe {
                    tail[dst] = src.read_unaligned();
                    tail[dst + 1] = src.add(1).read_unaligned();
                }
            }
            let p = tail.as_ptr().cast::<u8>();
            let (t0, t1, mut t2) = unsafe { load8(p, p.add(64)) };
            t2 = unsafe { _mm512_maskz_mov_epi64(TAIL_MASK[r], t2) };
            if self.has_h {
                let lane = TAIL_POW_LANE[r];
                let (ra, rb, rc) = (
                    self.lane_cols[0][lane],
                    self.lane_cols[1][lane],
                    self.lane_cols[2][lane],
                );
                let (g0, g1, g2) = unsafe {
                    mul_reduce(
                        self.h0,
                        self.h1,
                        self.h2,
                        _mm512_set1_epi64(ra as i64),
                        _mm512_set1_epi64(rb as i64),
                        _mm512_set1_epi64(rc as i64),
                        _mm512_set1_epi64((20 * rb) as i64),
                        _mm512_set1_epi64((20 * rc) as i64),
                    )
                };
                self.h0 = _mm512_add_epi64(g0, t0);
                self.h1 = _mm512_add_epi64(g1, t1);
                self.h2 = _mm512_add_epi64(g2, t2);
            } else {
                self.h0 = t0;
                self.h1 = t1;
                self.h2 = t2;
                self.has_h = true;
            }
            self.pending_blocks = 0;
            let acc = unsafe { self.collapse() };
            finalize_limbs(acc, self.pad, out);
            return;
        }
        if r > 0 && self.has_h && !self.has_lanes {
            self.build_lanes();
        }
        let mut acc = unsafe { self.collapse() };
        if r > 0 {
            let (s1, s2) = (20 * self.r[1], 20 * self.r[2]);
            for i in 0..r {
                let src = unsafe { self.pending.as_ptr().add(i * 16) };
                acc = Self::fold_scalar(acc, src, self.r, s1, s2);
            }
        }
        finalize_limbs(acc, self.pad, out);
    }
}

#[cfg(feature = "zeroize")]
impl Drop for IfmaTailPoly {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.r.zeroize();
        self.pad.zeroize();
        self.lane_cols.zeroize();
        self.pending.zeroize();
        unsafe {
            core::ptr::write_volatile(&raw mut self.h0, _mm512_setzero_si512());
            core::ptr::write_volatile(&raw mut self.h1, _mm512_setzero_si512());
            core::ptr::write_volatile(&raw mut self.h2, _mm512_setzero_si512());
        }
    }
}
