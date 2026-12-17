//! Compact scalar Poly1305 for tiny messages.
//!
//! The wide IFMA/AVX2 states zero several hundred bytes at initialization and
//! route every block through a deferred cache; for a handful of blocks that
//! fixed cost exceeds the arithmetic. This 3-limb radix-2^44 scalar chain
//! absorbs the AAD, ciphertext and length blocks directly from their slices
//! (zero-padding each segment as needed) and matches the IFMA backend's
//! scalar reduction.

const M44: u64 = (1 << 44) - 1;
const M42: u64 = (1 << 42) - 1;
const HIBIT: u64 = 1 << 40;

pub(crate) type Limb3 = [u64; 3];

struct TinyPoly {
    r: Limb3,
    s1: u64,
    s2: u64,
    pad: [u64; 2],
    h: Limb3,
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn clamp_r(key: &[u8; 16]) -> Limb3 {
    let lo = u64::from_le_bytes(key[..8].try_into().unwrap()) & 0x0fff_fffc_0fff_ffff;
    let hi = u64::from_le_bytes(key[8..].try_into().unwrap()) & 0x0fff_fffc_0fff_fffc;
    [lo & M44, ((lo >> 44) | (hi << 20)) & M44, hi >> 24]
}

/// `a·r` mod (2^130−5) with lazy reduction (scalar twin of the IFMA
/// backend's round).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn mul44s(a: Limb3, r: Limb3, s1: u64, s2: u64) -> Limb3 {
    let (a0, a1, a2) = (u128::from(a[0]), u128::from(a[1]), u128::from(a[2]));
    let (r0, r1, r2) = (u128::from(r[0]), u128::from(r[1]), u128::from(r[2]));
    let d0 = a0 * r0 + a1 * u128::from(s2) + a2 * u128::from(s1);
    let d1 = a0 * r1 + a1 * r0 + a2 * u128::from(s2);
    let d2 = a0 * r2 + a1 * r1 + a2 * r0;
    let d1 = d1 + (d0 >> 44);
    let d0 = d0 & u128::from(M44);
    let d2 = d2 + (d1 >> 44);
    let d1 = d1 & u128::from(M44);
    let d0 = d0 + 5 * (d2 >> 42);
    let d2 = d2 & u128::from(M42);
    let d1 = d1 + (d0 >> 44);
    let d0 = d0 & u128::from(M44);
    [d0 as u64, d1 as u64, d2 as u64]
}

impl TinyPoly {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(key: &[u8; 32]) -> Self {
        let r = clamp_r(key[..16].try_into().unwrap());
        Self {
            r,
            s1: 20 * r[1],
            s2: 20 * r[2],
            pad: [
                u64::from_le_bytes(key[16..24].try_into().unwrap()),
                u64::from_le_bytes(key[24..32].try_into().unwrap()),
            ],
            h: [0; 3],
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn absorb_block(&mut self, block: &[u8; 16]) {
        let lo = u64::from_le_bytes(block[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(block[8..].try_into().unwrap());
        let b = [
            lo & M44,
            ((lo >> 44) | (hi << 20)) & M44,
            (hi >> 24) | HIBIT,
        ];
        self.h = mul44s(
            [self.h[0] + b[0], self.h[1] + b[1], self.h[2] + b[2]],
            self.r,
            self.s1,
            self.s2,
        );
    }

    /// Absorb `data` followed by zero padding to a 16-byte boundary.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn absorb_padded(&mut self, data: &[u8]) {
        let (chunks, rem) = data.as_chunks::<16>();
        for block in chunks {
            self.absorb_block(block);
        }
        if !rem.is_empty() {
            let mut last = [0u8; 16];
            last[..rem.len()].copy_from_slice(rem);
            self.absorb_block(&last);
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn finalize(self, out: &mut [u8; 16]) {
        finalize_limbs(self.h, self.pad, out);
    }
}

/// Carry-chain, conditional subtraction of `p`, `+ pad` mod 2^128, emit.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn finalize_limbs(h: Limb3, pad: [u64; 2], out: &mut [u8; 16]) {
    let (mut h0, mut h1, mut h2) = (h[0], h[1], h[2]);
    h1 += h0 >> 44;
    h0 &= M44;
    h2 += h1 >> 44;
    h1 &= M44;
    h0 += 5 * (h2 >> 42);
    h2 &= M42;
    h1 += h0 >> 44;
    h0 &= M44;

    let g0 = h0 + 5;
    let c = g0 >> 44;
    let g0 = g0 & M44;
    let g1 = h1 + c;
    let c = g1 >> 44;
    let g1 = g1 & M44;
    let g2 = (h2 + c).wrapping_sub(1 << 42);
    let use_g = (g2 >> 63).wrapping_sub(1);
    h0 = (g0 & use_g) | (h0 & !use_g);
    h1 = (g1 & use_g) | (h1 & !use_g);
    h2 = ((g2 & M42) & use_g) | (h2 & !use_g);

    let lo = h0 | (h1 << 44);
    let hi = (h1 >> 20) | (h2 << 24);
    let (lo, c) = lo.overflowing_add(pad[0]);
    let hi = hi.wrapping_add(pad[1]).wrapping_add(u64::from(c));
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..].copy_from_slice(&hi.to_le_bytes());
}

#[cfg(feature = "zeroize")]
impl Drop for TinyPoly {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.r.zeroize();
        self.s1.zeroize();
        self.s2.zeroize();
        self.pad.zeroize();
        self.h.zeroize();
    }
}

/// One-shot Poly1305 over the AEAD stream
/// `AAD ‖ pad ‖ msg ‖ pad ‖ (aad_len, msg_len)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn mac_padded(key: &mut [u8; 32], aad: &[u8], msg: &[u8], out: &mut [u8; 16]) {
    let mut p = TinyPoly::new(key);
    crate::poly1305::clear_key(key);
    p.absorb_padded(aad);
    p.absorb_padded(msg);
    let mut lengths = [0u8; 16];
    lengths[..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
    lengths[8..].copy_from_slice(&(msg.len() as u64).to_le_bytes());
    p.absorb_block(&lengths);
    p.finalize(out);
}
