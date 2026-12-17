//! Throughput benchmark: this crate vs the RustCrypto `chacha20poly1305` fork
//! vs aws-lc-rs (AWS-LC, runtime auto-dispatch like OpenSSL).
//!
//! Run: `cargo bench --bench aead`
//!
//! Bench ids embed the active backend label (ours) and the `--cfg`-selected
//! RustCrypto chacha20/poly1305 backends, so runs from different builds stay
//! distinguishable; tourbillon keys its result history by the bench binary's
//! fingerprint, so differently pinned builds never overwrite each other's
//! cached results.
//!
//! ```text
//! RUSTFLAGS='--cfg chacha20poly1305_backend="avx2" -Ctarget-feature=+avx2 \
//!            --cfg chacha20_backend="avx2"' cargo bench --bench aead
//! ```
//!
//! aws-lc-rs exposes no XChaCha20-Poly1305, so it only takes part in the
//! plain ChaCha20-Poly1305 seal/open groups.
//!
//! `-- --json <path>` writes the machine-readable run document consumed by
//! `perf/collect_results.py`; `-- --compare latest` A/B-compares against the
//! most recent stored run of the same bench binary.

use std::hint::black_box;

use awslc::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};
use chacha20poly1305_simd::{ChaCha20Poly1305, XChaCha20Poly1305, active_backend};
use rustcrypto::{
    ChaCha20Poly1305 as RcCipher, XChaCha20Poly1305 as RcXCipher,
    aead::{Aead, AeadInOut, KeyInit, Payload as RcPayload, inout::InOutBuf},
};
use tourbillon::{RegistryBuilder, Throughput, bench_fn, main_with};

/// aws-lc-rs bench id: single series, CPU auto-dispatch (no cfg variants).
const AWSLC_ID: &str = "awslc";

const KEY: [u8; 32] = [0x24u8; 32];
const NONCE: [u8; 12] = [0x42u8; 12];
const XNONCE: [u8; 24] = [0x42u8; 24];
const AAD: [u8; 16] = [0xaau8; 16];

const SIZES: &[usize] = &[
    16,
    31,
    64,
    128,
    256,
    512,
    1024,
    4096,
    16 * 1024,
    65_536,
    262_144,
    1_048_576,
];

fn awslc_key(key: &[u8; 32]) -> LessSafeKey {
    LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, key).expect("aws-lc key init"))
}

/// Label for our side: the forced backend name, or the probed one in auto mode.
fn ours_tag() -> String {
    active_backend().to_owned()
}

/// Label for the RustCrypto side: which `--cfg`-selected chacha20/poly1305
/// backends the reference build uses (`auto` = runtime autodetection).
fn rustcrypto_tag() -> String {
    let chacha = if cfg!(chacha20_backend = "soft") {
        "soft"
    } else if cfg!(chacha20_backend = "sse2") {
        "sse2"
    } else if cfg!(chacha20_backend = "avx2") {
        "avx2"
    } else if cfg!(chacha20_backend = "avx512") {
        "avx512"
    } else if cfg!(chacha20_avx512) {
        "auto(<=avx512)"
    } else {
        "auto(<=avx2)"
    };
    let poly = if cfg!(poly1305_backend = "soft") {
        "soft"
    } else {
        "auto(avx2|soft)"
    };
    format!("rc-{chacha}+poly-{poly}")
}

fn seal_benches(mut reg: RegistryBuilder) -> RegistryBuilder {
    let (ours_tag, rc_tag) = (ours_tag(), rustcrypto_tag());
    for &size in SIZES {
        let mut ours_buf = vec![0u8; size];
        let ours = ChaCha20Poly1305::new(KEY);
        reg = reg.bench(
            bench_fn(
                &format!("seal/chacha20poly1305/{ours_tag}/{size}"),
                move || {
                    let _ = black_box(ours.encrypt_in_place_detached(
                        black_box(&NONCE),
                        black_box(&AAD),
                        &mut ours_buf,
                    ));
                },
            )
            .throughput(Throughput::Bytes(size as u64)),
        );

        let mut rc_buf = vec![0u8; size];
        let theirs = RcCipher::new(&rustcrypto::Key::from(KEY));
        let rnonce = rustcrypto::Nonce::from(NONCE);
        reg = reg.bench(
            bench_fn(
                &format!("seal/chacha20poly1305/{rc_tag}/{size}"),
                move || {
                    let _ = black_box(theirs.encrypt_inout_detached(
                        black_box(&rnonce),
                        black_box(&AAD),
                        InOutBuf::from(&mut rc_buf[..]),
                    ));
                },
            )
            .throughput(Throughput::Bytes(size as u64)),
        );

        let mut awslc_buf = vec![0u8; size];
        let awslc = awslc_key(&KEY);
        reg = reg.bench(
            bench_fn(
                &format!("seal/chacha20poly1305/{AWSLC_ID}/{size}"),
                move || {
                    let _ = black_box(awslc.seal_in_place_separate_tag(
                        Nonce::assume_unique_for_key(NONCE),
                        Aad::from(AAD),
                        &mut awslc_buf,
                    ));
                },
            )
            .throughput(Throughput::Bytes(size as u64)),
        );
    }
    reg
}

fn open_benches(mut reg: RegistryBuilder) -> RegistryBuilder {
    let ours_tag = ours_tag();
    let ours = ChaCha20Poly1305::new(KEY);
    let mut ours_buf = vec![0u8; 1 << 20];
    let tag = ours
        .encrypt_in_place_detached(&NONCE, &AAD, &mut ours_buf)
        .unwrap();
    reg = reg.bench(
        bench_fn(
            &format!("open/chacha20poly1305/{ours_tag}/1MiB"),
            move || {
                let _ = black_box(ours.decrypt_in_place_detached(
                    black_box(&NONCE),
                    black_box(&AAD),
                    &mut ours_buf,
                    black_box(&tag),
                ));
            },
        )
        .throughput(Throughput::Bytes(1 << 20)),
    );

    let awslc = awslc_key(&KEY);
    let mut awslc_buf = vec![0u8; 1 << 20];
    let awslc_tag = awslc
        .seal_in_place_separate_tag(
            Nonce::assume_unique_for_key(NONCE),
            Aad::from(AAD),
            &mut awslc_buf,
        )
        .expect("aws-lc seal");
    reg = reg.bench(
        bench_fn(
            &format!("open/chacha20poly1305/{AWSLC_ID}/1MiB"),
            move || {
                let _ = black_box(awslc.open_in_place_separate_tag(
                    Nonce::assume_unique_for_key(NONCE),
                    Aad::from(AAD),
                    awslc_tag.as_ref(),
                    &mut awslc_buf,
                ));
            },
        )
        .throughput(Throughput::Bytes(1 << 20)),
    );

    reg
}

fn xchacha_benches(mut reg: RegistryBuilder) -> RegistryBuilder {
    let (ours_tag, rc_tag) = (ours_tag(), rustcrypto_tag());
    for &size in &[1024usize, 1 << 20] {
        let ours = XChaCha20Poly1305::new(KEY);
        let mut ours_buf = vec![0u8; size];
        reg = reg.bench(
            bench_fn(
                &format!("seal/xchacha20poly1305/{ours_tag}/{size}"),
                move || {
                    let _ = black_box(ours.encrypt_in_place_detached(
                        black_box(&XNONCE),
                        black_box(&AAD),
                        &mut ours_buf,
                    ));
                },
            )
            .throughput(Throughput::Bytes(size as u64)),
        );

        let pt = vec![0u8; size];
        let theirs = RcXCipher::new(&rustcrypto::Key::from(KEY));
        let rxnonce = rustcrypto::XNonce::from(XNONCE);
        reg = reg.bench(
            bench_fn(
                &format!("seal/xchacha20poly1305/{rc_tag}/{size}"),
                move || {
                    let _ = black_box(theirs.encrypt(
                        black_box(&rxnonce),
                        black_box(RcPayload {
                            msg: &pt,
                            aad: &AAD,
                        }),
                    ));
                },
            )
            .throughput(Throughput::Bytes(size as u64)),
        );
    }
    reg
}

fn alloc_benches(mut reg: RegistryBuilder) -> RegistryBuilder {
    let (ours_tag, rc_tag) = (ours_tag(), rustcrypto_tag());
    let pt = vec![0u8; 1 << 20];
    let ours = ChaCha20Poly1305::new(KEY);
    let theirs = RcCipher::new(&rustcrypto::Key::from(KEY));
    let rnonce = rustcrypto::Nonce::from(NONCE);
    let pt_rc = pt.clone();
    reg = reg
        .bench(
            bench_fn(
                &format!("alloc/chacha20poly1305/{ours_tag}/1MiB"),
                move || {
                    let _ = black_box(ours.encrypt(black_box(&NONCE), black_box(pt.as_slice())));
                },
            )
            .throughput(Throughput::Bytes(1 << 20)),
        )
        .bench(
            bench_fn(
                &format!("alloc/chacha20poly1305/{rc_tag}/1MiB"),
                move || {
                    let _ = black_box(theirs.encrypt(
                        black_box(&rnonce),
                        black_box(RcPayload {
                            msg: &pt_rc,
                            aad: b"",
                        }),
                    ));
                },
            )
            .throughput(Throughput::Bytes(1 << 20)),
        );
    reg
}

fn main() {
    let reg = RegistryBuilder::new();
    main_with(alloc_benches(xchacha_benches(open_benches(seal_benches(
        reg,
    )))));
}
