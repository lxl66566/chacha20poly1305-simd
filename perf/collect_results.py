#!/usr/bin/env python3
"""Collect tourbillon bench means into bench_results.json.

Each ISA tier is benched in its own CARGO_TARGET_DIR (different RUSTFLAGS
cannot share one cargo cache), produced by e.g.:

    RUSTFLAGS='--cfg chacha20poly1305_backend="avx512" --cfg chacha20_backend="avx512" \
        --cfg chacha20_avx512 -Ctarget-feature=+avx2,+avx512f,+avx512vl,+avx512ifma' \
    CARGO_TARGET_DIR=target/bench-avx512 cargo bench --bench aead -- \
        --json target/bench-avx512/tourbillon.json

(soft/sse2/avx2 analogous; see README "Performance".) OpenSSL medians come
from perf/openssl.csv (seal, EVP_chacha20_poly1305). aws-lc-rs is CPU
auto-dispatch (one series) and is read from the avx512 tier run.
"""

import csv
import json
import os

SIZES = [16, 31, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 262144, 1048576]

# tier -> (target dir, our bench-id backend tag, RustCrypto bench-id backend tag)
TIERS = {
    "soft": ("target/bench-soft", "soft", "rc-soft+poly-soft"),
    "sse2": ("target/bench-sse2", "sse2", "rc-sse2+poly-soft"),
    "avx2": ("target/bench-avx2", "avx2", "rc-avx2+poly-auto(avx2|soft)"),
    "avx512": (
        "target/bench-avx512",
        "avx512-ifma",
        "rc-avx512+poly-auto(avx2|soft)",
    ),
}


def load_tier(root):
    """Map bench id -> mean ns/iter from a tier's tourbillon JSON run."""
    with open(os.path.join(root, "tourbillon.json")) as f:
        doc = json.load(f)
    return {r["id"]: r["estimate"]["mean_ns"] for r in doc["results"]}


def seal_id(backend, size):
    return f"seal/chacha20poly1305/{backend}/{size}"


def open_id(backend):
    return f"open/chacha20poly1305/{backend}/1MiB"


data: dict = {"ours": {}, "rustcrypto": {}, "awslc": {}, "openssl": {}, "open_1mib": {}}
tiers = {tier: (root, load_tier(root)) for tier, (root, _, _) in TIERS.items()}
for tier, (_, ours_tag, rc_tag) in TIERS.items():
    _, means = tiers[tier]
    data["ours"][tier] = [means[seal_id(ours_tag, s)] for s in SIZES]
    data["rustcrypto"][tier] = [means[seal_id(rc_tag, s)] for s in SIZES]
    # Open is only benched at 1 MiB.
    data["open_1mib"][tier] = means[open_id(ours_tag)]

# aws-lc-rs: single auto-dispatch series, benched with the avx512 tier run.
_, avx512_means = tiers["avx512"]
data["awslc"]["auto"] = [avx512_means[seal_id("awslc", s)] for s in SIZES]
data["open_1mib"]["awslc"] = avx512_means[open_id("awslc")]

with open("perf/openssl.csv") as f:
    r = list(csv.reader(f))[1:]
    data["openssl"]["auto"] = [float(row[1]) for row in r]

data["sizes"] = SIZES
with open("perf/bench_results.json", "w") as f:
    json.dump(data, f, indent=1)


def mib(ns, s):
    return s / ns * 1000 / 1.048576


print(f"{'size':>8} | " + " | ".join(f"{t:>7}" for t in TIERS) + " |  awslc | openssl")
for i, s in enumerate(SIZES):
    row = [f"{mib(data['ours'][t][i], s):7.0f}" for t in TIERS]
    aw = f"{mib(data['awslc']['auto'][i], s):7.0f}"
    ossl = f"{mib(data['openssl']['auto'][i], s):7.0f}"
    print(f"{s:>8} | " + " | ".join(row) + f" | {aw} | {ossl}")
print(
    "open 1MiB (MiB/s):",
    {t: round(mib(v, 1 << 20)) for t, v in data["open_1mib"].items()},
)
