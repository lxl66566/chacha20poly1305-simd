---
id: bench-refresh
description: Refresh perf data, charts and README with tourbillon across 4 ISA tiers
status: done
priority: 1
type: task
created_at: 2026-12-17T18:33:02.655549495Z
updated_at: 2026-12-17T19:06:34.847796709Z
done_at: 2026-12-17T19:06:34.847796709Z
---
Refreshed `perf/bench_results.json`, `perf/chart-throughput.svg`, `perf/chart-speedup.svg` and the README speedup table with tourbillon 0.4.1 (`--no-resume`, 44 rows per tier, no skipped rows) across soft/sse2/avx2/avx512. Bench ids match `perf/collect_results.py` `TIERS`; no script changes needed. New speedup ranges: tiny vs RustCrypto 1.02-2.49x, vs OpenSSL 2.5-4.2x, vs aws-lc-rs 0.95-1.2x; mid 1.03-1.90x / 1.6-2.5x / 1.15-1.24x; large 1.00-1.94x / 1.08-1.24x / 1.36-1.55x.
