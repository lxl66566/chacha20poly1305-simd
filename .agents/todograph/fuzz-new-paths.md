---
id: fuzz-new-paths
description: Run cargo-fuzz differential validation over the new direct/tiny/tail code paths
status: done
priority: 1
type: task
created_at: 2026-12-17T18:33:02.657971405Z
updated_at: 2026-12-17T19:20:19.544953289Z
done_at: 2026-12-17T19:20:19.544953289Z
---

Bounded differential fuzz after the perf rounds (fuzz/run.sh, 45 s per backend, 1 fork job each, all backends in parallel): soft 329,501 / sse2 505,984 / avx2 777,869 / avx512 714,415 runs, 2.33M total, 0 crashes, no artifacts. Plus xcheck 30,000 cases (seed 12345) and the per-backend differential unit tests pass.