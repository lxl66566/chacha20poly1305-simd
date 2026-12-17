---
id: avx2-direct-measure
description: Measure and tune AVX2 193..1024 B direct seal/open (commit 7e45740 unmeasured)
status: done
priority: 2
type: task
created_at: 2026-12-17T18:33:02.661241302Z
updated_at: 2026-12-17T19:04:32.711035966Z
done_at: 2026-12-17T19:04:32.711035966Z
---
Verified forced AVX2 (base 52a50cb -> 7e45740, interleaved A/B, Zen 4, ns/iter median):

- seal: 16 97->97, 65 197->137 (-30.6%), 96 192->138 (-28.1%), 128 184->150 (-18.3%), 192 192->176 (-8.5%), 193 329->232 (-29.5%), 256 260->220 (-15.2%), 384 331->267 (-19.4%), 512 358->339 (-5.5%), 640 404->368 (-8.9%), 768 437->407 (-6.9%), 960 509->460 (-9.6%), 1024 535->521 (-2.6%), 4096/64KiB/1MiB flat.
- open: 256 305->216 (-29.1%), 1024 584->510 (-12.6%), 1MiB 364->366 (+0.7% noise).
- Boundary 1025 B: seal 624->635 (+1.9%), open 670->678 (+1.2%) vs 52a50cb; `inline(never)` on `direct_cipher` did not change it, so left the direct kernels as-is. open_direct does not regress near 1024 B versus the fused medium path; both direct bands kept.
