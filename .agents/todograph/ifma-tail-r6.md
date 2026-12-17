---
id: ifma-tail-r6
description: Extend wide-tail IFMA MAC to r=6 remainders if it measures faster
status: done
priority: 3
type: task
created_at: 2026-12-17T18:33:02.667430768Z
updated_at: 2026-12-17T19:04:32.714944173Z
done_at: 2026-12-17T19:04:32.714944173Z
---
Measured r=5/6 wide-tail remainders (AAD 16, base 7e45740 -> c1a3b17 + fix):

- direct_wide (>960 B): wins across 1057..1329 B (1057 -5.3/-5.6%, 1073 -6.4/-6.7%, 1185 -6.2/-12.9%, 1216 -8.9/-14.9%, 1313 -3.7/-11.2%).
- Single-pass direct band (<=960 B): regressed +2..4.5% at 320/448/576 B because `IfmaTailPoly`'s per-round broadcasts cost more than the scalar tail saves; 193/256 tiny-scalar routing regressed +11..22% and was dropped.
- Fix: r5/r6 wide tail restricted to `direct_wide`; single-pass direct paths keep the r==7 gate.
