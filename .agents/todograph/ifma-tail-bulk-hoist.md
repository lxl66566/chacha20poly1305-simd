---
id: ifma-tail-bulk-hoist
description: Hoist r8 broadcasts in IfmaTailPoly bulk rounds to enable r5/r6 wide tails in the <1 KiB direct band
status: open
priority: 3
type: task
created_at: 2026-12-17T19:04:32.71660328Z
updated_at: 2026-12-17T19:04:32.71660328Z
---
Currently r5/r6 wide-tail remainders win 4-15% in direct_wide but regress 2-4% in the single-pass <1 KiB direct path because IfmaTailPoly::round_group re-broadcasts the r8 multipliers per round and uses separate mul_reduce + add; IfmaPoly::absorb_blocks_bulk hoists the broadcasts. Hoisting them could make the wide tail viable across the direct band.