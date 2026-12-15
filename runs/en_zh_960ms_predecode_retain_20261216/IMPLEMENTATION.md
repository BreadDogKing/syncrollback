# Implementation and validation

The streaming runner now supports `pre_decode_c2`, `pre_decode_fixed`, and `pre_decode_mfa`. Each policy selects the retained tail before draft generation. It passes the same `S−R` adapted speech prefix to draft generation and KV commit. Final turns set R to zero. Turn receipts record full encoder length S, draft length D, commit length K, source interval, and cross-turn source-frame overlap.

`audit_translation` recognizes the new policies and validates their physical frame quotas. Fixed schedules follow the original C2 receipts in manifest order. MFA follows the previously frozen word-boundary schedule with the 35-frame cap.

Validation on this review snapshot completed in the CPU container with 246 repository tests passing. The run disabled optional `torch_npu` and `bitsandbytes` imports for CPU-only collection. The real 910B decoding run produced 180 unique trajectories. Independent receipt checks verified the natural budgets of 1,496/1,496/1,625 frames and hard budgets of 1,787/1,787/2,259. Every row passed S/D/K, contiguous source-interval, and zero repeated-frame checks. NPU XCOMET-XL scored all 180 rows on Ascend 910B.

The experiment uses the frozen En→Zh 60-sentence development manifest and reports AI initial ratings. Independent bilingual review and listening review remain pending. The result report describes this limit and avoids treating preflight or automatic ratings as human validation.
