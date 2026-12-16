# En→Zh 960 ms pre-decode retain comparison

This run implements the 2026-12-16 review memo's three-arm follow-up. It freezes the original short-window step-500 model, the original C2 probe, the same 60-sentence manifest/order, greedy decoding, 48-token turn cap, true final prompt, normalized Whisper with 15 s left context, no padding mask, and no external draft truncation/KV cap.

The arms are `pre_decode_c2`, `pre_decode_fixed`, and `pre_decode_mfa`. For each non-final turn, choose R before drafting and pass exactly D=S−R acoustic embeddings to `draft_turn`; `commit_turn` receives the same adapted embedding tensor and commits exactly K=D frames. Final turns force R=0. Fixed quotas derive from the frozen original C2 receipts, allocated by manifest order; MFA quotas reproduce the frozen per-cut word-boundary plan with a 35-frame cap.

`schedule.json` must match physical budgets: natural C2/Fixed/MFA 1496/1496/1625 frames; hard 1787/1787/2259. Every output row records S, D, K, the planned R, and the source interval actually passed to draft. Acceptance requires 180 unique trajectories, 60 per arm, all quotas matching, contiguous draft source intervals within each utterance, and zero cross-turn repeated draft frames. The experiment remains a development result. Independent bilingual review results are summarized in `HUMAN_REVIEW.md`.

The 900 prior rows and frozen manifest remain unchanged. `confirm50` stays sealed, `pilot_200` stays paused, and the original 128-talk silence failure is retained without rerun.
