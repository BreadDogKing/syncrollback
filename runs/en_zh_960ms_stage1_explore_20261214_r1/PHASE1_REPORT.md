# Phase 1 execution report

2026-12-14. Exploratory En→Zh only. [Reviewer handoff](REVIEW_HANDOFF.md) · [Audit](PHASE1_AUDIT_ADDENDUM.md).

## Probe on causal visible prefixes

At each non-final 960 ms cut, encode only the available waveform with up to 15 s of left context. Run the frozen Probe on the visible slice (threshold 0.5, peak 0.35, margin 1 frame, fallback 17, cap 35). For MFA word interval `(s,e)`, the main criterion is `s + 20 ms < t < e - 20 ms`; sensitivity uses `s < t < e`. Of 722 cuts, 634 are scored in the main analysis. False retains: 1/23 boundary and 2/89 silence.

| Split | Scored cuts | Positive | Negative | Recall | Precision | F1 | Complete onset-to-cut history in next-turn encoder input | Silence false-retain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Main (>20 ms both sides) | 634 | 522 | 112 | 0.352 | 0.984 | 0.519 | 0.320 | 0.022 |
| Word-interior sensitivity | 722 | 610 | 112 | 0.325 | 0.985 | 0.488 | 0.292 | 0.022 |

The main frame contains 88 strict-word-interior sensitivity exclusions and 23 boundary plus 89 silence negatives. The frozen probe retained zero frames at 521/722 cuts; the next-turn encoder input contains the complete old waveform from word onset to current cut for 167/522 positive cuts. This prefix replay did not run LLM decoding, so the coverage figure is not LLM receive evidence or translation-recovery evidence. Seven positive cuts require more than the 35-frame cap for full onset-to-cut coverage. The result is insufficient for the online probe gate. No threshold was tuned on pilot.

## Four-config 35-row diagnostic

The same earlier 15+20 IDs were re-run once each on one Ascend 910B with short-window step500 and `no_retain`; this is not independent quality evidence. XCOMET-XL uses raw scores, not percentages. The four arms ran in table order in one pass; timing is descriptive.

| Split | Config | BLEU | chrF | XCOMET-XL | Empty | Repeat 6-gram | CA-LAAL ms | CU-LAAL ms | Mean emit CA ms | Mean compute ms/turn | P50 / P95 ms | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sanity15 | unmerged_native | 23.76 | 21.14 | 0.8209 | 0 | 0 | 3241 | 1277 | 6819 | 1471 | 1396 / 2540 | 1.677 |
| sanity15 | unmerged_batch | 24.13 | 21.37 | 0.8182 | 0 | 0 | 2607 | 1242 | 5284 | 983 | 787 / 2025 | 1.122 |
| sanity15 | merged_native | 24.70 | 21.77 | 0.8088 | 0 | 0 | 2293 | 1281 | 4918 | 858 | 801 / 1371 | 0.979 |
| sanity15 | merged_batch | 24.68 | 21.77 | 0.8006 | 0 | 0 | 1987 | 1283 | 4524 | 601 | 478 / 1188 | 0.685 |
| holdout20 | unmerged_native | 19.97 | 18.03 | 0.7407 | 0 | 0 | 3230 | 1472 | 7140 | 1547 | 1497 / 2592 | 1.724 |
| holdout20 | unmerged_batch | 20.05 | 18.05 | 0.7369 | 0 | 0 | 2566 | 1472 | 5628 | 1071 | 858 / 2076 | 1.193 |
| holdout20 | merged_native | 20.61 | 18.49 | 0.7357 | 0 | 0 | 2407 | 1485 | 5266 | 953 | 882 / 1488 | 1.062 |
| holdout20 | merged_batch | 19.43 | 17.86 | 0.7256 | 0 | 0 | 2103 | 1484 | 4795 | 656 | 542 / 1195 | 0.731 |

## Output equivalence and gate

| Split | Config vs unmerged native | Exact final text | Exact text + per-turn action |
|---|---|---:|---:|
| sanity15 | unmerged_batch | 11/15 | 11/15 |
| sanity15 | merged_native | 6/15 | 6/15 |
| sanity15 | merged_batch | 5/15 | 5/15 |
| holdout20 | unmerged_batch | 19/20 | 19/20 |
| holdout20 | merged_native | 16/20 | 16/20 |
| holdout20 | merged_batch | 15/20 | 15/20 |

The merge and batched paths change greedy outputs; no semantic adjudication was performed, so neither is accepted as the common pilot path. Keep native unmerged inference. Single-run timing and BLEU/XCOMET shifts do not establish a quality or deployment gain.

## Decision

**Do not start pilot_200.** The frozen online probe recalls 184/522 strict positive cuts (35.2%) and delivered complete old-waveform coverage on 167/522 (32.0%). The proposal gate requires revisiting the detector on the causally valid split before the 200-row policy comparison. Do not tune its thresholds on pilot; any future threshold/weight change needs a new frozen training/dev split and independent prefix replay. The matched-budget five-policy study, 200-row human source/translation adjudication, clustered uncertainty, and fixed-prefix mechanism replay remain pending. The 35-row comparison does not open confirm50; confirm50 remains sealed.

Underlying per-run summaries, predictions, and turn ledgers remain in the controlled experiment workspace and are not included in this public review snapshot.
