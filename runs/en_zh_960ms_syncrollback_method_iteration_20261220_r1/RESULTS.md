# En→Zh V1 and V2 development results

The frozen 40 talk development set was decoded with the `short_window_step500` checkpoint, C2, Legacy-K8, E0, `tau_commit=0.5`, 960 ms chunks, 15 s left context, normalization enabled, and padding mask disabled. No training was run. `pilot_200` and `confirm50` remain sealed.

V1 and V2 each completed 40 talks and 365 turns. Their Fixed controls used the actual total received old-frame budgets, including final-turn receipts, and were generated as separate schedules. Baseline and full-policy trajectories were reused only where every per-cut quota matched exactly.

| Arm | Actual received old frames | BLEU | chrF | XCOMET-XL | CU-LAAL ms | CA-LAAL ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_retain | 0 | 28.398 | 25.030 | 76.146 | 1635.4 | 4211.2 | 1.880 |
| Probe_only | 2629 | 27.370 | 24.009 | 76.359 | 1616.8 | 4416.3 | 1.964 |
| Original full policy | 6472 | 28.212 | 24.751 | 75.292 | 1621.6 | 4434.8 | 2.084 |
| V1 | 5587 | 28.463 | 24.616 | 75.237 | 1611.0 | 4386.6 | 2.056 |
| V2 | 6266 | 29.053 | 25.263 | 74.769 | 1563.1 | 4431.7 | 2.042 |
| Fixed@Probe_only | 2629 | 28.464 | 25.061 | 77.484 | 1608.9 | 4180.0 | 1.860 |
| Fixed@Original full | 6472 | 28.694 | 24.778 | 77.239 | 1568.6 | 4181.6 | 1.930 |
| Fixed@V1 | 5587 | 28.075 | 24.407 | 77.932 | 1432.4 | 3860.9 | 1.673 |
| Fixed@V2 | 6266 | 28.783 | 25.066 | 77.462 | 1481.9 | 3995.4 | 1.775 |

The frozen-history single-step V2 replay changed 43 actions and retained 646 fewer frames. In free decoding, V1 changed 63 actions and saved 1450 frames relative to its own unsplit rule. V2 changed 52 actions and saved 811 frames relative to its own unsplit rule. Free-decoding actions differ from frozen-history replay because each policy develops its own translation and coverage history.

The point estimates do not establish a stable quality and latency gain. V1 improves BLEU by 0.251 over the original full policy while chrF falls by 0.135 and XCOMET-XL by 0.055. V2 improves BLEU by 0.841 and chrF by 0.512 while XCOMET-XL falls by 0.523 and CA-LAAL is nearly unchanged. The matched Fixed results also show lower CA-LAAL and RTF, with V1 quality lower than its Fixed control and V2 BLEU/chrF close to its Fixed control.

Talk-paired confidence intervals and the C025/C039 exclusion sensitivity analysis remain pending. Word-level timely correctness, first irreversible error, omissions, late translation, duplicate translation, recovery, and truncation safety have not received human review. AI initial labels remain unconfirmed. V3 has code and focused CPU regression coverage but has not been decoded. No method is recommended for retention from these point estimates alone.

The corrected r6 workbook and reviewer archive remain in the controlled workspace and are not included in this branch.
