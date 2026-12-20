# En→Zh V1, V2 and V3 development results

All dynamic arms and their matched Fixed controls completed the same 40 talk development set with 365 turns per arm. Settings used the `short_window_step500` checkpoint, C2, Legacy-K8, E0, `tau_commit=0.5`, 960 ms chunks, 15 s left context, normalization enabled and padding mask disabled. No training was run. `pilot_200` and `confirm50` remain sealed.

| Arm | Actual received old frames | BLEU | chrF | XCOMET-XL | CU-LAAL ms | CA-LAAL ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_retain` | 0 | 28.398 | 25.030 | 76.146 | 1539.2 | 4165.0 | 1.919 |
| `probe_only` | 2629 | 27.370 | 24.009 | 76.359 | 1520.4 | 4367.8 | 1.995 |
| Original full policy | 6472 | 28.212 | 24.751 | 75.292 | 1560.9 | 4405.6 | 2.125 |
| V1 | 5587 | 28.463 | 24.616 | 75.237 | 1545.7 | 4355.4 | 2.072 |
| V2 | 6266 | 29.053 | 25.263 | 74.769 | 1487.7 | 4395.3 | 2.048 |
| Fixed@probe_only | 2629 | 28.464 | 25.061 | 77.484 | 1509.9 | 4131.9 | 1.904 |
| Fixed@original full | 6472 | 28.694 | 24.778 | 77.239 | 1482.7 | 4140.7 | 1.919 |
| Fixed@V1 | 5587 | 28.075 | 24.407 | 77.932 | 1337.2 | 3800.9 | 1.698 |
| Fixed@V2 | 6266 | 28.783 | 25.066 | 77.462 | 1391.4 | 3948.5 | 1.777 |
| V3 | 6967 | 24.889 | 23.075 | 74.447 | 1602.3 | 4463.6 | 2.014 |
| Fixed@V3 | 6967 | 29.959 | 26.289 | 77.171 | 1420.4 | 3885.3 | 1.737 |

Each Fixed schedule came from actual per cut receipts including final-turn receipt. The V1, V2 and V3 schedules did not match an existing Fixed schedule at every cut, so each received a dedicated Fixed decode.

V2 frozen-history replay reproduced 43 changed actions and 646 fewer retained frames. In free decoding, V1 changed 63 actions and saved 1450 frames relative to its own unsplit rule. V2 changed 52 actions and saved 811 frames. Dynamic policy histories differ, so these free-decode counts do not need to match the frozen-history replay.

Talk-paired 2000 resample intervals are in `paired_contrasts_2000.json`. The sensitivity analysis excluding two preregistered talks is in `paired_sensitivity_38_talks.json`. Sentence-level BLEU and chrF use talk macro means in these bootstrap comparisons. The main table reports corpus BLEU and chrF.

The paired V2 minus original full estimates were +0.587 sentence BLEU with 95% CI [−0.122, +1.385], +0.445 chrF with CI [−0.111, +1.071], and −0.523 XCOMET-XL with CI [−2.058, +0.958]. CA-LAAL differed by −10.3 ms with CI [−222.6, +240.6]. V2 minus Fixed@V2 was +0.620 sentence BLEU with CI [−1.294, +2.386], +0.207 chrF with CI [−1.379, +1.631], −2.692 XCOMET-XL with CI [−6.405, +0.705], and +446.7 ms CA-LAAL with CI [+264.5, +647.2].

V3 made 32 actual truncations. Its dynamic BLEU, chrF and XCOMET-XL point estimates were below both the original full arm and Fixed@V3. A logged tail scan recorded a minimum generation probability of 0.326616, peak 257 and closed-window share 0.872351 before truncating the suffix. The target-specific effect remains subject to human confirmation.

V1/V2/V3 do not establish a stable quality and latency gain. V1 and V2 remain experimental implementations with mixed point estimates. I recommend withdrawing V3 because its translation scores fell below the original and matched Fixed controls while it truncated 32 suffixes. Stop adding further rules on this 40 talk set.

The local Qwen3-8B AI initial review produced 5830 target rows across 440 talk-policy trajectories. It marked 2594 by-observe targets correct, 1516 incorrect and 1720 unknown. Final outcomes were 2606 correct, 900 incorrect, 592 omitted and 1732 unknown. It proposed 4221 no-double-translation labels and left 1609 unknown. These are AI initial assessments only and every item remains pending human confirmation. The 118 partially parsed talk-policy outputs keep unparsed targets unknown. Existing P0 prefix safety opinions were reused only where the complete prior history and raw draft matched exactly. No prefix safety opinion is counted as target translation correctness.

Per sentence metrics and full turn histories remain in the controlled workspace. The public branch excludes audio, manifests, raw turn logs, the r6 workbook archive and row level XCOMET records. Stored timing provides total turn compute and semantic decision milliseconds. It does not separate model generation, Readback hook collection and audio encoding time. Fixed policies have no semantic observer decision time.
