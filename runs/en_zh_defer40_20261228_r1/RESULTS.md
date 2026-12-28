# Deferred audio on the English to Chinese development set

The eight arms were freshly decoded on the same 40 talks, with 325 non-final cuts and 40 final turns per arm. The two baselines differ only in the handling of empty submissions. Baseline commits audio to KV even on an empty turn. Defer only prepends the full uncommitted waveform after an empty submission and requests zero ordinary tail frames.

V1–V3 use the first six Legacy-K8 Readback heads with balanced C2. All six V and Fixed policies use deferral on immediate EOS and fully rejected drafts. Fixed@V1–V3 keep the per-cut plans from the previous K6 run as proposals. The actual total can differ from that of the corresponding dynamic policy after empty overrides. The comparison is exploratory and does not establish equal cost.

## Findings

The fresh baseline reproduced all 40 earlier baseline translations. Deferral alone reduced empty non-final turns from 84 to 62, but XCOMET-XL fell by 1.08 points, BLEU rose by 0.42 and CA-LAAL increased by 114 ms. The 12 talks without an original empty cut were unchanged. Of the 28 with such cuts, 24 changed. Counting identical translations as ties, XCOMET-XL favored deferral on 12 talks and baseline on 12, with 16 ties.

V1 led on XCOMET-XL, V3 on BLEU and V2 on chrF. Against the original baseline, all quality intervals shown below include zero. Against Defer only, V1 gained 2.29 XCOMET-XL points [0.22, 4.40] with a CA-LAAL increase of 200 ms [42, 354]. These are exploratory, unadjusted contrasts.

V2 and V3 each stalled for 16 consecutive non-final turns on the previous repetition case. Both received 776 old frames at the final turn, generated 48 tokens and stopped at the stream boundary. This is 15.36 seconds of incoming audio without new text. The corresponding fixed V2 control had a 15-turn stall. V3 gained 5.40 corpus BLEU over its previous run on all 40 talks. Excluding that one case, the gain was 1.63. The 40-talk result remains primary.

## Quality and latency

| Arm | BLEU | chrF | XCOMET-XL ×100 | CU-LAAL ms | CA-LAAL ms | RTF |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 28.398 | 25.030 | 76.146 | 1539.2 | 3827.0 | 1.680 |
| Defer only | 28.821 | 24.794 | 75.062 | 1379.5 | 3941.2 | 1.740 |
| V1 | 28.799 | 25.556 | 77.354 | 1312.0 | 4141.6 | 1.870 |
| V2 | 30.094 | 26.419 | 76.638 | 1334.6 | 4122.8 | 1.906 |
| V3 | 30.172 | 26.282 | 77.323 | 1288.7 | 4110.0 | 1.846 |
| Fixed@V1 | 29.290 | 25.754 | 75.818 | 1419.6 | 3677.4 | 1.688 |
| Fixed@V2 | 29.075 | 25.438 | 76.640 | 1350.4 | 3586.1 | 1.603 |
| Fixed@V3 | 29.085 | 25.921 | 75.909 | 1411.7 | 3870.0 | 1.715 |

## Paired differences from Baseline

| Arm | BLEU [95% CI] | XCOMET-XL [95% CI] | CA-LAAL ms [95% CI] |
|---|---:|---:|---:|
| Defer only | +0.42 [-2.09, +2.30] | -1.08 [-4.64, +2.38] | +114 [-175, +444] |
| V1 | +0.40 [-2.09, +2.93] | +1.21 [-2.49, +5.36] | +315 [+22, +646] |
| V2 | +1.70 [-1.33, +4.57] | +0.49 [-3.50, +4.50] | +296 [+30, +540] |
| V3 | +1.77 [-0.98, +4.34] | +1.18 [-2.74, +5.23] | +283 [+31, +509] |
| Fixed@V1 | +0.89 [-1.94, +3.51] | -0.33 [-4.03, +3.86] | -150 [-362, +38] |
| Fixed@V2 | +0.68 [-2.35, +3.50] | +0.49 [-3.37, +4.49] | -241 [-440, -65] |
| Fixed@V3 | +0.69 [-2.09, +3.44] | -0.24 [-4.26, +3.95] | +43 [-249, +351] |

## Audio receipts

| Arm | Empty / 325 | Fully rejected | Ordinary frames | Deferred frames | Total / cut | Peak carry |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 84 | 0 | 0 | 0 | 0.00 | 0 |
| Defer only | 62 | 0 | 0 | 4560 | 14.03 | 336 |
| V1 | 75 | 2 | 5155 | 7159 | 37.89 | 345 |
| V2 | 86 | 2 | 5419 | 13551 | 58.37 | 776 |
| V3 | 86 | 9 | 5506 | 13083 | 57.20 | 776 |
| Fixed@V1 | 78 | 0 | 4640 | 8769 | 41.26 | 500 |
| Fixed@V2 | 82 | 0 | 4819 | 12224 | 52.44 | 741 |
| Fixed@V3 | 70 | 0 | 5466 | 6253 | 36.06 | 308 |

Every turn was checked against the previous carry, absolute source origin and committed frame count. Old frames are counted when actually received, including the final turn. Deferred frames include any pending tail. Repeated deferrals count once per receipt.

## Reproduction and limits

The decode job completed on eight Ascend 910B3 devices in 15 min 20 s. The XCOMET-XL job completed on one Ascend 910B4-1 in 4 min 40 s. Both allocated 20 CPU cores and 120 GB per NPU. The 2,920 turn receipts and 320 scores passed coverage checks. A second aggregation with the previous metric code agreed on BLEU, chrF, XCOMET-XL, CU-LAAL, CA-LAAL, RTF and actual frame totals.

Use the step-500 short-window model, 960 ms arrivals, 20 ms frames, 15 s Whisper context, normalization on, padding mask off, explicit end prompt, 48-token generation limit, ordinary cap 35, E0 and unchanged fold thresholds. Use the configuration in experiment.json and the runner from PR #19. Call stream_single_utterance with defer_empty explicitly set to true for every arm except legacy_no_retain. Fixed uses fixed_holdback with the prior per-record quotas and no detector or observer. Run one arm per device. Source samples, model inputs and fixed plan are fingerprinted locally. No training or sealed-set evaluation was performed.

Score all 320 outputs with XCOMET-XL on one NPU. Use compare.py with one ordered list per policy, common talk IDs and paired references. measure consumes mt, ref, duration_ms, delays, elapsed and compute_ms. compare consumes the resulting fields, XL on the 100-point scale and per-talk counts. For corpus scores, each bootstrap draw aggregates Chinese BLEU and chrF sufficient statistics before rescoring. Other metrics are talk means. The same 2,000 draws and seed 20261216 are used across arms. Intervals are percentile intervals without multiplicity adjustment. CA-LAAL includes compute time. Timings can vary between devices and runs.

all.json contains the primary 40-talk comparison. prev_ denotes earlier K6 measurements used only for historical context. sensitivity38.json uses the two pre-existing exclusions. sensitivity39.json omits the earlier V3 repetition case for diagnosis. No public audio, references, translations or per-talk scores are included.
