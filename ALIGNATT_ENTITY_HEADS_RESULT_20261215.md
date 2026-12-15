# Speech AlignAtt head selection, En→Zh

## Finding

A frozen step-500 speech translation model has a stable set of readback attention heads for locating high-confidence named entities in long speech. The selected eight-head group's Translation Score was 0.729 on 1,000 discovery utterances and 0.604 on the independent recording-level holdout. This supports AlignAtt as an alignment signal for this checkpoint. No online translation quality or latency benefit was measured.

The selected zero-based layer/head pairs are (15,9), (15,11), (15,8), (19,27), (18,15), (12,24), (13,14), and (17,25).

## Data and annotation

The frozen discovery set contains 1,000 unique utterances from 431 recordings. Mean duration is 15.55 seconds, with 3.63 distinct named entities per utterance. The sample contains 982 machine-translated utterances and 18 utterances with human reference translations. Audio, sentence text, identifiers, and manifests are excluded from this review snapshot.

Candidate selection scanned the English transcript for names and entity-like phrases before model labeling. A bilingual model supplied word alignment, anchor type, and separate alignment and anchor confidence scores. Both scores had to be at least 0.80. A second request from the same model checked that paired names refer to the same entity. It did not see the initial confidence values. This second pass is model review, not human calibration.

## Results

Translation Score counts an entity target subword when its readback attention peak falls within the corresponding English speech frames. For each group, the mean probability is taken across heads before selecting the peak.

| Group | Discovery readback TS | Holdout readback TS |
| --- | ---: | ---: |
| Selected eight heads | 0.729 | 0.604 |
| Previously fixed eight-head reference | 0.267 | 0.321 |
| Fixed-seed random eight heads | 0.000 | 0.000 |
| Mean across all 1,152 heads | 0.000 | 0.000 |

The previous fixed group was selected in an earlier speech diagnostic. It is a historical reference and was not a previous AlignAtt winner. That earlier AlignAtt ranking was invalid.

Five talk-grouped folds selected eight heads from four training folds and scored the held-out fold. The selected sets overlapped the full discovery selection by 8, 8, 8, 8, and 7 heads. Exact group TS values on the five held-out folds were 0.774, 0.689, 0.742, 0.695, and 0.670.

The independent holdout preserved five complete recordings and their natural sentence distribution. Of 129 utterances, 67 had a projectable label, 41 had strict named-entity anchors, and 88 had no strict named anchor. The strict subset contained 201 target subwords. Selected-group readback TS exceeded the prior fixed reference by 0.284, with a paired recording-bootstrap 95% interval of [0.185, 0.437]. The interval uses five recordings and 41 strict-anchor utterances, so the result needs wider validation.

## Verification and limits

- Ascend 910B evaluation covered all 1,000 utterances. Exact group scores were recomputed after freezing the selected set.
- Five-fold selection overlap was at least 7 of 8 heads in every fold.
- The separate holdout was evaluated once after head selection.
- The CPU suite in this review snapshot passed 234 tests. A compatibility guard also handles older PEFT releases without newer LoRAConfig flags. A 13-utterance 910B implementation check matched 964,224 individual-head and 2,511 group peaks against an independent probability calculation.
- Confidence ratings were not calibrated against human labels. Most discovery utterances have machine translations.
- This experiment measures entity alignment. It does not measure translation quality, streaming delay, or downstream policy benefit.

## Reviewer questions

1. Is five-recording holdout evidence sufficient to proceed to a larger independent corpus?
2. Should the next test use a fixed-budget streaming intervention with the selected group, all heads, and a no-attention control?
3. What human annotation sample would provide an adequate calibration estimate for the model-rated anchor confidence?
