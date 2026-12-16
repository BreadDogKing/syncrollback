# D_dev source review intake status

2026-12-16 · En to Zh · preliminary, before adjudication

Two independent source-side human returns passed schema and immutable timing checks. Audio-window review removed two cases from the candidate. The original forms, clips, and notes remain preserved in the controlled workspace.

Two replacement talks were selected from the same source pool. Their windows do not overlap adjacent segment rows. They preserve the 20 short / 20 long duration split. Talk-level intersections remain zero against the training, development, probe, prior-experiment, pilot, and protected-set manifests. Each reviewer has two new anonymous cases to complete.

For the remaining 38 original source cases, preliminary agreement before adjudication is:

| Label | Word items | Agreement | Cohen kappa |
|---|---:|---:|---:|
| Common scorable target | 879 | 85.8% | 0.707 |
| Natural omission | 879 | 87.4% | 0.712 |
| Needs later disambiguation | 879 | 91.1% | 0.446 |
| Earliest observable turn | 879 | 95.7% | 0.953 |
| Physical partial word | 9,143 word-cut pairs | 99.92% | 0.986 |
| Weak function word | 9,143 word-cut pairs | 99.30% | 0.883 |

The full partial-word ordinal list matches for 304/310 cuts. The empty window/category flags agree on all 38 retained talks. For 291 cuts where both raters gave a numeric tail-pause estimate, 285 were exactly equal and 290 were within 80 ms. Unknown pause ratings are excluded from that distance calculation.

There are 228 source-word rows with at least one differing label, comprising 352 field-level disagreements. There are 153 cut rows with at least one differing label, comprising 209 field-level disagreements. Main difference counts include natural omission (111 word items), disambiguation (78), and target scorable status (125). A controlled worksheet is prepared for each disagreement. The independent ratings remain unchanged until adjudication.

One reference translation contains an error in an astronomy proper noun. It is flagged as a reference-data exception. Source-side labels follow the English recording and do not silently rewrite the reference.

## Admission state

- 38 audio-valid original talks have independent returns awaiting adjudication.
- Two replacement source forms per reviewer are pending.
- The repaired 40-talk manifest passes all talk-level exclusion checks.
- Difficulty grouping, fold-only threshold fitting, and the frozen protocol file are not complete.
- The PR5 798-item bilingual reviews remain at 0/798 for each reviewer.
- Six-arm decoding remains closed. pilot_200 remains paused, and confirm50 remains sealed.
