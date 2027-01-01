# Activity-gated empty-turn recovery trigger

## Rule

After two consecutive non-final turns without accepted alphanumeric text, inspect C2 activity in the most recent 96 visible frames. A retry is eligible only when at least eight frames are active. On that turn, reconsider greedy EOS only when its probability is at most 0.95. Inspect at most the 16 highest-scoring candidates, excluding EOS and tokenizer special IDs. Choose the first one that decodes to non-space text without a replacement character and has probability at least 0.01. If no candidate qualifies, preserve EOS. Later EOS, the text safety controller and truncation guards remain unchanged. Empty audio continues to be deferred.

## Wait results

| Arm | Longest no-word run before → after | Talks with runs of at least 3 before → after | Largest gap between output times before → after | Maximum carry frames before → after | Overrides |
|---|---:|---:|---:|---:|---:|
| Defer only | 7 → 2 | 4 → 0 | 7,050 → 2,880 ms | 336 → 96 | 5 |
| V1 | 7 → 2 | 7 → 0 | 7,050 → 2,880 ms | 345 → 131 | 7 |
| V2 | 16 → 2 | 8 → 0 | 15,790 → 2,880 ms | 776 → 131 | 10 |
| V3 | 16 → 2 | 6 → 0 | 15,790 → 2,880 ms | 776 → 131 | 8 |
| Fixed@V1 | 10 → 2 | 5 → 0 | 10,560 → 2,880 ms | 500 → 116 | 8 |
| Fixed@V2 | 15 → 2 | 6 → 0 | 14,830 → 2,880 ms | 741 → 117 | 9 |
| Fixed@V3 | 6 → 2 | 5 → 0 | 6,720 → 2,880 ms | 308 → 119 | 8 |

Runs count consecutive non-final chunks with no accepted letter or digit. Two chunks contain 1.92 seconds of new audio without a word. The inter-emission gap uses the source-audio arrival clock, including the next chunk arrival. It excludes model compute. This is not a hard timeout: if recent audio is inactive, stop confidence exceeds the threshold, or no token candidate qualifies, the model can wait again. The two-turn maximum is observed on this 40-talk run.

The trigger made 55 overrides across the seven treated arms. No override consisted only of punctuation. In the sample that had a 16-turn empty run, the controller reconsidered EOS at three active-speech points and produced three nonempty prefixes before later waits resumed. This broke the uninterrupted stall. It did not remove the repeated nonce term or its explanation.

## Quality and cost

Against each same arm from the preceding unbounded-deferral run, V1 BLEU changed by -0.82 with paired 95% interval [-2.18, -0.01]. chrF changed by -1.06 [-2.11, -0.13]. XCOMET-XL changed by -0.58 [-1.97, +0.79]. V2 changed by -0.64 BLEU [-1.74, +0.17], -0.52 chrF [-1.53, +0.08], and approximately 0 XCOMET-XL [-1.19, +1.30]. V3 changed by -0.70 BLEU [-1.81, +0.05], -0.57 chrF [-1.56, +0.01], and +0.07 XCOMET-XL [-1.12, +1.34].

| Arm | BLEU before → after | chrF before → after | XCOMET-XL before → after | CA-LAAL before → after |
|---|---:|---:|---:|---:|
| Defer only | 28.82 → 29.21 | 24.79 → 25.52 | 75.06 → 75.75 | 3,941 → 4,033 ms |
| V1 | 28.80 → 27.98 | 25.56 → 24.50 | 77.35 → 76.78 | 4,142 → 4,200 ms |
| V2 | 30.09 → 29.45 | 26.42 → 25.89 | 76.64 → 76.63 | 4,123 → 4,130 ms |
| V3 | 30.17 → 29.47 | 26.28 → 25.71 | 77.32 → 77.39 | 4,110 → 4,130 ms |
| Fixed@V1 | 29.29 → 30.49 | 25.75 → 26.44 | 75.82 → 76.44 | 3,677 → 3,573 ms |
| Fixed@V2 | 29.08 → 29.86 | 25.44 → 26.04 | 76.64 → 76.55 | 3,586 → 3,810 ms |
| Fixed@V3 | 29.09 → 30.39 | 25.92 → 26.62 | 75.91 → 76.99 | 3,870 → 3,934 ms |

The V1 BLEU and chrF decline intervals exclude zero. The V2/V3 quality intervals span zero. Fixed@V2 CA-LAAL increased by 224 ms with paired interval [+73, +415] ms. The defer-only CA-LAAL also increased by 92 ms with paired interval [+2, +171] ms. The other listed quality and latency intervals span zero. These comparisons pair each run with its previous unbounded-deferral output on the same talk.

With the retry in effect, V2 and V3 maximum carry fell from 776 to 131 frames. V1 actual carry fell from 37.89 to 30.99 average frames per cut, V2 from 58.37 to 34.30, and V3 from 57.20 to 34.04. Fixed proposals were unchanged, though actual carry can diverge on empty turns. V2 and V3 shortened their C025 no-word streak from 16 turns to 2, but retained nonce-word repetition.

## Reproduction

Eight arms were freshly decoded on the same 40 En-to-Zh development talks, using six Legacy-K8 Readback heads, balanced C2, step-500 short-window weights, 960 ms chunks, E0 and the original fold thresholds. The unchanged Legacy arm had no deferral or retry. Two is a retry threshold, not a hard output deadline. The other seven set the wait limit to two. Each treated arm ran on one of eight Ascend 910B3 devices. A single-NPU XCOMET-XL job scored all 320 outputs. A second implementation of the prior metric pipeline agreed on BLEU, chrF, XCOMET-XL and latency.

The relevant streaming, semantic, sharding, development-review, proposed-module, fixed18 and paired-safety test set passed 181 tests. Frozen protocols and explicit quotas remain unchanged by default. No model training, sealed-set evaluation or human review was performed. This is development-only evidence with unadjusted paired intervals.
