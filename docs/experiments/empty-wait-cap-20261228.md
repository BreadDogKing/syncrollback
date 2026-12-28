# Activity-gated empty-turn recovery trigger

New runs that defer empty audio have a bounded first-step retry after two consecutive non-final turns without accepted text. Before a turn, use C2 activity in the last at most 96 frames of visible audio. A retry is eligible only when at least eight frames are active and the turn is not final. On the retry turn, if greedy decoding would immediately emit EOS and its stop probability is no greater than 0.95, inspect at most the 16 highest-logit candidates. Choose the highest-ranked candidate that is not EOS, an ImEnd or another tokenizer special ID, decodes to non-space text without a replacement character, and has probability at least 0.01. If none qualifies, preserve EOS. The raw first-step EOS probability and normal later EOS behavior remain unchanged.

Count empty streaks as turns that commit no Unicode letter or digit. Punctuation alone does not reset the streak. The retry occurs only on the turn after two such chunks. It never changes pause-trigger, user-safety, external truncation or semantic-risk thresholds. The existing text safety controller still sees the generated draft. The full pending waveform remains deferred when no tokens are accepted.

## Verification and results

The eight 40-talk arms from PR #20 were freshly redecoded using the first six Legacy-K8 heads. All seven treated arms enabled empty_wait_turns=2. The old unmodified baseline did not use deferral or retry. A separate NPU XCOMET-XL job scored all 320 translations. See runs/en_zh_wait40_20261228_r1/RESULTS.md and comparison.html.

Across treated arms, the longest sequence without alphanumeric output fell from 6–16 turns to 2. The largest gap from one text emission to the next fell from 10.56–15.79 seconds to 2.88 seconds. This measures output timing, not semantic correctness. On the 16-turn V2/V3 sample the controller prompted recovery at two active-speech points and produced 3 accepted draft prefixes before later waits resumed. It broke the original uninterrupted stall and did not remove repetition. On the full 40-talk set, V1 BLEU and chrF fell relative to its unbounded run. V2 and V3 intervals span zero. The threshold limits the no-word delay, but it is not a user-correctness guarantee.

CPU validation ran 180 tests across Stage 1, coverage, sharding, D_dev review, fixed18, paired safety and proposed modules. Frozen protocols and explicit per-cut quotas default to the old behavior. A frozen protocol rejects positive empty wait limits. The standard non-legacy En→Zh/En→De comparison script sets the limit to two. Legacy comparison mode explicitly disables both deferral and retry.

This run did not train weights, read protected evaluation data or independently verify translation quality by human review. Quality scores are development-set results with paired percentile intervals and no multiple-comparison adjustment.
