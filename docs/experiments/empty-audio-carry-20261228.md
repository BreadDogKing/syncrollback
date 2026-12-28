# Empty-turn audio carry

New streaming runs now retain the complete uncommitted audio when a turn commits zero target tokens. The next turn receives that pending audio before its new chunk. The empty turn writes no audio KV and no dialogue markers. Consecutive empty turns keep accumulating pending audio in order. The end-of-stream turn receives and encodes the pending prefix, then drains it without carrying further.

The decision uses committed token IDs, so both an immediate EOS and a nonempty draft whose entire suffix is rejected take the same path. When a later turn commits text, it commits audio up to the existing acoustic and semantic retention boundary. The 35-frame acoustic/semantic limit remains unchanged for those nonempty turns.

For long pending prefixes, Whisper's encoder operates on contiguous 15-second windows. Each window retains the preceding 15 seconds as Whisper context, and its output slices are concatenated in source-time order. C2 and the balanced detector see the same full pending prefix. The detector only uses the valid final 40 probability frames. This avoids dropping audio at Whisper's 30-second input limit. The current implementation does not cap repeated empty-turn accumulation, so very long runs of empty output can eventually exceed the Qwen context capacity and fail visibly. No audio is silently discarded.

Compatibility and controls:
- Existing frozen protocol runs keep their recorded behavior.
- Unfrozen streaming runs defer empty audio by default.
- --no-defer-empty restores the prior behavior for an unfrozen diagnostic.
- Deferred runs cannot claim a frozen-protocol or measured Fixed-schedule comparison because empty turns can change the actual frame budget.
- Deferred semantic runs use the first six LEGACY_K8 heads. This is the same six-head prefix used in the balanced rerun.

## Verification

A 1-NPU Ascend910B4 smoke replayed three D_dev rows that had empty turns in the prior V2 run. It used the six heads above and balanced acoustics. Nine nonfinal empty turns occurred across 33 cuts. Each empty turn left committed audio KV unchanged, later turns received the exact pending prefix before the new audio, and all resulting hypotheses completed. The longest tested carry was 173 frames.

A separate CPU synthetic test held 32 consecutive empty 960 ms chunks before the final turn. The next encoder pass received all 1,536 pending frames plus the final chunk. No prior empty chunk entered persistent audio KV. Six focused carry tests passed, including immediate empty turns, repeated empty turns, full draft truncation, explicit legacy behavior, final drain, and the >30-second pending prefix case. The relevant streaming, coverage, D_dev review, and shard-summary suite passed 82 tests.

This verifies buffering and frame accounting. The prior 40-talk translation and quality results do not measure the new policy. A new full quality run is required before making quality claims.
