# Empty-turn audio carry

New streaming runs prepend the full uncommitted waveform to the next chunk whenever the accepted token list is empty. This includes immediate EOS and a fully rejected draft. The temporary forward pass leaves persistent audio, text and dialogue markers untouched. The source turn index advances. Subsequent empty turns accumulate the pending interval in source order. The final turn receives all pending audio and drains it even if the translation is empty.

Ordinary retention remains capped at 35 frames. The policy proposal stays in policy_retain_frames and the selection diagnostics. R_frames records the effective carry. An empty turn with 29 incoming frames and 48 new frames carries 77 frames once. The next input has 125 frames if another 48 arrive. The deferred_empty_frames count is included in the total cost via next-turn receipts.

For long pending intervals, Whisper can encode successive 15-second slices with left context and concatenate their outputs before drafting. The C2 probe sees the full slice. The balanced detector uses the last 40 valid probability frames. Very long empty runs increase compute and may exceed the LLM context or memory. This change does not impose a timeout or force text.

## Compatibility

- New runs default to deferral. Use --no-defer-empty for historical behavior. The semantic CLI defaults to the first six Legacy-K8 heads when deferral is active.
- Frozen runs and callers passing predetermined per-turn quotas retain their old default, including R18 monitoring. A separate single-utterance experiment can opt in with defer_empty=True. Its receipts may exceed those quotas and cannot be claimed as matched.
- The branch also synchronizes the existing controlled Ch1 suffix diagnostic with the probe, legacy replay and boundary helper. Balanced requests still use the frozen detector.

## Checks

The V2 device check used three previously observed En→Zh D_dev examples selected for empty turns, the first six Legacy-K8 heads and balanced acoustics. One Ascend 910B4-1 ran 33 turns including three final turns. Seven immediate EOS and two fully truncated drafts were deferred. All nine had unchanged KV length, committed audio count and span count before the next draft. The longest carry was 173 frames. All three utterances had nonempty final translations. The aggregate receipt SHA-256 is 5c827c883adfecea660f2c848166353a74f47e335727ade878d2504fce4290b5.

The device check preceded the final default and quota compatibility changes. The tested V2 path had deferral enabled. A synthetic CPU test covered 32 consecutive empty 960 ms chunks and 1,536 pending frames. Run these seven CPU suites in the prepared environment.

    python3 -m pytest -q tests/test_stage01_pipeline_e2e.py tests/test_semantic_coverage_sync.py tests/test_stage1_sharding.py tests/test_ddev_review.py tests/test_proposed_modules.py tests/test_fixed18.py tests/test_paired_safety.py

The review snapshot passed all 172 tests in these suites. The previous 40-talk scores predate deferral. Translation quality and latency under the changed policy remain unmeasured.
