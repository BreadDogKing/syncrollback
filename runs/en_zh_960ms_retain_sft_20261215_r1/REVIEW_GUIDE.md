# Retain-aware SFT review

This selective snapshot follows base 729aa080 from review/en-zh-c2-translation-20261215. It includes the acoustic plan, tree-view training path, paired diagnostic entry points, and synthetic regression tests. It excludes training data, per-utterance ledgers, blind keys, probe/model weights, checkpoints, and full logs.

## Reading order

1. runs/en_zh_960ms_retain_sft_20261215_r1/REPORT.md covers gates, device evidence, and open work.
2. stage01/retain_sft.py handles per-turn audio, fork masks, and the differentiable reference path.
3. stage01/retain_schedule.py accounts for source sample intervals and committed audio.
4. stage01/run_stage1_streaming.py and stage01/c2_translation.py implement repeated C2 input, the 0.99 threshold, and receipt audits.
5. tests/test_retain_sft.py contains synthetic regression checks.

## Questions

- Do branch visibility, RoPE positions, shared audio gradients, and duplicate supervision match delayed commit behavior?
- Are 4D boolean mask semantics stable on this Transformers and Qwen3 path?
- Do the short control and resource stress test support a formal training run?

## Validation

Run python3 -m pytest tests/test_retain_sft.py -q in an environment with the repository test dependencies.

This snapshot reports no demonstrated translation improvement. The prior one-shot acoustic failure remains in force. pilot_200 is paused and confirm50 remains sealed.
