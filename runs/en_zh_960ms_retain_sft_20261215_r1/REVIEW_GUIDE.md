# Retain-aware SFT results

Read the [development results](RESULTS.md) and [paired tables](RESULT_TABLES.md) first. The previous checkpoint admission report covers implementation tests. Results use 900 free decodes. Word judgments await independent review.

## Reading order

1. runs/en_zh_960ms_retain_sft_20261215_r1/REPORT.md covers gates, device evidence, and open work.
2. stage01/retain_sft.py handles per-turn audio, fork masks, and the differentiable reference path.
3. stage01/retain_schedule.py accounts for source sample intervals and committed audio.
4. stage01/run_stage1_streaming.py and stage01/c2_translation.py implement repeated C2 input, the 0.99 threshold, and receipt audits.
5. tests/test_retain_sft.py contains synthetic regression checks.

## Questions

- Do branch visibility, RoPE positions, shared audio gradients, and duplicate supervision match delayed commit behavior?
- Are 4D boolean mask semantics stable on this Transformers and Qwen3 path?
- Do the paired results justify a larger trial given single-sentence sensitivity and the missing independent review?

## Validation

Run `python3 -m pytest tests/test_retain_sft.py -q` with the repository dependencies for the synthetic checks. For the controlled evaluation, set PYTHONPATH to the repository root and run `python3 verify_results.py`, `python3 verify_quality.py` and `python3 coverage_pairs.py` from this run directory with the private inputs. The quality check also requires the previous evaluation environment and the three-track timing module. The checks covered 900 receipts, 30 aggregate rows and 114 newly covered strict targets. No source audio, blind forms, rating keys, raw model outputs or weights are distributed.

This snapshot reports no demonstrated translation improvement. The prior one-shot acoustic failure remains in force. pilot_200 is paused and confirm50 remains sealed.
