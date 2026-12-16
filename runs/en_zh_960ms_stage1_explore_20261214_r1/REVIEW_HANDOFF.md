# Stage 1 Phase 1 Reviewer Handoff

Date: 2026-12-14

## Review request

Review the Phase 1 exploratory result and the proposed next-step protocol. This is a negative-gate review, not a request to approve training, `pilot_200`, or `confirm50`.

Please assess:

1. Whether the causal-prefix evaluation and its denominators support the reported online Probe conclusion.
2. Whether complete, partial, and absent waveform-coverage labels match the next-turn **encoder input** ledger. The prefix replay did not run LLM decoding, so these figures do not establish audio actually re-submitted to the LLM or translation recovery.
3. How the 35-frame cap affects interpretation: 7/522 strict positive cuts require more than 35 frames to cover onset-to-cut, independent of detector behavior.
4. Whether the historical full-utterance feature extraction and validation procedure create a material train/evaluation mismatch for online use, and which parts are demonstrated versus still hypotheses.
5. Whether the causal revision protocol sufficiently prevents future-context leakage, talk leakage, threshold tuning on the prefix set, and post-hoc iteration on the one-shot replay. The 128 prefix talks are talk-disjoint from the listed sets but come from MuST-C train, not a separate corpus partition.
6. Whether the stated gates are adequate before any new training submission or matched-budget policy pilot.

## Result under review

Of 722 cuts, the main analysis includes 634 (522 unfinished-word positives and 112 negatives); 88 enter sensitivity analysis only. The frozen Probe detected 184 positives and falsely retained on 3 negatives: recall 35.2%, precision 98.4%, F1 51.9%. The *next-turn encoder input* covered the entire onset-to-cut interval in 167/522 positives (32.0%); 17 were partial and 338 received none. Only 7/522 required more than 35 frames. This replay ran no LLM decoding and does not demonstrate LLM receipt or translation recovery. The online Probe gate fails despite high precision.

The 128 prefix examples were selected from MuST-C train after excluding talks present in the frozen Probe-training, short-window-training, and pilot sets. The talk groups are disjoint, but this is not a separate corpus partition; review generalization claims with that scope in mind.

The four inference configurations were diagnostic replays on the same historical 15+20 rows, not independent confirmation. Merge and batched paths changed greedy outputs; no semantic adjudication established a safe accelerated common path. The unmerged native path remains the candidate for a future common comparison. Stage A's latency rejection remains unchanged.

## Decision boundary

- Keep `pilot_200` closed and `confirm50` sealed.
- Do not treat the local causal-revision implementation draft as a usable training path. Its targeted test record has two failures in the word-span window-label cases; no training job has been submitted.
- Review the result and protocol first. Any implementation acceptance, training submission, one-shot prefix replay, or later pilot requires its own explicit gate and evidence.
- The 35-row replay and the 128-talk prefix set are not fresh confirmation sets; the prefix set must not be used for threshold tuning or repeated model iteration.

## Review materials

- [Phase 1 report](PHASE1_REPORT.md): exploratory results and decision.
- [Audit addendum](PHASE1_AUDIT_ADDENDUM.md): denominators, coverage semantics and provenance.
- [Proposed causal revision](../en_zh_960ms_probe_causal_revision_20261214_r1/PROTOCOL.md): design and one-shot paired gate.

Detailed prediction JSONL, per-turn ledgers, manifests, job logs, checkpoints, model assets, and local test logs are intentionally not part of the reviewer snapshot. They remain in the controlled experiment workspace and can be inspected through an authorized channel if a reviewer needs a specific audit trail.

## Validation and limitations

- En→Zh only, Ascend 910B. This four-document change does not include the local experimental code. Check the review diff with `git diff --check ea708db HEAD`. The following targeted test applies to the controlled workspace only: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_causal_probe_revision.py -q`.
- The historical 40 ms positive-case score is not an online recall baseline. Whole-utterance encoding and running the Probe before cropping can expose future context. The cut population also changed; this replay does not isolate the causal contribution of either change.
- The causal revision has not been trained or evaluated. Its causal feature and target-label implementation is not accepted by this handoff.
- The retained targeted-test log and a fresh rerun with third-party pytest auto-loading disabled both record `2 passed, 2 failed`. The crossing-word case clips the true word end at the visible cut, making the last visible frame appear complete; this is a substantive label-path issue. The other failure expects a negative local onset while the protocol specifies current-window coordinates, so reconcile the test expectation and coordinate contract before classifying it as a code defect. The default pytest startup also exposes an installed `flake8` plugin incompatibility with the installed pytest hook API. Neither run is a passing implementation result.
- The proposed revision protocol still requires code-level validation, frozen input/hash checks, and a separately authorized device submission before any training result can be claimed.
