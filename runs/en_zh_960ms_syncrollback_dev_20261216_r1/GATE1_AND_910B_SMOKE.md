# Gate 1 and 910B smoke receipts

2026-12-16 · En to Zh · reviewable development evidence only

## Corrected offline replay

The withdrawn L1 result in the original archive_summary_r2.json had a global-coordinate double offset and dropped earlier word spans. The replacement archive_summary_r4.json is independently reproducible from the local archive. The sanitized file contains no recording key, per-utterance trace, waveform, alignment, attention matrix, or model output.

- With the same r2 long-span right-half evidence rule, correcting only the frame coordinates and retaining every prior span yields 2,415 planned frames, full coverage for 49/50 half-word cuts, 17/17 reachable mixed cuts, 3/3 reachable complete-word cuts, and 7/13 covered-negative triggers.
- Restoring the registered Readback peak and long-segment midpoint rule yields 2,524 planned frames, 49/50, 17/17, 3/3, and 7/13 respectively.
- The coordinate-only rule variant is a separate diagnostic. It does not replace the registered midpoint rule.
- Requiring an actual Ch0 local maximum to split the final continuous voiced span changes 69/120 cuts. Across all cuts L3 falls from 2,594 to 2,061 planned frames. On the half-word subset the L3 split diagnostic uses 916 frames and covers 44/50 half-word and 14/17 mixed cuts. The main no-extra-split L3 uses 1,351 half-word frames and covers 45/50 and 16/17. These are offline plans, not translation outcomes. The extra-split result remains a comparison because it loses reachable coverage.
- The prior replay contains out-of-range MFA spans in 81/120 cuts. The corrected replay asserts every visible interval lies within its source prefix.

Reproduce inside the controlled archive workspace with coverage_replay.py --coordinate-only, then coverage_replay.py, verify_state_parity.py, and verify_archive_summary.py. The parity check compares 120 archived turns and 13,248 visible prefix-frame positions. Accepted prefixes, budgets, interval states, confidence, and interior gaps match exactly. The archive uses existing model commits and Readback rows. Reference labels only score the plans. The five-turn fixture is synthetic.

## Online/offline implementation and tests

The offline archive helpers now import the shared CoverageState math for word units, reliability, confidence, suffix barriers, and budget composition. Live and archived trajectories use source-global acoustic spans, preserving earlier segment history across chunk seams. Readback updates every matching visible segment, including old segments still in Raw-KV. Re-encoded overlaps decay once, long-word midpoint evidence persists across empty turns, and short trailing silence remains inside the continuous suffix. Legacy-K8 and E0 are explicit defaults. E1 and E2 are available separately, with E2 requiring a supplied calibrated hesitation threshold.

The complete rollback arm checks a temporary draft suffix using selected Readback heads, audio reliability, segment share, and generation probability. It handles open half-word tails and closed near-boundary uncertain words. Accepted tokens alone update persistent association. Readback-head attention is calculated in FP32 inside decoder autocast.

A five-turn deterministic fixture runs through both the live runner and saved-input replay. It covers open-tail truncation, closed-word uncertainty, full-draft truncation, immediate first-step EOS, and a final zero-retain turn. It compares accepted prefix, all three counters, budgets, risks, and state snapshots on each turn. The live runner is also checked for JSON-serializable audit output.

The CPU suite passed 275 tests with one existing torchvision extension warning. The environment was isolated to Transformers 4.57.6 with NPU autoload disabled.

## Ascend 910B smoke

A one-device technical smoke on Ascend 910B3 completed 3 disjoint development utterances and 19 turns, using 1 NPU, 20 CPU cores, and 120 GB memory. It did not score translation quality or calibrate thresholds.

- For the first turn of each utterance the eight heads produced 88 checked query rows including prefill. Maximum absolute difference against a CPU FP64 reference was 1.05e-6. No observer abstentions or greedy-token changes occurred.
- Draft and observer-enabled draft had identical token IDs, stop reason, and first-step stop probability. Observation preserved the KV sequence length and the byte digest of the input embeddings.
- Source-column mapping, committed audio spans, old-frame accounting, and final-turn clearing passed all assertions. The receipt records 289 old frames and zero mapping errors.
- Three first-step EOS and three empty committed turns were recorded independently. No draft was fully truncated in this small sample.
- Coverage-state update median was 4.92 ms per turn. The paired observer path added a median 7.81 ms. Median decision plus observer time was 15.05 ms. Peak allocated memory was 18.81 GiB.
- The first attempt failed the 1e-4 attention tolerance at 1.21439e-4. We disabled autocast for the observer score and softmax. The second failed to serialize a NumPy boolean in the audit. Native boolean conversion fixed this. The third passed the same checks on the same inputs. The observer timing uses a fixed order, plain draft first. These small-sample timings include warm-up effects.
- The result verifies this 910B path on three examples. It does not verify quality, risk thresholds, real-case truncation rates, or six-arm development outcomes.

## Human and six-arm admission

Both original source-side forms were returned. Audio audit isolated two mismatched windows. The remaining 38 cases are pending adjudication, and each reviewer has two replacement cases pending. The separate PR5 798-item forms remain unreturned at 0/798 each. The source set is not yet complete because each reviewer still needs to return two replacement cases. Source review does not assess policy outcomes. Actual missed-translation or truncation review requires a second post-decode blinded packet with only the audio visible at that cut and the actual committed Chinese history.

Do not generate frozen_protocol.json from the engineering threshold used in these synthetic cases. First lock the source labels and resolve disagreements. Then use talk-held-out calibration or a separately locked calibration subset, record all inputs and parameter hashes, and verify the protocol SHA before any six-arm decode. Keep pilot_200 paused and confirm50 sealed.
