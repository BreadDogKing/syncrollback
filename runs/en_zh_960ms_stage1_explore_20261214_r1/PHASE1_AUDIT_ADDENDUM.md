# Phase 1 audit addendum

2026-12-14 · Read-only audit of `PHASE1_REPORT.md` and its source summaries. The original report and run outputs are preserved.

## Reconciled probe result

- Of 722 candidate cuts, 634 enter the main analysis (522 unfinished-word positives and 112 boundary/silence negatives). The remaining 88 word-interior cases enter only the sensitivity analysis.
- At the frozen threshold, the probe detects 184/522 positives and 3/112 negatives: recall 35.2%, precision 98.4%, F1 51.9%. The 2/89 silence false-retains are 2.2%.
- The original report's column `Full-word history received` is ambiguous. The `full` field means the *next-turn encoder input contains the old waveform interval from the unfinished word's onset through the current cut*; it does not mean the whole word was available. This is 167/522 positives (32.0%); 17 are partial and 338 receive none. This interpretation follows the receive-start and coverage accounting. The prefix replay did not run LLM decoding, so these counts do not establish that the LLM received those frames or that a translation was recovered.
- The 29.3 ms word-onset peak MAE is conditional on 183 detected positives with a peak; it is not an all-positive localization score. The fixed 35-frame cap was not exceeded.
- Independently of detector behavior, 7/522 strict positive cuts require more than the 35-frame cap to cover the full onset-to-cut interval. Report coverage against this physical limit separately from detector misses.
- Sensitivity over all 610 word-interior cuts yields recall 32.5%, precision 98.5%, F1 48.8%, and onset-to-cut complete old-waveform coverage 178/610 (29.2%).

## Reconciled implementation diagnostic

- All four configurations cover the same 15+20 historical regression IDs and 140/140 XCOMET scores. They are repeated regression diagnostics, not fresh confirmation data.
- Exact final text matches to unmerged native are 30/35 for unmerged batch, 22/35 for merged native, and 20/35 for merged+batch. The one-pass ordered timing is descriptive; no semantic adjudication supports promoting an accelerated path.
- Therefore unmerged native remains the common implementation candidate. `pilot_200` remains closed, `confirm50` remains sealed, and the Stage A latency rejection is unchanged.

## Provenance and status

- Both source runs were reported completed; this read-only audit did not resubmit work or schedule hardware. Job identifiers and exact manifest hashes are omitted from this reviewer snapshot; controlled-workspace records retain them for authorized audit.
- The 4,096-row Probe pool (2,239 talks) and 128 prefix examples (one per talk) come from MuST-C train. The 200 pilot rows come from 10 MuST-C dev talks. Talk-ID intersections are empty, but prefix replay is not an independent corpus partition.
- The earlier same-image CPU suite recorded 34 passed and one torchvision environment warning; that result does not cover the later causal-revision draft. Its targeted tests record 2 passed and 2 failed: the crossing-word case clips the true word end at the visible cut and can label the last visible frame as complete; the other failure expects a negative local onset although the protocol specifies current-window coordinates, so the test expectation and coordinate contract need reconciliation. Neither failure should be silently waived. A default pytest run also encounters an installed `flake8` plugin / pytest hook API incompatibility. This audit did not rerun tests.

## Decision

The online probe gate fails on recall and complete old-waveform coverage, despite high precision. Do not run the five-policy comparison or `pilot_200`. The proposed causal-probe revision keeps thresholds fixed, excludes prefix/pilot talks from training, and requires a one-shot paired prefix replay before any pilot decision. The revision implementation remains unaccepted until the label-coordinate contract and targeted test failures are resolved.
