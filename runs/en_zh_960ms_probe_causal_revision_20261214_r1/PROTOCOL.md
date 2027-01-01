# Causal Probe revision protocol

2026-12-14 · Frozen design only. No training or evaluation job has been submitted from this directory.

## Objective and boundary

Test whether training the existing lightweight acoustic Probe on deployment-causal Whisper states improves strict unfinished-word detection and complete old-waveform coverage. This is a diagnostic revision only: it does not reopen `pilot_200`, `confirm50`, the Stage A decision, or any paused model training.

## Frozen inputs and isolation

- Keep the step500 joint checkpoint and deployment inference entry point. Freeze 16 kHz mono input, 960 ms / 48-frame chunks, a 15 s Whisper left context, normalization enabled, padding mask disabled, standard greedy decoding, and the existing Probe thresholds/fallback. Explicitly set and audit a 35-frame maximum; the historical Probe implementation default of 24 frames is not an acceptable implicit setting for this protocol.
- The training source is the frozen 4,096-row MuST-C En→Zh Probe-training set (2,239 talks) in the controlled workspace. Do not copy its manifest or talk IDs into this review snapshot, and do not add rows from the prefix or pilot sets.
- Preserve the existing 128-talk prefix set for one paired revalidation, not training or threshold selection. Probe training and prefix replay use disjoint talks from MuST-C train. The 200-row pilot uses 10 separate MuST-C dev talks. Neither pilot inference nor `confirm50` is authorized.
- Before feature extraction, deterministically split training talk IDs into train/dev groups using seed `20261214`; no talk may cross groups. Record both ID lists and SHA-256 hashes in a new run manifest. Train from a fresh initialization; the historical Probe used a different split and is not a safe warm start.

## Causal feature construction

1. Replay each training utterance in 960 ms turns. At each non-final cut, expose only waveform samples received by that cut and the previous turn's actual planned retained tail. Use the same Whisper wrapper and settings as deployment.
2. Encode each visible waveform prefix independently through the deployment encoder. Never encode the completed utterance and slice its hidden states; no future waveform or future-derived encoder state may enter a training example.
3. Apply word labels in the current encoded window's sample coordinates. Preserve the current probe's three output channels and architecture. Disable random right-truncation augmentation on already causal-prefix examples, since it would create sub-prefix crops from states that have seen later frames within the current prefix.
4. Store exact source offsets, visible cut, received-start offset, retained-frame count, talk ID, and feature/label hashes in controlled run artifacts. Fail closed on PCM, frame-count, nonfinite-value, or manifest drift; do not publish private manifests, talk IDs, or their hashes.

## Training and checkpoint selection

- Keep the original lightweight Probe optimizer and epoch budget unless a code-level incompatibility is found; document any required deviation before submission.
- Use only the talk-grouped training split for gradients and the grouped dev split for checkpoint selection. Keep detector threshold `0.5`, peak threshold `0.35`, one-frame onset margin, fallback `17`, and cap `35` fixed; do not scan thresholds on either prefix or pilot.
- Predeclare checkpoint selection on dev as the highest complete-onset-to-cut coverage among checkpoints satisfying precision at least `0.95`, silence false-retain at most `0.05`, and no cap violations. If no checkpoint satisfies all constraints, stop without prefix replay.
- Save the fresh checkpoint, optimizer/training provenance if supported, train/dev talk lists, complete step/loss log, and SHA-256s. A smoke run only validates the interface and cannot be reported as a trained Probe result.

## One-shot revalidation and gate

- Run the new checkpoint once on the unchanged 128-talk causal-prefix manifest and exact old-waveform receive accounting. Report both the strict main and word-interior sensitivity frames: confusion counts, precision/recall/F1, onset MAE among correctly detected cuts only, complete/partial/no old-waveform coverage, silence and boundary false-retain, 35-frame-cap rate, and per-talk distributions.
- Compare paired against the frozen old checkpoint on the same cuts. Do not change weights, thresholds, fallback, frame cap, or acceptance rules after seeing this replay.
- A revision is eligible for a later protocol review only if strict recall and complete old-waveform coverage both improve, precision remains at least `0.95`, silence false-retain remains at most `0.05`, and the cap is never exceeded. Report paired talk-cluster uncertainty; a point-estimate pass alone is not confirmation.
- If the one-shot gate fails, stop and document the failure. Do not iterate on these 128 talks; obtain and freeze a new authorized independent talk set before another candidate.
- Even if it passes, a separate review must authorize the matched-budget policy pilot. No automatic continuation to `pilot_200`.

## Submission gate

Before any NPU submission, implement and test the causal-prefix feature path and talk-grouped split; resolve the two targeted label-window test failures and the coordinate contract; verify the frozen checkpoint and input hashes in the controlled workspace; inspect the final command, output root, device request, and no-overwrite behavior. Preserve all prior logs, jobs, checkpoints, manifests, reports, and failed artifacts. No deletion or cleanup operation is permitted.
