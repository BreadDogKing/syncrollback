# Frozen full-arm readback archive and L3 single-step audit

## Scope and reproducibility

On December 18, a single Ascend 910B job captured the frozen complete-arm trajectory for 40 utterances and 325 non-final turns at NPU:CPU:memory 1:20:120. The six prescribed stop-gate prefixes covered 19 turns. Each matched the frozen receipt, with maximum recorded floating-point difference 0 and no mass or MAD gate crossings.

The capture retained 746 real per-head query rows, including 104 empty turns with zero query rows and all six externally truncated drafts with their original query rows. A separate CPU replay reconstructed exact accepted-prefix Units and the frozen coverage state for all 325 turns. Actions and state matched the frozen receipts 325/325.

## Findings

The full head distributions confirmed 65 token-proxy J hits among 173正文 expansion points. Exact Unit replay retained 64 hits and rejected one. No proxy miss became a Unit hit. Of 11 proxy hits previously unverified by the local scan, complete distributions confirmed 10 and rejected one.

The one-step L3_Ch0 split was applicable at 156 of 325 cuts. It reduced the summed candidate R by 1,172 frames without increasing R at any cut. Among 43 protected targets originally covered by R, seven source onsets lost coverage with a combined 58-frame gap. All seven fell within the 23 sensitive a>0, untruncated targets. Eighteen a=0 half-word targets and two truncated targets retained their protection. Nine targets already beyond the original R remained uncovered, and their combined gap increased from 136 to 144 frames.

## Review and execution limits

The offline split is a diagnostic of one-step segmentation on fixed history. The frozen complete-arm trajectory and the following turn state remain unchanged by this analysis. These results support review of the split rule before any implementation decision.

The NPU job performed the 40-talk capture and six-point gates. Exact Unit replay and the L3 comparison ran afterward in a CPU process against the captured matrices, with zero additional model forwards. Thus the post-capture analysis was outside the single scheduler job.

The full-arm 40-talk re-decode, 530-word evaluation, pilot_200, and training remain paused. The confirmation set remains sealed. E0, C2, the 0.35 threshold, truncation protection, model weights, and online code remain frozen.

## Verification

The controlled archive has a SHA256SUMS manifest covering its per-turn JSON and NPZ files and all reviewer deliverables. Workbook row counts, zip integrity, and checksums passed. The controlled command python3 -B verify_outputs.py reports 40 utterances, 325 turns, 746 query rows, 104 empty turns, six truncations, 325 exact replays, and 156 applicable splits.

