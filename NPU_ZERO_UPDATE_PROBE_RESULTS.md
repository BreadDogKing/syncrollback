# R18 paired NPU zero-update probe results

Run date: 2026-12-25 to 2026-12-26. The submitted runtime snapshot was commit `84a53e6129ffefe15d8d6f6d8557bb50126016fd`.

These were two-node communication and failure-propagation probes with eight Ascend 910B3 devices per node. No model weights, training data, forward pass, optimizer, or parameter update was used. Runtime versions were PyTorch `2.6.0+cpu`, `torch_npu 2.6.0`, CANN `8.2.RC1`, and HCCL `8.2.0.0.201`.

| Scenario | Scheduler result | Per-rank receipts | Observation |
|---|---|---:|---|
| `none` | Completed | 16/16 | All ranks completed the 6900-second wait, then passed the collective recovery and completion exchange. Each rank recorded 461 polls and a successful exit. |
| `slow` | Completed | 16/16 | The configured rank delayed for about 45 seconds after the 30-second injection point. Both arms resumed and completed their collective and completion exchange. |
| `rank` | Terminated after injected failure | 16/16 | The configured rank failure produced an abort signal. Ranks in both arms stopped without reporting recovery success. |
| `abort` | Terminated after injected abort | 16/16 | The explicit abort signal stopped both arms. No rank reported recovery success. |
| `hard_exit` | Terminated after hard exit | 9/16 | The configured rank exited directly with code 73. The peer arm stopped and published an abort record. The hard-exit design leaves partial rank receipts, so this scenario has 9 receipts rather than 16. |

The workers reported Ascend 910B3 devices on both nodes. The configured HCCL values were connect timeout 600 seconds, execution timeout 600 seconds, and event timeout 660 seconds. Runtime logs include the HCCL watchdog warning that its 600-second timeout is equal to the HCCL execution timeout. The jobs completed their specified probe paths despite that warning.

These results establish the observed behavior of the five zero-update probe scenarios on this run. They do not establish translation quality, validate Path B model calls, or authorize G2-A training.
