# R18 paired NPU zero-update probes

The [five selected runs](NPU_ZERO_UPDATE_PROBE_SUMMARY.json) on 2026-12-25–26 used `84a53e6129ffefe15d8d6f6d8557bb50126016fd`. Each node ran its own 8-rank HCCL group on Ascend 910B3. The two arms coordinated through shared files. No model, training data, forward pass or optimizer was used. Coverage excludes a 16-rank cross-node collective, DDP gradient synchronization, model memory pressure and checkpoint I/O.

| Scenario | VC terminal state | Wall seconds | `*.probe` / 16 | `*.exit` / 16 | Polls per observed rank (fixed0 / fixed18) |
|---|---|---:|---:|---:|---|
| none | Completed | 7,017 | 16/16 | 16/16 | 461 / 461 |
| slow | Completed | 140 | 16/16 | 16/16 | 3 / 3 |
| rank | Terminated | 91 | 16/16 | 8/16 | 3 / 3 |
| abort | Terminated | 93 | 16/16 | 8/16 | 3 / 3 |
| hard_exit | Terminated | 115 | 9/16 | 0/16 | 3 / 5 |

VC wall time excludes queueing. The five selected jobs total 7,456 seconds (33.14 nominal NPU-hours at 16 devices). The same snapshot also has two earlier rank/abort jobs of 92 and 91 seconds. Ten earlier startup attempts total 49 seconds. These 17 records cover five scenarios. The JSON links each selected run to its authorized PROBE_ID and a digest of the controlled receipt inventory. IDs alone do not distinguish retries.

For none and slow, all 16 ranks passed the local sum and cross-arm completion exchange and recorded exit 0. The long wait used repeated short polls for a 6,900 s target. For slow, the single 45 s sleep took 45.068 s including marker overhead. Injection to the last resumed probe was 46.114 s, or 1.046 s after the delay ended, including the exchange. The code did not timestamp the collective separately. For rank and abort only fixed0 wrote eight exit records, all code 1. Neither arm reported resumption. The fixed18 launchers received SIGTERM. VC exposes terminal states, with no separate numeric job exit in these records. Retained master pod statuses show exit 1 for all three fault jobs. Missing numbers are null in the JSON.

## Hard exit timeline

- At injection, fixed0.3 wrote its probe before `os._exit(73)`. The fixed0 worker log at lines 230 and 256 reports `failed (exitcode: 73) local_rank: 3 (pid: 45)` and the matching root failure.
- This run interrupted the seven other fixed0 workers (0, 1, 2, 4, 5, 6, 7) before they could finish the finally path. None left a probe or exit. Nine is the observed probe count for this run only. Torch elastic logged SIGTERM to PIDs 42–44 and 46–49, then SIGKILL escalation for all seven at +30.33 to +32.39 s (lines 94–100 and 223–229). VC recorded the enclosing pod Failed, container exit 1, zero restarts, and the job Terminated. The allocation ended. No individual scheduler exit codes exist for those child processes.
- The VC EndTime field gives approximately +35 s at whole-second resolution. At +35.564 s the fixed18 launcher logged receipt of SIGTERM (line 94). At +36.012 s fixed18.0 published ABORT with SystemExit. All eight fixed18 ranks wrote probes through +36.376 s. Together with fixed0.3 this yielded nine probes on this run. The trigger was external SIGTERM, well before both the 600 s stale threshold and the 1,800 s wall limit. The VC evidence does not identify the controller action by name or timestamp the last process death. EndTime is not a precise all-process cleanup clock. Cross-node intervals assume aligned clocks.

Runtime versions were PyTorch `2.6.0+cpu`, `torch_npu 2.6.0`, CANN `8.2.RC1` and HCCL `8.2.0.0.201`. HCCL connect, execution and event timeouts were 600, 600 and 660 s. The logs warn that the 600 s watchdog equals HCCL_EXEC_TIMEOUT. No single injected collective stall approached 600 s. The long-block race remains untested.

These results summarize the five observed zero-update scenarios. They provide no translation scores, ACP validation or training authorization.

## Evidence and verification

The [per-file SHA-256 index](PROBE_EVIDENCE_INDEX.json) covers the five selected runs only. It reproduces each receipt manifest digest in the [run summary](NPU_ZERO_UPDATE_PROBE_SUMMARY.json). The original, access-controlled archive is at `runs/en_zh_r18_probe_evidence_20261227_r1/paired_probe_evidence_v1.zip` relative to the controlled project root. SHA-256 is `0d63aacd6d198ea57d4e2c93ed9d6920a509260d0c4f8ed5a4dc0a052baff990`. Raw files contain internal identifiers and remain off GitHub.

Each scenario directory contains all surviving `*.probe`, `*.exit`, `*.probe_done`, injection and ABORT records, both node logs, submission and environment evidence, the VC list row and VC info. The three failed master containers also have retained status fields. None and slow have 16 completion records each. The three fault runs have none. The archive contains 278 files plus the inventory. An authorized holder can verify the bytes in a fresh directory with the commands below. Hashes identify the preserved bytes. They cannot recover missing exit records or independently attest scheduler actions.

```bash
sha256sum -c archive.sha256
unzip -q paired_probe_evidence_v1.zip -d evidence
(cd evidence && sha256sum --quiet -c SHA256SUMS)
for s in none slow rank abort hard_exit; do
    (cd "evidence/$s" && sha256sum --quiet -c receipts.sha256)
done
```
