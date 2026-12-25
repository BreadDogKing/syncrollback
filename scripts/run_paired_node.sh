#!/usr/bin/env bash
# One invocation per node. The two jobs share only the rendezvous directory.
set -euo pipefail
umask 077
mode="${1:?probe or train}"
root="${2:?fresh shared directory}"
arm="${3:?fixed0 or fixed18}"
sha="${4:?launch SHA or unique probe ID}"
[[ "$root" = /* && -d "$root" && "$sha" =~ ^[0-9a-f]{64}$ ]]
sha256sum --strict --check "$root/submission/inputs.sha256"
if [[ "$arm" == auto ]]; then
    task_index="${VC_TASK_INDEX:-${VOLCANO_TASK_INDEX:-${RANK:-}}}"
    if [[ -z "$task_index" ]]; then
        case "${VC_TASK_NAME:-${TASK_NAME:-}}" in
            master|master-*) task_index=0 ;;
            worker|worker-*) task_index=1 ;;
        esac
    fi
    case "${task_index:?Volcano task index/name environment required}" in
        0) arm=fixed0 ;;
        1) arm=fixed18 ;;
        *) exit 2 ;;
    esac
fi
set -a
source "$root/submission/env.sh"
set +a
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT

[[ "$arm" == fixed0 || "$arm" == fixed18 ]]
[[ "$mode" == probe || "$mode" == train ]]
mkdir "$root/$arm.node"
log="$root/$arm.node"
exec > "$log/worker.log" 2>&1
date -u +%FT%TZ
set +u
source "${ASCEND_SETUP:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600 HCCL_EVENT_TIMEOUT=660
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
repo="$(cd "$(dirname "$0")/.." && pwd)"
head_sha=$(git -C "$repo" rev-parse HEAD)
[[ "$head_sha" == "$(cat "$root/submission/HEAD")" ]]
echo "$head_sha" > "$log/git_HEAD"
python3 -B "$repo/scripts/paired_job.py" "$mode" "$root" "$sha" --check-only
python3 -B - "$log/effective.json" <<'PYTHON'
import json,os,re,sys
from pathlib import Path
env = {k:v for k,v in os.environ.items() if k.startswith(("HCCL_","ASCEND_"))
       and not re.search("KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL",k,re.I)}
Path(sys.argv[1]).write_text(json.dumps(env,sort_keys=True))
PYTHON
export PYTHONPATH="$repo:$repo/third_party/OmniSTEval:${PYTHONPATH:-}"
cd "$log"
npu-smi info > devices.txt
cat "${ASCEND_HOME_PATH:?}/hccl/version.info" > hccl.txt
cat "$ASCEND_HOME_PATH/aarch64-linux/ascend_toolkit_install.info" > cann.txt
sha256sum "$ASCEND_HOME_PATH/aarch64-linux/lib64/libhccl.so" > hccl.sha256
python3 -B -c 'import torch, torch_npu
assert torch.npu.device_count()==8
print(torch.__version__,torch_npu.__version__,[torch.npu.get_device_name(i) for i in range(8)])'
if [[ "$mode" == probe ]]; then
    [[ -f "$root/PROBE_ONLY" && ! -e "$root/launch.json" ]]
    [[ "$(cat "$root/PROBE_ONLY")" == "$sha" ]]
    args=(stage01.paired_probe "$root" "$arm" "$sha" --inject "${INJECT:?explicit injection mode}" --seconds "${SECONDS_TO_TEST:?explicit seconds}")
else
    [[ ! -e "$root/PROBE_ONLY" ]]
    [[ "$(sha256sum "$root/launch.json" | cut -d' ' -f1)" == "$sha" ]]
    args=(stage01.train_sft_v2 train --paired-dir "$root" --launch-sha "$sha"
          --manifest "${CONTROL:?}" --retain-plan "${PLAN_DIR:?}/$arm.jsonl" --retain-plan-mode "$arm"
          --step0 "${STEP_ZERO:?}" --whisper-path "${WHISPER:?}" --qwen-path "${QWEN:?}"
          --simulsense-dir "${SIMULSENSE:?}" --output-dir "$root/$arm")
fi
exec timeout --kill-after=90s "${JOB_WALL_SECONDS:?approved total wall time required}" \
    torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 --module "${args[@]}"
