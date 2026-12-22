#!/usr/bin/env bash
# One invocation per node. The two jobs share only the rendezvous directory.
set -euo pipefail
umask 077
mode="${1:?probe or train}"
root="${2:?fresh shared directory}"
arm="${3:?fixed0 or fixed18}"
sha="${4:?launch SHA or unique probe ID}"
[[ "$root" = /* && -d "$root" && "$sha" =~ ^[0-9a-f]{64}$ ]]
if [[ "$arm" == auto ]]; then
    sha256sum --strict --check "$root/submission/inputs.sha256"
    case "${RANK:?two-task scheduler rank required}" in
        0) arm=fixed0 ;;
        1) arm=fixed18 ;;
        *) exit 2 ;;
    esac
    source "$root/submission/env.sh"
    unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
fi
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
    args=(stage01.paired_probe "$root" "$arm" "$sha" --inject "${INJECT:-none}" --seconds "${SECONDS_TO_TEST:-6900}")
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
