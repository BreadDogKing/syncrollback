#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${OPEN_RUN:-$(dirname "$0")}"
root="$PWD"
arm="$1"
[[ "$arm" =~ ^A(18|0)_(closed|open)$ ]]
q="${BASH_REMATCH[1]}"
out="$root/train/$arm"
mkdir "$out"
exec > "$out/train.log" 2>&1
date -Is
[[ "$(sha256sum train.sha256 |cut -d' ' -f1)" == "$2" ]]
sha256sum --check --quiet --strict train.sha256
[[ "$(git -C code rev-parse HEAD)" == "$(cat commit)" ]]
set -a
source config.env
set +a
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -r /usr/local/Ascend/nnal/set_env.sh ]]; then source /usr/local/Ascend/nnal/set_env.sh; fi
set -u
export PYTHONPATH="$root/code:$root/code/third_party/OmniSTEval:$PYTHONPATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=600 HCCL_EVENT_TIMEOUT=660
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=(open500 --manifest "$CONTROL" --retain-plan "$PLAN_DIR/fixed$q.jsonl" --retain-plan-mode "fixed$q"
      --order "$root/order.jsonl" --step0 "$STEP_ZERO" --output-dir "$out"
      --whisper-path "$WHISPER" --qwen-path "$QWEN" --simulsense-dir "$SIMULSENSE" --max-open-empty-turns 8)
if [[ "$arm" == *_open ]]; then args+=(--open-empty); else args+=(--closed-reference "$OLD/fixed$q/step_64"); fi
cd "$out"
python3 -B -c 'import torch,torch_npu; assert torch.npu.device_count()==8; print(torch.__version__,torch_npu.__version__,torch.npu.get_device_name(0))'
printf '%q ' "${args[@]}" >args
python3 -Bu -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 -m stage01.train_sft_v2 "${args[@]}"
test -s training_summary.json
test -s step_500.ready
date -Is
