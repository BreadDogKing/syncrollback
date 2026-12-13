#!/usr/bin/env bash
set -euo pipefail

run_root="${1:?Supply the versioned run root}"
attempt="${2:?Supply a unique attempt name}"
smoke_gate="${3:?Supply the completed 910B smoke acceptance file}"
node_rank="${RANK:?Missing scheduler node rank}"
test "${WORLD_SIZE:?Missing scheduler node count}" = 3
test "${GPU_PER_TASK:?Missing scheduler NPU count}" = 8
[[ "$node_rank" =~ ^[012]$ ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="$run_root/$attempt"
mkdir -p "$output"
mkdir "$output/node${node_rank}.claimed"
exec > >(tee "$output/node${node_rank}.log") 2>&1
cd "$root"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -r /usr/local/Ascend/nnal/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/set_env.sh
fi
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=600
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/node${node_rank}.python" "$run_root"/wheels/*.whl
export PYTHONPATH="$output/node${node_rank}.python:$root${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"

python3 - "$smoke_gate" <<'PY'
import json
import sys
from pathlib import Path

import torch
import torch_npu
import tbe

gate = json.loads(Path(sys.argv[1]).read_text())
assert gate['accepted'] is True and gate['samples'] == 3
assert torch.npu.is_available() and torch.npu.device_count() == 8
print('NODE_PREFLIGHT_PASS', torch.__version__, torch.npu.device_count())
PY

manifests="$root/assets/mustc_en_zh_20261207_r1"
whisper="$root/../../models/whisper-large-v3"
qwen="$root/../../models/Qwen3-8B"
simulsense="$root/assets/models/SimulSense/translation/en-zh"
torchrun --nproc_per_node=8 --nnodes=3 --node_rank="$node_rank" \
    --master_addr="${MASTER_ADDR:?Missing rendezvous address}" \
    --master_port="${MASTER_PORT:?Missing rendezvous port}" \
    --module stage01.train_probe \
    --manifest-jsonl "$manifests/probe_train.jsonl" --whisper-path "$whisper" \
    --output-ckpt "$output/probe.pt" --distributed-shards "$output/features" \
    --epochs 8 --batch-size 1

if [[ "$node_rank" == 0 ]]; then
    test -s "$output/probe.pt"
    python3 -m stage01.calibrate_heads \
        --manifest-jsonl "$manifests/calib_en_zh.jsonl" --whisper-path "$whisper" \
        --qwen-path "$qwen" --simulsense-dir "$simulsense" --tgt-lang zh \
        --top-k 8 --max-samples 500 --output-json "$output/top8_heads_zh.json" --device npu:0
    test -s "$output/top8_heads_zh.json"
fi
