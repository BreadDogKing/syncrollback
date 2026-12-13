#!/usr/bin/env bash
set -euo pipefail

output="${1:?Supply a new absolute output directory}"
submission="${2:?Supply the frozen absolute submission directory}"
[[ "$output" == /* && "$submission" == /* ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
home_root="$(cd ../.. && pwd)"
wheels="$root/runs/en_zh_910b_20261208_r1"
train="$submission/train.jsonl"
smoke="$submission/smoke.jsonl"
mkdir "$output"
exec > >(tee "$output/run.log") 2>&1

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ -r /usr/local/Ascend/nnal/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/set_env.sh
fi
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=600
(cd "$wheels" && sha256sum --strict --check wheels.SHA256SUMS)
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/python" "$wheels"/wheels/*.whl
export PYTHONPATH="$output/python:$root${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"

python3 - <<'PY'
import tbe
import torch
import torch_npu
import transformers

assert torch.npu.is_available() and torch.npu.device_count() == 8
assert transformers.__version__ == '4.57.6'
print('PILOT_960MS_RUNTIME_PASS', torch.__version__, torch.npu.get_device_name(0))
PY

flags=(--whisper-path "$home_root/models/whisper-large-v3" --qwen-path "$home_root/models/Qwen3-8B"
    --simulsense-dir "$root/assets/models/SimulSense/translation/en-zh"
    --streaming-prompt-mode standard --whisper-left-context-ms 0 --whisper-do-normalize --max-new-tokens 48)
python3 -m stage01.train_multiturn_sft "${flags[@]}" --validate-only --chunk-samples 15360 \
    --manifest "$train" --expected-rows 4096 --output-dir "$output/train_preflight"
torchrun --standalone --nproc-per-node=8 --module stage01.train_multiturn_sft \
    "${flags[@]}" --chunk-samples 15360 --manifest "$smoke" --expected-rows 8 \
    --accumulation-steps 1 --output-dir "$output/smoke"
python3 -m stage01.verify_multiturn_sft training --root "$output/smoke" --manifest "$smoke" --steps 1
torchrun --standalone --nproc-per-node=8 --module stage01.train_multiturn_sft \
    "${flags[@]}" --chunk-samples 15360 --manifest "$train" --expected-rows 4096 \
    --accumulation-steps 8 --output-dir "$output/epoch1"
python3 -m stage01.verify_multiturn_sft training --root "$output/epoch1" --manifest "$train" --steps 64

adapter="$output/epoch1/adapter"
infer=("${flags[@]}" --device npu:0 --tgt-lang zh --policy no_retain --chunk-ms 960 --disable-external-truncation)
quality_status=0
for split in sanity15 holdout20; do
    base="$output/${split}_base"
    candidate="$output/${split}_candidate"
    python3 -m stage01.run_stage1_streaming "${infer[@]}" \
        --manifest-jsonl "$submission/$split.jsonl" --output-dir "$base"
    python3 -m stage01.run_stage1_streaming "${infer[@]}" \
        --manifest-jsonl "$submission/$split.jsonl" --output-dir "$candidate" --multiturn-adapter-dir "$adapter"
    python3 -m stage01.verify_gate_960ms --manifest "$submission/combined_35.jsonl" --split "$split" \
        --base "$base" --candidate "$candidate" --adapter "$adapter" --max-new-tokens 48 \
        --output "$output/${split}_quality.json" || quality_status=1
    test -s "$output/${split}_quality.json"
done
if (( quality_status != 0 )); then
    printf '%s\n' PILOT_960MS_AUTOMATIC_GATE_FAILED
    exit 1
fi
printf '%s\n' PILOT_960MS_AWAITING_MANUAL_OMISSION_AUDIT
