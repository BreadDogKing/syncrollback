#!/usr/bin/env bash
set -euo pipefail

output="${1:?Supply a new absolute output directory}"
manifest="${2:?Supply the verified 4096-row target manifest}"
smoke="${3:?Supply the verified 8-row smoke target manifest}"
max_tokens="${4:-48}"
[[ "$output" == /* && "$manifest" == /* && "$smoke" == /* ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
prior="$root/runs/en_zh_910b_20261208_r1"
acoustic="$root/runs/en_zh_acoustic_gate_20261209_r1"
home_root="$(cd ../.. && pwd)"
whisper="$home_root/models/whisper-large-v3"
qwen="$home_root/models/Qwen3-8B"
simulsense="$root/assets/models/SimulSense/translation/en-zh"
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
(cd "$prior" && sha256sum --strict --check wheels.SHA256SUMS)
python3 -m pip --disable-pip-version-check install --no-index --no-deps \
    --target "$output/python" "$prior"/wheels/*.whl
export PYTHONPATH="$output/python:$root${PYTHONPATH:+:$PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"

python3 - <<'PY'
import tbe
import torch
import torch_npu
import transformers

assert torch.npu.is_available() and torch.npu.device_count() == 8
assert transformers.__version__ == '4.57.6'
print('SFT_910B_RUNTIME_PASS', torch.__version__, torch.npu.get_device_name(0))
PY

flags=(--whisper-path "$whisper" --qwen-path "$qwen" --simulsense-dir "$simulsense"
    --streaming-prompt-mode standard --whisper-left-context-ms 0 --whisper-do-normalize
    --max-new-tokens "$max_tokens")

python3 -m stage01.train_multiturn_sft "${flags[@]}" --validate-only \
    --manifest "$manifest" --output-dir "$output/full_preflight"
python3 -m stage01.train_multiturn_sft "${flags[@]}" --validate-only \
    --manifest "$smoke" --expected-rows 8 --output-dir "$output/smoke_preflight"

torchrun --standalone --nproc-per-node=8 --module stage01.train_multiturn_sft \
    "${flags[@]}" --manifest "$smoke" --expected-rows 8 --accumulation-steps 1 \
    --output-dir "$output/smoke"
python3 -m stage01.verify_multiturn_sft training --root "$output/smoke" --manifest "$smoke" --steps 1

python3 -m stage01.run_stage1_streaming "${flags[@]}" \
    --manifest-jsonl "$smoke" --max-samples 1 --output-dir "$output/smoke_readback" \
    --multiturn-adapter-dir "$output/smoke/adapter" --device npu:0 \
    --tgt-lang zh --policy no_retain --chunk-ms 1000 --disable-external-truncation
test -s "$output/smoke_readback/instances.omnisteval.jsonl"
printf '%s\n' SFT_8_NPU_SMOKE_PASS

torchrun --standalone --nproc-per-node=8 --module stage01.train_multiturn_sft \
    "${flags[@]}" --manifest "$manifest" --output-dir "$output/epoch1"
python3 -m stage01.verify_multiturn_sft training --root "$output/epoch1" --manifest "$manifest" --steps 64

python3 -m stage01.run_stage1_streaming "${flags[@]}" \
    --manifest-jsonl "$acoustic/combined_35.jsonl" --output-dir "$output/gate" \
    --multiturn-adapter-dir "$output/epoch1/adapter" --device npu:0 \
    --tgt-lang zh --policy no_retain --chunk-ms 1000 --disable-external-truncation
python3 -m stage01.verify_multiturn_sft gate --root "$output" --acoustic "$acoustic"
