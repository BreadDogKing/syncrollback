#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
targets="${1:?Supply the target build directory}"
output="${2:?Supply a new absolute training run directory}"
wait_seconds="${3:-0}"
[[ "$targets" == /* && "$output" == /* && "$wait_seconds" =~ ^[0-9]+$ && ! -e "$output" ]]
receipt="${output}_submission"
mkdir "$receipt"
exec > >(tee "$receipt/monitor.log") 2>&1

deadline=$((SECONDS + wait_seconds))
until [[ -s "$targets/provenance.json" && -s "$targets/train.jsonl" ]]; do
    if (( SECONDS >= deadline )); then
        printf '%s\n' 'Target construction timed out; no NPU job submitted.' >&2
        exit 1
    fi
    printf '%s waiting for targets: ' "$(date -Is)"
    awk '/^prepared / {last = $0} END {print last}' "$targets/build_r2.log"
    sleep 30
done

original="$root/assets/mustc_en_zh_20261207_r1/probe_train.jsonl"
python3 -B -m stage01.audit_multiturn_targets --targets "$targets" --original "$original" \
    | tee "$receipt/target_audit.json"
max_tokens="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["max_new_tokens"])' "$receipt/target_audit.json")"
prior="$root/runs/en_zh_acoustic_gate_20261209_r1"
weights_sha="$receipt/released_en_zh.sha256"
awk '/\/assets\/models\/SimulSense\// {print}' "$prior/inputs.sha256" > "$weights_sha"
[[ "$(wc -l < "$weights_sha")" -eq 4 ]]
sha256sum --strict -c "$weights_sha"
overlay="$root/runs/en_zh_prompt_gate_20261209_r2_preflight/python"
qwen="$(cd ../.. && pwd)/models/Qwen3-8B"
whisper="$(cd ../.. && pwd)/models/whisper-large-v3"
image=sha256:f801a92747b766f7c567efe1e2cabd471f31192c7fb904193217b2c8db03970e
docker run --name "$(basename "$output")-target-preflight" --network none --cpus 2 \
    -v "$root:$root:ro" -v "$receipt:$receipt" -v "$overlay:/suite-overlay:ro" -w "$root" \
    -e PYTHONPATH=/suite-overlay -e OMP_NUM_THREADS=2 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 -e HF_HUB_OFFLINE=1 \
    --entrypoint python3 "$image" -m stage01.train_multiturn_sft --validate-only \
    --manifest "$targets/train.jsonl" --output-dir "$receipt/preflight" \
    --max-new-tokens "$max_tokens" --qwen-path "$qwen" --whisper-path "$whisper" \
    --simulsense-dir "$root/assets/models/SimulSense/translation/en-zh"

launcher="$root/scripts/run_en_zh_multiturn_sft_910b.sh"
sha256sum "$launcher" "$targets/train.jsonl" "$targets/smoke_8.jsonl" "$targets/provenance.json" \
    "$original" "$prior/combined_35.jsonl" "$prior/window_normalize/turn_audit.jsonl" \
    "$prior/window_normalize/instances.omnisteval.jsonl" "$prior/window_normalize/run_summary.json" \
    "$qwen/config.json" "$qwen/tokenizer.json" "$qwen/tokenizer_config.json" "$qwen/pytorch_model.bin" \
    "$whisper/config.json" "$whisper/preprocessor_config.json" "$whisper/model.safetensors" \
    proposed_modules/*.py stage01/*.py > "$receipt/inputs.sha256"
cat "$weights_sha" >> "$receipt/inputs.sha256"
vc list --show-all --days 1 > "$receipt/queue_before_submit.log"
job_name=syncrollback-enzh-multiturn-sft-1209-r1
if rg -q "(^|[[:space:]])${job_name}([[:space:]]|$)" "$receipt/queue_before_submit.log"; then
    printf '%s\n' 'The planned job name already has a scheduler record; do not submit a duplicate.' >&2
    exit 1
fi
printf -v payload 'cd %q && sha256sum --strict -c %q && exec bash %q %q %q %q %q' \
    "$root" "$receipt/inputs.sha256" "$launcher" "$output" "$targets/train.jsonl" "$targets/smoke_8.jsonl" "$max_tokens"
submit=(vc submit -p review-npu-queue -i registry.example.invalid/review/ai_nlp-infinisst-ascend:v1.0.10
    -j "$job_name" -n 1 -mt 1 -g 8 -c 40 -m 420g --nopassenv --exclude review-npu-node --cmd "$payload")
printf '%q ' "${submit[@]}" > "$receipt/command.txt"
printf '\n' >> "$receipt/command.txt"
"${submit[@]}" | tee "$receipt/submit.log"
job="$(rg -m 1 -o 'job-[0-9]+-[a-z0-9]+' "$receipt/submit.log")"
printf '%s\n' "$job" > "$receipt/job_id.txt"

while true; do
    if status="$(timeout 30 vc list --show-all --days 1 --job "$job" 2>&1)"; then
        printf '%s\n%s\n' "$(date -Is) $job" "$status"
        if [[ -f "$output/run.log" ]]; then
            tail -5 "$output/run.log"
        fi
        if printf '%s\n' "$status" | rg -q '\|[[:space:]]*(Completed|Failed|Terminated|Canceled|Cancelled|Error)[[:space:]]*\|'; then
            timeout 30 vc info -j "$job" | tee "$receipt/info_terminal.log"
            break
        fi
    else
        printf '%s monitor query failed for %s: %s\n' "$(date -Is)" "$job" "$status" >&2
    fi
    sleep 30
done
