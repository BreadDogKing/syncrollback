#!/usr/bin/env bash
# Submit one approved paired zero update probe through the site vc gateway.
set -euo pipefail
umask 077

scenario="${1:?scenario: none rank abort slow hard_exit}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
catalog="$repo/scripts/probe_ids.json"
item="$(python3 - "$catalog" "$scenario" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1])):
    if row["INJECT"] == sys.argv[2]:
        print(json.dumps(row, separators=(",", ":")))
        break
else:
    raise SystemExit("unknown probe scenario")
PY
)"
eval "$(python3 - "$item" <<'PY'
import json, sys
row=json.loads(sys.argv[1])
for key in ("PROBE_ID", "INJECT", "SECONDS_TO_TEST", "JOB_WALL_SECONDS"):
    print(f'{key}={row[key]!r}')
PY
)"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
root="$repo/runs/en_zh_r18_probe_${INJECT}_${stamp}"
mkdir -m700 "$root" "$root/submission"
printf '%s\n' "$PROBE_ID" > "$root/PROBE_ONLY"
cat > "$root/submission/env.sh" <<EOF
export PROBE_ID=$PROBE_ID
export INJECT=$INJECT
export SECONDS_TO_TEST=$SECONDS_TO_TEST
export JOB_WALL_SECONDS=$JOB_WALL_SECONDS
EOF
git -C "$repo" rev-parse HEAD > "$root/submission/HEAD"
sha256sum "$root/submission/env.sh" "$root/submission/HEAD" \
  "$repo/scripts/submit_paired.sh" "$repo/scripts/run_paired_node.sh" \
  "$repo/scripts/paired_job.py" "$repo/scripts/probe_ids.json" \
  "$repo/stage01/paired_runtime.py" "$repo/stage01/paired_common.py" \
  "$repo/stage01/paired_probe.py" "$repo/stage01/paired_safety.py" \
  "$repo/stage01/train_sft_v2.py" > "$root/submission/inputs.sha256"

name="sr-r18-probe-${INJECT}-${stamp}"
cmd="exec bash '$repo/scripts/run_paired_node.sh' probe '$root' auto '$PROBE_ID'"
printf '%q ' vc submit -p pdgpu-aispeech-ai \
  -i hub.szaic.com/hpc/ai_nlp-infinisst-ascend:v1.0.10 \
  -j "$name" -n 2 -mt 2 -g 8 -c 160 -m 960g --nopassenv \
  --cmd "$cmd" > "$root/submission/command.txt"
vc submit -p pdgpu-aispeech-ai \
  -i hub.szaic.com/hpc/ai_nlp-infinisst-ascend:v1.0.10 \
  -j "$name" -n 2 -mt 2 -g 8 -c 160 -m 960g --nopassenv \
  --cmd "$cmd" 2>&1 | tee "$root/submission/submit.log"
grep -Eo 'job-[0-9]+-[[:alnum:]]+' "$root/submission/submit.log" | sort -u > "$root/submission/job_ids.txt"
test "$(wc -l < "$root/submission/job_ids.txt")" = 1
job_id="$(cat "$root/submission/job_ids.txt")"
vc info -j "$job_id" > "$root/submission/info_first.log" 2>&1 || true
printf '%s\n' "$root"
