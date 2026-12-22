#!/usr/bin/env bash
# Explicitly authorized two-node job. No retries. Worker index selects its local eight-rank arm.
set -euo pipefail
umask 077
mode="${1:?probe or train}"
root="${2:?absolute new shared run root}"
sha="${3:?approved launch or probe id}"
config="${4:?absolute worker environment script}"
[[ "$mode" == probe || "$mode" == train ]]
[[ "$root" = /* && "$config" = /* && -f "$config" && "$sha" =~ ^[0-9a-f]{64}$ ]]
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$mode" == probe ]]; then
    [[ "${AUTHORIZED_PROBE_ID:-}" == "$sha" ]]
    mkdir -m700 "$root"
    printf '%s\n' "$sha" > "$root/PROBE_ONLY"
else
    [[ ! -e "$root/PROBE_ONLY" && -f "$root/launch.json" ]]
    python3 - "$root" "$sha" <<'PY'
from pathlib import Path
import hashlib, json, sys
root, expected = Path(sys.argv[1]), sys.argv[2]
raw = (root/'launch.json').read_bytes()
d = json.loads(raw)
if hashlib.sha256(raw).hexdigest()!=expected or d['decision']!='ALLOW_G2_A':
    raise ValueError('No matching written launch')
for key in ('baseline', 'approval'):
    if hashlib.sha256((root/(key+'.json')).read_bytes()).hexdigest()!=d[key]:
        raise ValueError('Approval or baseline drift')
PY
fi
mkdir "$root/submission"
cp "$config" "$root/submission/env.sh"
sha256sum "$root/submission/env.sh" "$repo/scripts/"{submit_paired,run_paired_node}.sh > "$root/submission/inputs.sha256"
printf -v cmd 'exec bash %q %q %q auto %q' "$repo/scripts/run_paired_node.sh" "$mode" "$root" "$sha"
vc submit --type pytorch -p "${PARTITION:?}" -i "${IMAGE:?}" -j "r18-$mode-${sha:0:10}" \
    -n 2 -mt 2 -g 8 -c 160 -m 960g --nopassenv --cmd "$cmd" 2>&1 | tee "$root/submission/submit.log"
