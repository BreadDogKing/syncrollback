import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_acl60_launcher_routes_talk_and_split_references(tmp_path):
    project = tmp_path / 'projects' / 'syncrollback'
    scripts = project / 'scripts'
    scripts.mkdir(parents=True)
    launcher = scripts / 'run_native_simulsense_acl60_8npu.sh'
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'scripts' / launcher.name, launcher)
    for name in ('native_simulsense_infer', 'convert_native_simulsense', 'summarize_native_simulsense'):
        (scripts / f'{name}.py').touch()
    infinisst = tmp_path / 'projects' / 'InfiniSST'
    scorers = infinisst / 'scripts' / 'eval'
    scorers.mkdir(parents=True)
    for name in ('align_instances_vecalign', 'reference_atoms', 'score_vecalign_laal', 'score_session_comet'):
        (scorers / f'{name}.py').touch()

    data = tmp_path / 'data-set' / 'ACL60_mustc_en-zh_20261202_r1' / 'en-zh'
    data.mkdir(parents=True)
    for split in ('dev', 'tst-COMMON'):
        talks = [f'{split}_first', f'{split}_first_other', *(f'{split}_{index}' for index in range(2, 5))]
        (data / f'{split}_full.source').write_text(''.join(f'/wav/{talk}.wav\n' for talk in talks))
        (data / f'{split}_full.target').write_text('译文\n' * 5)
        rows = ''.join(f'{talk}_0\t原句\t译文\r\n' for talk in talks)
        rows += f'{talks[0]}_1\t第二句\t第二句译文\r\n'
        (data / f'{split}.tsv').write_bytes(('id\tsrc_text\ttgt_text\r\n' + rows).encode())

    run = project / 'run'
    (run / 'upstream').mkdir(parents=True)
    (run / 'upstream_runtime.patch').touch()
    fake_bin = tmp_path / 'bin'
    fake_bin.mkdir()
    fake_python = fake_bin / 'python3'
    fake_python.write_text('''#!/usr/bin/env bash
set -euo pipefail
case "${1##*/}" in
    -c) exit 0 ;;
    -) exec "$TEST_PYTHON" "$@" ;;
    native_simulsense_infer.py|convert_native_simulsense.py)
        while [[ "$1" != --output* ]]; do shift; done
        if [[ "$1" == --output-dir ]]; then
            mkdir "$2"
            touch "$2/predictions.jsonl"
        else
            touch "$2"
        fi
        ;;
    align_instances_vecalign.py|score_vecalign_laal.py|score_session_comet.py)
        [[ "$PWD" == "$TEST_INFINISST" ]]
        step="${1##*/}"
        while [[ "$1" != --reference-tsv ]]; do shift; done
        reference="$2"
        while [[ "$1" != --output ]]; do shift; done
        printf '%s\\n' "$reference" > "$(dirname "$2")/$step.reference"
        ;;
    summarize_native_simulsense.py)
        printf '%s\\n' "$3" > "$2/${1##*/}.reference"
        ;;
    *) exit 1 ;;
esac
''')
    fake_python.chmod(0o755)
    alignment_python = tmp_path / 'miniconda3' / 'envs' / 'infinisst' / 'bin' / 'python'
    alignment_python.parent.mkdir(parents=True)
    alignment_python.symlink_to(fake_python)
    result = subprocess.run(
        ['bash', str(launcher), str(run)],
        env=dict(os.environ, PATH=f'{fake_bin}:{os.environ["PATH"]}', TEST_PYTHON=sys.executable,
                 TEST_INFINISST=str(infinisst)),
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    evaluation = run / 'evaluation'
    smoke_tsv = evaluation / 'manifests' / 'dev_0.tsv'
    for name, expected in {'smoke': smoke_tsv, 'dev': data / 'dev.tsv', 'eval': data / 'tst-COMMON.tsv'}.items():
        routed = list((evaluation / name).glob('*.reference'))
        assert len(routed) == 4
        assert {Path(path.read_text().strip()) for path in routed} == {expected}
    assert smoke_tsv.read_bytes() == (
        'id\tsrc_text\ttgt_text\r\n'
        'dev_first_0\t原句\t译文\r\n'
        'dev_first_1\t第二句\t第二句译文\r\n'
    ).encode()
    assert (evaluation / 'SUCCESS').is_file()
