from pathlib import Path


def test_formal_launcher_runs_and_scores_repeated_input_for_both_languages():
    script = (Path(__file__).resolve().parents[1] / "scripts/03_run_stage1_compare.sh").read_text()

    assert script.count("--policy repeated_input") == 2
    assert script.count('${OUT_ROOT}/en_zh/repeated_input') == 2
    assert script.count('${OUT_ROOT}/en_de/repeated_input') == 2
    assert script.count('--match-budget-from "${OUT_ROOT}/en_zh/selective_retain/turn_audit.jsonl"') == 2
    assert script.count('--match-budget-from "${OUT_ROOT}/en_de/selective_retain/turn_audit.jsonl"') == 2
    assert script.count("--heads-json") == 8
    assert script.count("--require-xcomet") == 2
