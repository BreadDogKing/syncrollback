"""Check runtime matching and strict output joins for the completed recovery experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from proposed_modules.joint_sft_checkpoint import sha256
from stage01.train_recovery_sft import ACCUM, UPDATES, WORLD, _load_data, _lr, _order, recovery_weights


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit_arm(root: Path, arm: str, rows: list[dict], pairs: list[dict], data_sha: str, pair_sha: str) -> dict:
    folder = root / arm
    metadata = json.loads((folder / "training_summary.json").read_text())
    covered_weight, withheld_weight = recovery_weights(enabled=arm == "recovery")
    assert metadata["optimizer_steps_after_anchor"] == UPDATES
    assert metadata["manifest_sha256"] == data_sha and metadata["pair_sha256"] == pair_sha
    assert metadata["auxiliary_coefficients"] == {"covered": covered_weight, "withheld": withheld_weight}
    assert metadata["confirm50_opened"] is False
    checkpoint = folder / f"step_{UPDATES}"
    assert sha256(checkpoint / "checkpoint.json") == metadata["checkpoint_sha256"]
    saved = json.loads((checkpoint / "checkpoint.json").read_text())
    assert saved["weights_only"] is True and saved["optimizer_step"] == UPDATES
    assert all(sha256(checkpoint / name) == digest for name, digest in saved["files_sha256"].items())
    seen_pairs = set()
    token_counts = dict(primary=0, covered=0, withheld=0)
    first_losses = []
    for rank in range(WORLD):
        ledger = _read_jsonl(folder / f"rank_{rank}.jsonl")
        sequence = _order(rows, rank)
        assert [record["step"] for record in ledger] == list(range(1, UPDATES + 1))
        first = ledger[0]
        assert first["frozen_unchanged"] is True
        for group in ("speech_adapter", "lora"):
            norm = first["gradients"][group]["max_parameter_grad_l2"]
            assert 0 < norm < math.inf and first["updates"][group]["changed_tensors"] > 0
        first_losses.append([*[stat["ce"] for stat in first["primary"]], first["covered"]["ce"], first["withheld"]["ce"]])
        for record in ledger:
            step = record["step"]
            assert record["pair_id"] == pairs[(step - 1) * WORLD + rank]["id"]
            assert record["pair_id"] not in seen_pairs
            seen_pairs.add(record["pair_id"])
            assert record["learning_rate"] == _lr(step) and 0 < record["grad_norm"] < math.inf
            assert len(record["primary"]) == ACCUM
            for primary in record["primary"]:
                _, row = next(sequence)
                assert primary["coefficient"] == 1 / ACCUM and primary["id"] == row["id"]
                assert primary["labels"] > 0 and 0 <= primary["ce"] < math.inf
                token_counts["primary"] += primary["labels"]
            for branch, weight in (("covered", covered_weight), ("withheld", withheld_weight)):
                stat = record[branch]
                assert stat["coefficient"] == weight and 0 <= stat["ce"] < math.inf
                assert stat["labels"] == 1 if branch == "covered" else 3 <= stat["labels"] <= 14
                token_counts[branch] += stat["labels"]
    assert seen_pairs == {row["id"] for row in pairs}
    return {"checkpoint_sha256": metadata["checkpoint_sha256"], "first_losses_by_rank": first_losses,
            "token_counts": token_counts, "pair_count": len(seen_pairs), "coefficient": metadata["auxiliary_coefficients"]}


def main(output: Path) -> None:
    run = Path(__file__).resolve().parent
    roots = run.parent
    args = type("Inputs", (), {
        "manifest": roots / "en_zh_960ms_sft_v2_20261211_r1/train.jsonl",
        "pairs": roots / "en_zh_960ms_recovery_supervision_20261213_r1/PRIVATE_train_gap_pairs.jsonl",
        "pair_audit": roots / "en_zh_960ms_recovery_supervision_20261213_r1/independent_audit.json",
        "mechanism_eval": roots / "en_zh_960ms_sft_recovery_pairs_20261213_r1/PRIVATE_pairs.jsonl",
        "anchor": roots / "en_zh_960ms_sft_v2_20261212_r3/npu_run/train/step_1000",
    })()
    rows, pairs, data_sha, pair_sha = _load_data(args)
    arms = {arm: audit_arm(output, arm, rows, pairs, data_sha, pair_sha) for arm in ("control", "recovery")}
    assert arms["control"]["token_counts"] == arms["recovery"]["token_counts"]
    eval_cases = _read_jsonl(args.mechanism_eval)
    report = {"arms": arms, "pairs": [], "confirm50_opened": False}
    observations = {arm: json.loads((output / f"{arm}_mechanism.json").read_text())
                    for arm in ("anchor", "control", "recovery")}
    for index, case in enumerate(eval_cases):
        values = {}
        for arm, prediction in observations.items():
            row = prediction[index]
            assert (row["id"], row["true_final"], row["withheld_zh"], row["cut_sample"]) == (
                case["id"], case["true_final"], case["withheld_zh"], case["cut_sample"],
            )
            values[arm] = {branch: {key: row[branch][key] for key in ("text", "stop", "stop_reason", "eos_margin")
                                     if key in row[branch]} for branch in ("complete", "withheld")}
        report["pairs"].append({"id": case["id"], "true_final": case["true_final"], "target": case["withheld_zh"],
                                "arms": values})
    assert all(len(values) == len(eval_cases) for values in observations.values())
    with (run / "training_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
