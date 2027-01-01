"""Check aggregate arithmetic only. The utterances, votes and model weights stay private."""

import json
from pathlib import Path


def check_pair(old: int, new: int, diff: dict, n: int) -> None:
    assert new == diff["both"] + diff["up"]
    assert old == diff["both"] + diff["down"]
    assert n == old + diff["up"] + diff["neither"]
    assert diff["equal"] == diff["both"] + diff["neither"]
    assert abs((new - old) / n - diff["mean"]) < 1e-9


def main() -> None:
    data = json.loads(Path(__file__).with_name("G2_A_DEV30.json").read_text())
    arms = ("base", "fixed0", "fixed18")
    n = data["n"]
    assert n == 30 and data["step"] == [0, 64, 64]
    for mode in ("free", "wait"):
        first = data["first"][mode]
        scores = data["results"][mode]
        for arm in arms:
            path = data["paths"][arm]
            assert path["free_generated"] + data["historical_turns"] == 233
            assert path["free_generated"] - path["wait_generated"] == data["forced_per_model"]
            assert path["trigger_text"] + path["later_before_a"] + path["unchanged_wait"] == n
            assert n - path["trigger_text"] == data["first"]["free"]["totals"][arm]["eos"]
            assert path["agreement"] == path["unchanged_wait"]
            assert path[mode + "_cap"] == 0
            row = scores["totals"][arm]
            assert row["covered"] == row["clean"] + row["duplicate"] + row["conflict_with_target"]
            assert n == row["covered"] + row["wrong"] + row["missing"] + row["unknown"]
            assert row["clean"] == row["empty_clean"] + row["body_clean"]
            assert row["empty_clean"] <= row["empty_covered"] <= first["totals"][arm]["eos"]
        for pair, stats in first["paired"].items():
            new, old = pair.split("-")
            assert {old, new} <= set(arms)
            for key, diff in stats.items():
                assert diff["up"] + diff["down"] + diff["equal"] == n
                x, y = (first["totals"][a][key] for a in (old, new))
                if key == "eos":
                    check_pair(x, y, diff, n)
                else:
                    assert abs(y - x - diff["mean"]) < 1e-8
            for key in ("clean", "covered"):
                x, y = (scores["totals"][a][key] for a in (old, new))
                check_pair(x, y, scores["paired"][pair][key], n)
    for arm in arms:
        changes = data["wait_minus_free"][arm]
        for key in ("clean", "covered"):
            x, y = (data["results"][mode]["totals"][arm][key] for mode in ("free", "wait"))
            check_pair(x, y, changes["paired"]["wait-free"][key], n)
        changed = changes["intervened"]
        assert changed["n"] == n - data["paths"][arm]["unchanged_wait"]
        assert changed["wait"] - changed["free"] == changes["totals"]["wait"]["clean"] - changes["totals"]["free"]["clean"]
    print("Verified totals, matched differences and interventions across 30 talks.")


if __name__ == "__main__":
    main()
