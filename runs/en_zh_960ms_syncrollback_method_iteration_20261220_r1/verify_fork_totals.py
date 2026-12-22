"""Verify aggregate accounting without accessing controlled recordings or translations."""
import json
import math
from pathlib import Path


def check_totals():
    data = json.loads(Path(__file__).with_name("fork_totals.json").read_text())
    assert len(data["bleu"]) == len({row[0] for row in data["bleu"]}) == 12
    for values in data["bleu"]:
        assert len(data["bleu_columns"]) == len(values)
        row = dict(zip(data["bleu_columns"], values))
        assert row["ref_chars"] == 1711 and row["ref_len"] == 1694
        assert row["totals"][0] == row["sys_len"]
        bp = min(1, math.exp(1 - row["ref_len"] / row["sys_len"]))
        assert math.isclose(bp, row["bp"])
        precisions = []
        assert len(row["counts"]) == len(row["totals"]) == 4
        for i, (n, total) in enumerate(zip(row["counts"], row["totals"]), 1):
            assert 0 < n <= total
            precisions.append(100 * n / total)
            assert math.isclose(precisions[-1], row[f"p{i}"])
        assert len(precisions) == 4
        assert math.isclose(bp * math.prod(precisions) ** 0.25, row["bleu"])

    table = {}
    for values in data["comparisons"]:
        assert len(data["comparison_columns"]) == len(values)
        row = dict(zip(data["comparison_columns"], values))
        table[row["comparison"]] = row
        assert sum(row[k] for k in ("rescue", "harm", "both_correct", "both_failed", "unknown")) == row["n"]
        assert row["net"] == row["rescue"] - row["harm"]
        assert 0 <= sum(row[k] for k in ("partial_rescue", "partial_harm", "partial_unknown")) <= row["partial_n"] <= row["n"]
        for field in data["comparison_columns"][8:14]:
            num, den = map(int, row[field].split("/"))
            assert 0 <= num <= den <= row["n"]
    assert [table[k]["n"] for k in ("B−A", "C−A", "D−B", "F_stop−F")] == [6, 19, 3, 7]
    subgroups = [v for k, v in table.items() if k.startswith("C−A ")]
    assert len(subgroups) == 3
    for key, value in table["C−A"].items():
        if isinstance(value, int):
            assert sum(r[key] for r in subgroups) == value
        elif "/" in value:
            for i in (0, 1):
                assert sum(int(r[key].split("/")[i]) for r in subgroups) == int(value.split("/")[i])
    print("PASS: 12 BLEU decompositions, 35 branches, 8 paired summaries")


if __name__ == "__main__":
    check_totals()
