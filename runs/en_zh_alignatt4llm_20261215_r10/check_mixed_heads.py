"""用三组互斥的读回 TS 合计值复算混合选头。只依赖 Python 标准库。"""
import csv
import math
from pathlib import Path


def rank_heads(path: Path) -> list[tuple[int, float]]:
    scores = {}
    with path.open(encoding="utf-8") as src:
        reader = csv.reader(src, delimiter="\t")
        if next(reader) != ["head", "long_only_987", "earlier_only_541", "overlap_13"]:
            raise ValueError("Unexpected header")
        for key, long_only, earlier_only, overlap in reader:
            head = int(key)
            if head in scores or not 0 <= head < 1152:
                raise ValueError("Invalid head")
            totals = list(map(float, (long_only, earlier_only, overlap)))
            if not all(0 <= x <= n for x, n in zip(totals, (987, 541, 13))):
                raise ValueError("Invalid score sum")
            scores[head] = math.fsum(totals) / 1541
    if len(scores) != 1152:
        raise ValueError("Incomplete scores")
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


if __name__ == "__main__":
    ranking = rank_heads(Path(__file__).with_name("mixed_head_totals.tsv"))
    if [i for i, _ in ranking[:8]] != [489, 491, 488, 591, 408, 635, 430, 682]:
        raise ValueError("Head ranking changed")
    for pos, (index, score) in enumerate(ranking[:10], 1):
        print(f"{pos:2d}  {divmod(index, 32)}  {score:.4%}")
    print(f"第八与第九相差 {(ranking[7][1]-ranking[8][1])*100:.4f} 个百分点")
