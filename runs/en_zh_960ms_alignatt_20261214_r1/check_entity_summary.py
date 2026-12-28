"""复算句均 TS、留出配对差及六档流式计划的正例覆盖。无需逐句材料。"""
import numpy as np


def paired_summary(counts, sums, draws=2000, seed=20261215):
    counts = np.asarray(counts, dtype=int)
    sums = np.asarray(sums, dtype=float)
    if counts.ndim != 1 or len(counts) < 2 or np.any(counts <= 0):
        raise ValueError("Expected positive recording counts")
    if (sums.shape != (len(counts), 2) or not np.isfinite(sums).all()
            or (sums < 0).any() or (sums > counts[:, None]).any()):
        raise ValueError("Invalid group score totals")
    index = np.random.default_rng(seed).integers(len(counts), size=(draws, len(counts)))
    gap = sums[:, 0] - sums[:, 1]
    diffs = gap[index].sum(1) / counts[index].sum(1)
    jackknife = (gap.sum() - gap) / (counts.sum() - counts)
    return sums.sum(0) / counts.sum(), np.quantile(diffs, [.025, .975]), jackknife


def main():
    fold_sizes = [211, 189, 173, 208, 219]
    fold_ts = [.7744957889414498, .6891633430038755, .742143634777755,
               .6950861784594378, .6697800375715454]
    oof = np.average(fold_ts, weights=fold_sizes)
    # 每场只保留句数及新旧头两列逐句 TS 总和。顺序与原配对抽样一致。
    counts = [4, 21, 4, 5, 7]
    sums = [[2.216666666666667, .6833333333333333],
            [13.597619047619046, 8.015873015873016],
            [2.714285714285714, 1.2619047619047619],
            [4.318181818181818, 1.7727272727272727],
            [1.9333333333333333, 1.4166666666666665]]
    means, ci, loo = paired_summary(counts, sums)
    print(f"折外 {sum(fold_sizes)} 句，TS {oof:.6f}")
    print(f"留出 {sum(counts)} 句，新头 {means[0]:.6f}，旧头 {means[1]:.6f}")
    print(f"差值 {means[0]-means[1]:.6f}，95% 区间 [{ci[0]:.6f}, {ci[1]:.6f}]")
    print(f"逐场剔除差值范围 [{loo.min():.6f}, {loo.max():.6f}]")



# 同一顺序的 20 场录音。每个向量只含每场正例数或完整覆盖的正例数。
POSITIVES = [3, 4, 2, 6, 8, 9, 8, 2, 3, 7, 1, 6, 4, 6, 10, 7, 8, 3, 2, 4]
HITS = {
    850: {
        "fixed": [1, 0, 0, 1, 0, 2, 1, 0, 0, 2, 1, 1, 1, 0, 2, 1, 2, 1, 1, 0],
        "probe": [2, 1, 0, 2, 3, 3, 3, 2, 1, 2, 1, 4, 2, 0, 4, 0, 5, 3, 0, 0],
        "legacy_q85": [1, 1, 0, 1, 0, 2, 0, 0, 1, 1, 1, 1, 0, 0, 2, 1, 2, 0, 1, 0],
        "selected_q85": [1, 0, 0, 1, 1, 3, 0, 0, 1, 2, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0],
        "selected_q70": [1, 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 1, 0, 0, 2, 0, 1, 0, 1, 0],
        "selected_peak": [1, 0, 0, 1, 0, 2, 0, 0, 1, 2, 1, 1, 0, 0, 2, 1, 1, 0, 1, 0],
        "selected_last": [1, 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 1, 0, 0, 2, 1, 1, 0, 1, 0],
    },
    1200: {
        "fixed": [2, 1, 0, 1, 0, 2, 1, 0, 1, 3, 1, 1, 1, 0, 2, 1, 2, 2, 1, 0],
        "probe": [2, 1, 0, 2, 3, 3, 3, 2, 1, 3, 1, 4, 2, 0, 4, 0, 5, 3, 0, 0],
        "legacy_q85": [2, 1, 0, 1, 0, 5, 2, 0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 0, 1, 0],
        "selected_q85": [1, 0, 0, 1, 1, 4, 0, 0, 1, 2, 1, 2, 0, 0, 2, 0, 2, 3, 1, 0],
        "selected_q70": [1, 1, 0, 1, 1, 4, 2, 0, 1, 2, 1, 1, 0, 0, 3, 0, 2, 1, 1, 0],
        "selected_peak": [1, 0, 0, 1, 1, 4, 2, 0, 1, 2, 1, 1, 0, 0, 3, 1, 2, 0, 1, 0],
        "selected_last": [1, 0, 0, 1, 1, 3, 2, 0, 1, 1, 1, 1, 0, 0, 3, 1, 2, 0, 1, 0],
    },
    1549: {
        "fixed": [3, 1, 0, 2, 0, 5, 1, 0, 1, 4, 1, 2, 1, 0, 3, 1, 2, 2, 1, 0],
        "probe": [2, 1, 0, 2, 4, 3, 4, 2, 1, 4, 1, 4, 2, 0, 5, 0, 5, 3, 0, 0],
        "legacy_q85": [2, 1, 0, 2, 0, 5, 2, 0, 1, 2, 1, 1, 0, 0, 4, 1, 4, 2, 2, 0],
        "selected_q85": [2, 1, 0, 2, 3, 6, 4, 1, 1, 5, 1, 4, 1, 0, 5, 1, 5, 3, 2, 0],
        "selected_q70": [2, 1, 0, 2, 1, 4, 2, 0, 1, 3, 1, 2, 0, 0, 5, 0, 2, 3, 1, 0],
        "selected_peak": [1, 2, 0, 1, 1, 4, 3, 0, 1, 3, 1, 1, 0, 0, 5, 2, 3, 2, 2, 0],
        "selected_last": [1, 2, 0, 1, 1, 4, 2, 0, 1, 3, 1, 1, 0, 0, 4, 2, 3, 1, 2, 0],
    },
    1800: {
        "fixed": [3, 1, 0, 2, 1, 6, 3, 0, 1, 4, 1, 2, 1, 0, 4, 1, 3, 3, 1, 0],
        "probe": [2, 1, 0, 2, 5, 3, 5, 2, 1, 5, 1, 4, 2, 0, 5, 0, 5, 3, 0, 0],
        "legacy_q85": [3, 2, 0, 3, 1, 5, 3, 0, 1, 4, 1, 4, 0, 0, 5, 3, 5, 3, 2, 0],
        "selected_q85": [2, 1, 0, 3, 4, 6, 4, 2, 1, 5, 1, 4, 2, 0, 7, 3, 6, 3, 2, 0],
        "selected_q70": [3, 1, 0, 3, 3, 5, 3, 1, 1, 3, 1, 2, 0, 0, 6, 3, 2, 3, 1, 0],
        "selected_peak": [1, 2, 0, 2, 1, 4, 4, 0, 1, 5, 1, 4, 0, 0, 5, 2, 4, 3, 2, 0],
        "selected_last": [1, 2, 0, 3, 1, 4, 2, 0, 1, 5, 1, 3, 0, 0, 5, 2, 3, 3, 2, 0],
    },
    2107: {
        "fixed": [3, 2, 0, 2, 1, 6, 4, 0, 1, 4, 1, 2, 1, 0, 4, 1, 4, 3, 1, 0],
        "probe": [2, 1, 0, 2, 5, 3, 5, 2, 1, 5, 1, 4, 2, 0, 6, 0, 5, 3, 0, 0],
        "legacy_q85": [3, 2, 0, 3, 3, 6, 5, 1, 1, 4, 1, 5, 0, 0, 7, 4, 6, 3, 2, 0],
        "selected_q85": [2, 1, 0, 3, 5, 7, 4, 2, 1, 5, 1, 4, 2, 0, 7, 3, 6, 3, 2, 0],
        "selected_q70": [3, 2, 0, 3, 5, 7, 5, 2, 1, 5, 1, 5, 2, 0, 8, 3, 6, 3, 2, 0],
        "selected_peak": [2, 2, 0, 3, 3, 4, 4, 0, 2, 5, 1, 5, 1, 0, 7, 4, 6, 3, 2, 0],
        "selected_last": [2, 2, 0, 3, 3, 5, 3, 0, 2, 5, 1, 5, 1, 0, 7, 3, 4, 3, 2, 0],
    },
    2338: {
        "fixed": [3, 2, 0, 2, 2, 6, 4, 1, 2, 5, 1, 3, 2, 0, 6, 2, 5, 3, 2, 0],
        "probe": [3, 1, 0, 2, 5, 4, 5, 2, 1, 5, 1, 5, 2, 0, 6, 1, 5, 3, 1, 0],
        "legacy_q85": [3, 2, 0, 3, 6, 8, 5, 2, 2, 5, 1, 6, 2, 0, 8, 4, 6, 3, 2, 0],
        "selected_q85": [2, 1, 0, 3, 5, 7, 4, 2, 2, 5, 1, 5, 2, 0, 7, 3, 6, 3, 2, 0],
        "selected_q70": [3, 2, 0, 3, 5, 7, 5, 2, 1, 5, 1, 6, 2, 0, 8, 3, 6, 3, 2, 0],
        "selected_peak": [2, 2, 0, 3, 6, 5, 4, 1, 2, 5, 1, 5, 2, 0, 7, 4, 6, 3, 2, 0],
        "selected_last": [2, 2, 0, 3, 6, 7, 5, 2, 2, 5, 1, 6, 2, 0, 8, 3, 6, 3, 2, 0],
    },
}


def check_streaming():
    if sum(POSITIVES) != 103 or len(POSITIVES) != 20:
        raise ValueError("Unexpected number of positives or recordings")
    print("计划帧", *next(iter(HITS.values())))
    for budget, hits in HITS.items():
        counts = np.asarray(POSITIVES)
        matrix = np.asarray(list(hits.values()))
        if matrix.shape != (7, 20) or (matrix < 0).any() or (matrix > counts).any():
            raise ValueError("Invalid coverage counts")
        print(budget, *matrix.sum(axis=1))
        for new, other in (("selected_q85", "legacy_q85"), ("selected_q85", "probe"),
                           ("selected_peak", "selected_q85"), ("selected_last", "selected_q85")):
            totals = np.column_stack((hits[new], hits[other]))
            means, ci, _ = paired_summary(counts, totals, seed=20261214)
            print(f"  {new} 减 {other} 为 {(means[0]-means[1])*100:+.2f} 个百分点，"
                  f"95% 区间 [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]")


if __name__ == "__main__":
    main()
    check_streaming()
