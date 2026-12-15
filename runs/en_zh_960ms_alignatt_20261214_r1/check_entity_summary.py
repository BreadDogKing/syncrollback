"""复算按句等权的折外 TS 和按录音重采样的留出差。无需逐句材料。"""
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


if __name__ == "__main__":
    main()
