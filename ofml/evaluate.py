"""评估指标和统计检验。

- 样本外 R²（以零预测为基准）：R²_oos = 1 − Σ(r − r̂)² / Σ r²
- 方向准确率：在 r ≠ 0 且 r̂ ≠ 0 的样本上，sign(r̂) = sign(r) 的比例
- IC：r̂ 与 r 的 Spearman 秩相关
- 跨天汇总：均值 ± 标准误（标准误 = 天与天之间的样本标准差 / √天数）。
  按天汇总的好处是 h = 10s、60s 时同一天内目标高度重叠，逐样本的标准误会严重偏小，
  而"每天一个数"之间的相关性弱得多。
- Diebold–Mariano 检验：对每天的损失差 d_t 检验 E[d] = 0，方差用 Newey–West 估计。
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def r2_oos(r: np.ndarray, rhat: np.ndarray) -> float:
    denom = float(np.sum(np.square(r, dtype=np.float64)))
    if denom == 0:
        return float("nan")
    return 1.0 - float(np.sum(np.square(r - rhat, dtype=np.float64))) / denom


def direction_accuracy(r: np.ndarray, rhat: np.ndarray) -> float:
    m = (r != 0) & (rhat != 0)
    if not m.any():
        return float("nan")
    return float((np.sign(r[m]) == np.sign(rhat[m])).mean())


def spearman_ic(r: np.ndarray, rhat: np.ndarray) -> float:
    if len(r) < 3 or np.ptp(rhat) == 0 or np.ptp(r) == 0:
        return float("nan")
    return float(stats.spearmanr(rhat, r).statistic)


def daily_metrics(r: np.ndarray, rhat: np.ndarray) -> dict:
    r = np.asarray(r, dtype=np.float64)
    rhat = np.asarray(rhat, dtype=np.float64)
    return {"n": int(len(r)), "sse": float(np.sum((r - rhat) ** 2)), "ss0": float(np.sum(r ** 2)),
            "r2": r2_oos(r, rhat), "acc": direction_accuracy(r, rhat), "ic": spearman_ic(r, rhat),
            "frac_zero": float((r == 0).mean())}


def mean_se(x) -> "tuple[float, float]":
    """均值和它的标准误（忽略 NaN）。"""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def newey_west_var_of_mean(d: np.ndarray, lags: int) -> float:
    """样本均值的方差的 Newey–West（Bartlett 核）估计：允许 d_t 有异方差和 lags 阶以内的自相关。"""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    e = d - d.mean()
    lrv = float(e @ e) / n
    for j in range(1, lags + 1):
        lrv += 2.0 * (1.0 - j / (lags + 1.0)) * float(e[j:] @ e[:-j]) / n
    return max(lrv, 0.0) / n


def dm_test(d, lags: "int | None" = None) -> dict:
    """Diebold–Mariano 检验。d_t = 模型 A 的损失 − 模型 B 的损失（这里是每天的值）。

    H0: E[d] = 0。统计量 = d̄ / sqrt(NW 方差)，按自由度 n−1 的 t 分布给双侧 p 值
    （样本只有十几天，用 t 分布比用正态分布保守）。lags 缺省取 floor(4·(n/100)^{2/9})。
    d̄ < 0 表示模型 A 更好。
    """
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    var = newey_west_var_of_mean(d, lags)
    stat = float(d.mean() / np.sqrt(var)) if var > 0 else float("nan")
    p = float(2 * stats.t.sf(abs(stat), df=n - 1)) if np.isfinite(stat) else float("nan")
    return {"n": n, "lags": lags, "mean": float(d.mean()), "stat": stat, "p": p,
            "n_negative": int((d < 0).sum())}


def bootstrap_mean_ci(values_by_block: "list[np.ndarray]", n_boot: int = 10_000, seed: int = 0,
                      level: float = 0.95) -> "tuple[float, float, float]":
    """按块（这里一块 = 一天）重抽样的自助法：返回 (全样本均值, 区间下界, 区间上界)。

    每次有放回地抽取与原来同样多的块，把抽到的块里的所有观测合在一起求均值。
    同一天内的观测彼此相关，整天一起抽才不会低估不确定性。
    """
    sums = np.array([float(np.sum(v)) for v in values_by_block])
    counts = np.array([len(v) for v in values_by_block], dtype=np.float64)
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    return point, float(lo), float(hi)


def bootstrap_diff_of_means(sum_a, cnt_a, sum_b, cnt_b, n_boot: int = 10_000, seed: int = 0,
                            level: float = 0.95) -> "tuple[float, float, float]":
    """两组观测的均值之差 mean(a) − mean(b) 的按块自助法区间。

    输入是每个块（每天）里两组各自的"总和"和"个数"；两组在同一天里一起被抽到（配对）。
    用在 markout 上：a、b 是两种策略各自的成交，笔数不同，所以不能逐笔相减，只能比较均值。
    """
    sum_a, cnt_a = np.asarray(sum_a, dtype=np.float64), np.asarray(cnt_a, dtype=np.float64)
    sum_b, cnt_b = np.asarray(sum_b, dtype=np.float64), np.asarray(cnt_b, dtype=np.float64)
    point = float(sum_a.sum() / cnt_a.sum() - sum_b.sum() / cnt_b.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sum_a), size=(n_boot, len(sum_a)))
    boot = sum_a[idx].sum(axis=1) / cnt_a[idx].sum(axis=1) - sum_b[idx].sum(axis=1) / cnt_b[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    return point, float(lo), float(hi)
