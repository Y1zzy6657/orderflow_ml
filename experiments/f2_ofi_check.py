"""F2 验收：同期回归 Δm_[t-w,t] = β·OFI_[t-w,t] + ε，用来检查 OFI 算对了没有。

Cont, Kukanov & Stoikov (2014) 的结论是：同一时间窗内，中间价的变化和 OFI 近似成线性，R² 很高。
这里对训练/验证段（2023-11）的每一天、每个窗口 w ∈ {1, 5, 30} 秒，用互不重叠的窗口做回归。
这是"同期"关系（用 t 时刻已经发生的订单流解释已经发生的价格变化），不是预测，所以 R² 高是应该的。

运行（几秒钟）：
    .venv/bin/python experiments/f2_ofi_check.py
输出：results/f2_ofi_regression.csv、figures/f2_ofi_contemporaneous.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.config import FIGURES, RESULTS, TRAIN_DAYS, WINDOWS, day_start_ms  # noqa: E402
from ofml.evaluate import mean_se  # noqa: E402
from ofml.walkforward import load_tables  # noqa: E402


def ols(x, y):
    """一元最小二乘（带截距）：返回斜率、截距、R²。"""
    xc, yc = x - x.mean(), y - y.mean()
    beta = float(xc @ yc / (xc @ xc))
    resid = yc - beta * xc
    return beta, float(y.mean() - beta * x.mean()), 1.0 - float(resid @ resid) / float(yc @ yc)


def main():
    tables = load_tables(TRAIN_DAYS)
    rows, pooled = [], {w: [] for w in WINDOWS}
    for day, t in tables.items():
        rel = t.ts.to_numpy() - day_start_ms(day)
        for w in WINDOWS:
            m = t.valid.to_numpy() & (rel % (w * 1000) == 0)         # 互不重叠的窗口
            x = t.loc[m, f"ofi_{w}"].to_numpy(np.float64)
            y = t.loc[m, f"ret_{w}"].to_numpy(np.float64)
            beta, alpha, r2 = ols(x, y)
            rows.append({"date": day.isoformat(), "w": w, "n": int(m.sum()), "beta_bps_per_btc": beta,
                         "alpha_bps": alpha, "r2": r2, "corr": float(np.corrcoef(x, y)[0, 1])})
            pooled[w].append((x / x.std(), y))                       # 画图用：OFI 按当天标准差归一化
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "f2_ofi_regression.csv", index=False, float_format="%.6g")

    print("同期回归 Δm = α + β·OFI（2023-11，21 天，每天单独回归，互不重叠的窗口）\n")
    print("| 窗口 w | 每天样本数 | R²（均值 ± 标准误） | R² 最小 ~ 最大 | β（bps / BTC） |")
    print("|---|---|---|---|---|")
    for w in WINDOWS:
        d = df[df.w == w]
        r2, se = mean_se(d.r2)
        b, bse = mean_se(d.beta_bps_per_btc)
        print(f"| {w}s | {int(d.n.mean()):,} | {r2:.3f} ± {se:.3f} | {d.r2.min():.3f} ~ {d.r2.max():.3f} | "
              f"{b:.4f} ± {bse:.4f} |")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, w in zip(axes, WINDOWS):
        x = np.concatenate([a for a, _ in pooled[w]])
        y = np.concatenate([b for _, b in pooled[w]])
        edges = np.quantile(x, np.linspace(0, 1, 41))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 39)
        bx = np.array([x[idx == i].mean() for i in range(40)])
        by = np.array([y[idx == i].mean() for i in range(40)])
        sub = np.random.default_rng(0).choice(len(x), min(len(x), 20_000), replace=False)
        ax.scatter(x[sub], y[sub], s=2, alpha=0.08, color="tab:gray", rasterized=True)
        ax.plot(bx, by, "o-", ms=3.5, color="tab:red", label="mean of 40 quantile bins")
        lim_x = np.quantile(np.abs(x), 0.999)
        lim_y = np.quantile(np.abs(y), 0.999)
        ax.set(xlim=(-lim_x, lim_x), ylim=(-lim_y, lim_y), xlabel=f"OFI over {w}s (daily std units)",
               ylabel="mid-price change over the same window (bps)",
               title=f"w = {w}s   mean daily $R^2$ = {df[df.w == w].r2.mean():.2f}")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Contemporaneous price impact of order-flow imbalance, BTCUSDT perp, 2023-11-01 to 11-21", y=1.0)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "f2_ofi_contemporaneous.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
