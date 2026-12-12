"""F6：一张总图——信号 → markout 改善 → PnL。全部是测试段（2024-03-01 ~ 03-14）的结果。

只读 results/ 里已经算好的表，不重新计算任何东西：
    .venv/bin/python experiments/f6_summary_figure.py
输出：figures/summary.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.backtest_mm import MARKOUT_HORIZONS  # noqa: E402
from ofml.config import FIGURES, HORIZONS, MAKER_FEE_BPS, RESULTS  # noqa: E402
from ofml.evaluate import mean_se  # noqa: E402

MIN_OK = 3500


def main():
    sel = json.loads((RESULTS / "f5_selected.json").read_text())
    a_sel = sel["alpha"]
    daily = pd.concat([pd.read_csv(RESULTS / "f3_daily_metrics.csv"), pd.read_csv(RESULTS / "f4_daily_metrics.csv")])
    daily = daily[daily.segment == "test"]
    mo = pd.read_csv(RESULTS / "f5_markout_daily.csv")
    mo = mo[(mo.segment == "test") & (mo.variant == "main")]
    ep = pd.read_csv(RESULTS / "f5_episodes.csv")
    ep = ep[(ep.segment == "test") & (ep.variant == "main") & (ep.n_ok >= MIN_OK)].copy()
    ep["pnl_net"] = ep.pnl_gross - MAKER_FEE_BPS * ep.notional

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # ---- 1. 信号：样本外 R²
    ax = axes[0]
    models = [("ofi", "OFI only (linear)", "tab:gray"), ("ridge", "Ridge, 18 features", "tab:orange"),
              ("lgb", "LightGBM, 18 features", "tab:blue")]
    width = 0.26
    for i, (name, label, color) in enumerate(models):
        stats = [mean_se(daily[(daily.model == name) & (daily.h == h)].r2) for h in HORIZONS]
        x = np.arange(len(HORIZONS)) + (i - 1) * width
        ax.bar(x, [s[0] * 100 for s in stats], width, yerr=[s[1] * 100 for s in stats], color=color, label=label,
               capsize=3, ecolor="k", error_kw={"lw": 0.8})
        for xi, s in zip(x, stats):
            ax.text(xi, s[0] * 100 + s[1] * 100 + 0.12, f"{s[0] * 100:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(np.arange(len(HORIZONS)))
    ax.set_xticklabels([f"h = {h}s" for h in HORIZONS])
    ax.axhline(0, color="k", lw=0.6)
    ax.set(ylabel="out-of-sample $R^2$ vs zero forecast (%)", title="1. Signal: mid-price return is predictable,\nless so at longer horizons")
    ax.legend(fontsize=8)

    # ---- 2. markout 曲线
    ax = axes[1]
    for alpha, color, label in ((0.0, "tab:gray", r"$\alpha$ = 0: plain Avellaneda–Stoikov"),
                                (a_sel, "tab:blue", rf"$\alpha$ = {a_sel:g}: skewed by {sel['model']} {sel['h']}s forecast")):
        m = mo[mo.alpha == alpha]
        hs = MARKOUT_HORIZONS[MARKOUT_HORIZONS > 0]
        y = [m[f"sum_{h:g}"].sum() / m[f"cnt_{h:g}"].sum() for h in hs]
        ax.plot(hs, y, "o-", ms=3.5, color=color, label=label)
    ax.axhline(0, color="k", lw=0.6)
    ticks = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60]
    ax.set(xscale="log", xlabel="seconds after the fill (log scale)", ylabel="mean markout per fill (bps)",
           ylim=(-0.85, 0.05), title="2. Adverse selection: where the mid-price is\nafter we get filled")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3, lw=0.3)

    # ---- 3. 累计 PnL
    ax = axes[2]
    for alpha, color in ((0.0, "tab:gray"), (a_sel, "tab:blue")):
        e = ep[ep.alpha == alpha].sort_values(["date", "episode"])
        hours = np.arange(1, len(e) + 1)
        ax.plot(hours, e.pnl_gross.cumsum(), color=color, lw=1.6, label=rf"$\alpha$ = {alpha:g}, before fees")
        ax.plot(hours, e.pnl_net.cumsum(), color=color, lw=1.6, ls="--",
                label=rf"$\alpha$ = {alpha:g}, after {MAKER_FEE_BPS:g} bps maker fee")
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel="hours traded (14 test days)", ylabel="cumulative PnL (bps × units)",
           title="3. PnL of the replayed market maker\n(1 unit per fill, flat at the end of each hour)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, lw=0.3)

    fig.suptitle("Order-flow signal → less adverse selection → PnL   (BTCUSDT perpetual, test period 2024-03-01 to 03-14, "
                 "models and α chosen on 2023-11 only)", fontsize=11, y=1.02)
    fig.tight_layout()
    out = FIGURES / "summary.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
