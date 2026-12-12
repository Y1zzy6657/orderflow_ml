"""F4：LightGBM，对比 Ridge。

分三个阶段，按顺序运行；后面的阶段不会影响前面的选择：

  tune      只用验证段（2023-11-08 ~ 11-21）。训练窗口 k 沿用 F3 选定的值（和 Ridge 用同样的数据，
            比较才公平）。对几组树的规模做 walk-forward，每个 h 选平均样本外 R² 最高的一组，
            写进 results/f4_selected.json。
  eval      用选定的配置在验证段和测试段各跑一遍 walk-forward，另加"冻结"版本
            （只用 2023-11 最后 k 天训练，用在整个 2024-03）。保存每天的指标和预测。
  analysis  (1) LightGBM 对 Ridge 的 Diebold–Mariano 检验（每天的 MSE 之差，Newey–West 方差）；
            (2) 验证段上的 permutation importance；
            (3) 成本检查：|r̂| 的分布对比 taker 手续费。

运行：
    .venv/bin/python experiments/f4_lightgbm.py tune        # 约 15 分钟
    .venv/bin/python experiments/f4_lightgbm.py eval        # 约 5 分钟
    .venv/bin/python experiments/f4_lightgbm.py analysis    # 约 3 分钟
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.config import (ALL_DAYS, FIGURES, HORIZONS, RESULTS, TAKER_FEE_BPS, TEST_DAYS,  # noqa: E402
                         TRAIN_DAYS)
from ofml.evaluate import daily_metrics, dm_test, mean_se, r2_oos  # noqa: E402
from ofml.features import feature_names  # noqa: E402
from ofml.models import LGBModel  # noqa: E402
from ofml.walkforward import load_tables, stack, training_days, walk_forward  # noqa: E402

COLS = feature_names()
PREDS = ROOT / "data" / "preds"
CONFIGS = {
    "tiny": dict(num_leaves=7, min_data_in_leaf=5000, n_estimators=100),
    "small": dict(num_leaves=15, min_data_in_leaf=2000, n_estimators=100),
    "small_slow": dict(num_leaves=15, min_data_in_leaf=2000, n_estimators=300, learning_rate=0.02),
    "base": dict(num_leaves=31, min_data_in_leaf=500, n_estimators=200),
    "wide": dict(num_leaves=63, min_data_in_leaf=500, n_estimators=200),
}


def f3_selected() -> dict:
    return {int(h): v for h, v in json.loads((RESULTS / "f3_selected.json").read_text())["by_horizon"].items()}


def val_days(k_max: int):
    return TRAIN_DAYS[7:]          # 和 F3 相同的 14 个验证日（11-08 ~ 11-21）


# ------------------------------------------------------------ tune

def tune():
    tables = load_tables(TRAIN_DAYS)                 # 只读验证段
    ridge = f3_selected()
    rows = []
    for h in HORIZONS:
        k = ridge[h]["k"]
        for name, cfg in CONFIGS.items():
            t0 = time.time()
            m, _ = walk_forward(tables, k, lambda _: LGBModel(**cfg), COLS, test_days=val_days(k), horizons=(h,))
            r2, se = mean_se(m.r2)
            rows.append({"h": h, "k": k, "config": name, "r2_mean": r2, "r2_se": se, "ic_mean": m.ic.mean(),
                         "seconds": time.time() - t0})
            print(f"h={h:>2}s  {name:10s}  R² = {r2 * 100:6.3f}% ± {se * 100:.3f}%   IC = {m.ic.mean():.3f}   "
                  f"{time.time() - t0:4.0f}s", flush=True)
    sel = pd.DataFrame(rows)
    sel.to_csv(RESULTS / "f4_selection.csv", index=False, float_format="%.6g")
    best = {int(h): {"k": int(g.k.iloc[0]), "config": g.loc[g.r2_mean.idxmax(), "config"]}
            for h, g in sel.groupby("h")}
    for h in best:
        best[h]["params"] = CONFIGS[best[h]["config"]]
    (RESULTS / "f4_selected.json").write_text(json.dumps(
        {"selected_on": "2023-11-08 ~ 2023-11-21", "criterion": "mean daily out-of-sample R2 of LightGBM",
         "by_horizon": best}, indent=2))
    print("\n选中：" + "；".join(f"h={h}s → {b['config']}" for h, b in best.items()))


def f4_selected() -> dict:
    return {int(h): v for h, v in json.loads((RESULTS / "f4_selected.json").read_text())["by_horizon"].items()}


# ------------------------------------------------------------ eval

def evaluate():
    tables = load_tables()
    best = f4_selected()
    eval_days = val_days(7) + TEST_DAYS
    daily, preds = [], {d: {} for d in eval_days}
    for h in HORIZONS:
        k, cfg = best[h]["k"], best[h]["params"]
        m, p = walk_forward(tables, k, lambda _: LGBModel(**cfg), COLS, test_days=eval_days, horizons=(h,),
                            keep_predictions=True)
        m["model"] = "lgb"
        daily.append(m)
        for d in p:
            preds[d][h] = p[d][h]
        train = TRAIN_DAYS[-k:]
        X, y = stack(tables, train, COLS, f"r_{h}")
        frozen = LGBModel(**cfg).fit(X, y)
        for d in TEST_DAYS:
            t = tables[d]
            v = t.valid.to_numpy()
            r = daily_metrics(t.loc[v, f"r_{h}"].to_numpy(np.float64), frozen.predict(t.loc[v, COLS].to_numpy()))
            r.update(date=d.isoformat(), segment="test", h=h, k=k, train_first=train[0].isoformat(),
                     train_last=train[-1].isoformat(), model="lgb_frozen")
            daily.append(pd.DataFrame([r]))
        print(f"h={h}s 完成", flush=True)
    daily = pd.concat(daily, ignore_index=True)
    daily.to_csv(RESULTS / "f4_daily_metrics.csv", index=False, float_format="%.6g")
    out_dir = PREDS / "lgb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in eval_days:
        pd.DataFrame({"ts": tables[d].ts.to_numpy(), **{f"p_{h}": preds[d][h] for h in HORIZONS}}).to_parquet(
            out_dir / f"{d.isoformat()}.parquet", index=False)
    print(f"saved {RESULTS / 'f4_daily_metrics.csv'}")


# ------------------------------------------------------------ analysis

def compare_table(daily: pd.DataFrame):
    """验证段 vs 测试段，Ridge vs LightGBM。"""
    rows = []
    print("\n## 1. 样本外 R²（%）：每天一个值，均值 ± 标准误\n")
    print("| h | 模型 | 验证段 2023-11 | 测试段 2024-03 | 测试段（冻结模型） | 测试段 IC | 测试段方向准确率（%） |")
    print("|---|---|---|---|---|---|---|")
    for h in HORIZONS:
        for model in ("ridge", "lgb"):
            cell = {}
            for seg, name in (("val", model), ("test", model), ("test", model + "_frozen")):
                g = daily[(daily.segment == seg) & (daily.h == h) & (daily.model == name)]
                cell[(seg, name)] = mean_se(g.r2)
            g = daily[(daily.segment == "test") & (daily.h == h) & (daily.model == model)]
            ic, ic_se = mean_se(g.ic)
            acc, acc_se = mean_se(g.acc)
            v, t, f = cell[("val", model)], cell[("test", model)], cell[("test", model + "_frozen")]
            rows.append({"h": h, "model": model, "val_r2": v[0], "val_se": v[1], "test_r2": t[0], "test_se": t[1],
                         "frozen_r2": f[0], "frozen_se": f[1], "test_ic": ic, "test_acc": acc})
            print(f"| {h}s | {model} | {v[0] * 100:.2f} ± {v[1] * 100:.2f} | {t[0] * 100:.2f} ± {t[1] * 100:.2f} | "
                  f"{f[0] * 100:.2f} ± {f[1] * 100:.2f} | {ic:.3f} ± {ic_se:.3f} | {acc * 100:.1f} ± {acc_se * 100:.1f} |")
    pd.DataFrame(rows).to_csv(RESULTS / "f4_val_vs_test.csv", index=False, float_format="%.6g")


def dm_table(daily: pd.DataFrame):
    rows = []
    print("\n## 2. LightGBM 对 Ridge：Diebold–Mariano 检验（每天的 MSE 之差 d_t = MSE_lgb − MSE_ridge，"
          "Newey–West 方差，t 分布双侧 p 值）\n")
    print("| 段 | h | 天数 | d 的均值（bps²） | DM 统计量 | p 值 | LightGBM 更好的天数 | "
          "ΔR²（百分点，均值 ± 标准误） | 配对 t 检验 p 值 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for seg in ("val", "test"):
        for h in HORIZONS:
            a = daily[(daily.segment == seg) & (daily.h == h) & (daily.model == "lgb")].set_index("date")
            b = daily[(daily.segment == seg) & (daily.h == h) & (daily.model == "ridge")].set_index("date")
            assert a.index.equals(b.index) and (a.n == b.n).all()
            d = (a.sse / a.n - b.sse / b.n).to_numpy()
            res = dm_test(d)
            dr2 = (a.r2 - b.r2).to_numpy()
            m, se = mean_se(dr2)
            pt = float(stats.ttest_1samp(dr2, 0.0).pvalue)
            rows.append({"segment": seg, "h": h, "days": res["n"], "mean_d": res["mean"], "dm_stat": res["stat"],
                         "dm_p": res["p"], "nw_lags": res["lags"], "days_lgb_better": res["n_negative"],
                         "delta_r2_mean": m, "delta_r2_se": se, "paired_t_p": pt})
            print(f"| {'验证' if seg == 'val' else '测试'} | {h}s | {res['n']} | {res['mean']:+.5f} | {res['stat']:+.2f} | "
                  f"{res['p']:.4f} | {res['n_negative']}/{res['n']} | {m * 100:+.3f} ± {se * 100:.3f} | {pt:.4f} |")
    pd.DataFrame(rows).to_csv(RESULTS / "f4_dm_test.csv", index=False, float_format="%.6g")


def permutation_importance(n_days: int = 5, repeats: int = 3):
    """在验证段最后 n_days 天上：把某个特征在当天内随机打乱，看样本外 R² 掉多少（百分点）。"""
    tables = load_tables(TRAIN_DAYS)
    best = f4_selected()
    rng = np.random.default_rng(0)
    rows = []
    for h in HORIZONS:
        k, cfg = best[h]["k"], best[h]["params"]
        for day in TRAIN_DAYS[-n_days:]:
            X, y = stack(tables, training_days(day, k), COLS, f"r_{h}")
            model = LGBModel(**cfg).fit(X, y)
            Xt, yt = stack(tables, [day], COLS, f"r_{h}")
            base = r2_oos(yt, model.predict(Xt))
            for j, name in enumerate(COLS):
                drops = []
                for _ in range(repeats):
                    Xp = Xt.copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    drops.append(base - r2_oos(yt, model.predict(Xp)))
                rows.append({"h": h, "date": day.isoformat(), "feature": name, "base_r2": base,
                             "r2_drop": float(np.mean(drops))})
    imp = pd.DataFrame(rows)
    imp.to_csv(RESULTS / "f4_permutation_importance.csv", index=False, float_format="%.6g")
    piv = imp.groupby(["feature", "h"]).r2_drop.mean().unstack("h") * 100
    piv = piv.loc[piv[10].sort_values(ascending=False).index]
    print(f"\n## 3. Permutation importance（验证段最后 {n_days} 天；打乱该特征后样本外 R² 下降的百分点）\n")
    print("| 特征 | h=1s | h=10s | h=60s |\n|---|---|---|---|")
    for f, r in piv.iterrows():
        print(f"| {f} | {r[1]:.3f} | {r[10]:.3f} | {r[60]:.3f} |")

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    order = piv.index[::-1]
    for ax, h in zip(axes, HORIZONS):
        g = imp[imp.h == h].groupby("feature").r2_drop
        mean, se = g.mean().loc[order] * 100, (g.std(ddof=1) / np.sqrt(g.count())).loc[order] * 100
        ax.barh(order, mean, xerr=se, color="tab:blue", alpha=0.85, ecolor="k", capsize=2)
        ax.axvline(0, color="k", lw=0.6)
        ax.set(title=f"h = {h}s  (baseline $R^2_{{oos}}$ = {imp[imp.h == h].base_r2.mean() * 100:.2f}%)",
               xlabel="drop in out-of-sample $R^2$ (percentage points)")
    fig.suptitle(f"LightGBM permutation importance on validation days ({TRAIN_DAYS[-n_days]} to {TRAIN_DAYS[-1]})")
    fig.tight_layout()
    fig.savefig(FIGURES / "f4_importance.png", dpi=130)


def cost_check():
    """|r̂| 有多大？和吃单（taker）的手续费比一比。只看测试段的 LightGBM 预测。"""
    tables = load_tables(TEST_DAYS)
    one_way, round_trip = TAKER_FEE_BPS, 2 * TAKER_FEE_BPS
    rows, strat = [], []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = {1: "tab:blue", 10: "tab:orange", 60: "tab:green"}
    for h in HORIZONS:
        p_all, r_all = [], []
        for d in TEST_DAYS:
            pred = pd.read_parquet(PREDS / "lgb" / f"{d.isoformat()}.parquet")
            v = tables[d].valid.to_numpy()
            p_all.append(pred[f"p_{h}"].to_numpy()[v])
            r_all.append(tables[d].loc[v, f"r_{h}"].to_numpy(np.float64))
        p, r = np.concatenate(p_all), np.concatenate(r_all)
        a = np.abs(p)
        q = np.quantile(a, [0.5, 0.9, 0.99, 0.999])
        rows.append({"h": h, "n": len(a), "median": q[0], "p90": q[1], "p99": q[2], "p999": q[3], "max": a.max(),
                     "frac_gt_taker_one_way": float((a > one_way).mean()),
                     "frac_gt_taker_round_trip": float((a > round_trip).mean()),
                     "std_pred": float(p.std()), "std_realized": float(r.std())})
        xs = np.sort(a)
        surv = 1.0 - np.arange(1, len(xs) + 1) / len(xs)
        step = max(1, len(xs) // 4000)
        keep = np.r_[np.arange(0, len(xs) - 2000, step), np.arange(len(xs) - 2000, len(xs) - 1)]
        axes[0].loglog(xs[keep], surv[keep], color=colors[h], label=f"h = {h}s")
        # 假想的吃单策略：|r̂| 超过阈值 θ 就按预测方向吃单，持有 h 秒后再吃单平仓
        for theta in (0.5, 1, 2, 5, 10):
            m = a > theta
            gross = np.sign(p[m]) * r[m]
            strat.append({"h": h, "theta_bps": theta, "n_trades": int(m.sum()), "frac_of_time": float(m.mean()),
                          "gross_bps": float(gross.mean()) if m.any() else np.nan,
                          "net_bps": float(gross.mean() - round_trip) if m.any() else np.nan})
    ax = axes[0]
    ax.axvline(one_way, color="tab:red", ls="--", lw=1.2, label=f"taker fee, one way ({one_way:g} bps)")
    ax.axvline(round_trip, color="tab:red", lw=1.2, label=f"taker fee, round trip ({round_trip:g} bps)")
    ax.set(xlabel=r"$|\hat r|$ (bps)", ylabel=r"fraction of seconds with $|\hat r|$ above x", xlim=(1e-2, 60),
           ylim=(1e-6, 1), title=r"Size of the predicted move $|\hat r|$ vs taker fees (test days, LightGBM)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both", lw=0.3)
    st = pd.DataFrame(strat)
    ax = axes[1]
    for h in HORIZONS:
        g = st[(st.h == h) & (st.n_trades >= 30)]
        ax.plot(g.theta_bps, g.gross_bps, "o-", color=colors[h], label=f"h = {h}s: realized move in predicted direction")
    ax.plot([0.5, 10], [round_trip, round_trip], color="tab:red", lw=1.2, label=f"cost to trade it as a taker ({round_trip:g} bps)")
    ax.set(xscale="log", xlabel=r"trade only when $|\hat r|$ > threshold (bps)", ylabel="bps per trade",
           title="Gross edge per trade vs round-trip taker fee")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, lw=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "f4_cost_check.png", dpi=130)
    pd.DataFrame(rows).to_csv(RESULTS / "f4_pred_size.csv", index=False, float_format="%.6g")
    st.to_csv(RESULTS / "f4_taker_strategy.csv", index=False, float_format="%.6g")

    print(f"\n## 4. 成本检查（测试段，LightGBM）：taker 费率单边 {one_way:g} bps，一买一卖 {round_trip:g} bps\n")
    print("| h | |r̂| 中位数 | 99% 分位 | 99.9% 分位 | 最大值 | |r̂| > 5 bps 的比例 | |r̂| > 10 bps 的比例 |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['h']}s | {r['median']:.3f} | {r['p99']:.2f} | {r['p999']:.2f} | {r['max']:.1f} | "
              f"{r['frac_gt_taker_one_way']:.4%} | {r['frac_gt_taker_round_trip']:.4%} |")
    print("\n假想的吃单策略：|r̂| > θ 时按预测方向吃单，h 秒后吃单平仓（每笔成本 10 bps，未计价差和滑点）\n")
    print("| h | θ（bps） | 笔数 | 占全部秒数 | 方向上实际走了（bps） | 扣费后（bps） |")
    print("|---|---|---|---|---|---|")
    for _, r in st.iterrows():
        if r.n_trades:
            print(f"| {int(r.h)}s | {r.theta_bps:g} | {int(r.n_trades):,} | {r.frac_of_time:.3%} | "
                  f"{r.gross_bps:+.2f} | {r.net_bps:+.2f} |")


def analysis():
    f3 = pd.read_csv(RESULTS / "f3_daily_metrics.csv")
    f4 = pd.read_csv(RESULTS / "f4_daily_metrics.csv")
    daily = pd.concat([f3[f3.model.isin(["ridge", "ridge_frozen"])], f4], ignore_index=True)
    FIGURES.mkdir(exist_ok=True)
    compare_table(daily)
    dm_table(daily)
    permutation_importance()
    cost_check()
    print(f"\nsaved figures/f4_importance.png, figures/f4_cost_check.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "eval", "analysis"])
    {"tune": tune, "eval": evaluate, "analysis": analysis}[ap.parse_args().stage]()
