"""F5：把预测信号接入 Avellaneda–Stoikov 做市，在真实成交上回放，看能不能降低逆向选择。

    保留价  r_t = m_t + α·r̂_{t,h}·m_t/10⁴ − q_t·γ·σ²·(T − t)        α = 0 就是原来的 A-S

三个阶段：
  calibrate  每天估计 σ 和成交强度参数 A、k。回放第 d 天时用的是第 d−1 天估出来的参数（不用当天的）。
  select     只用验证段（2023-11-08 ~ 11-21）。γ 固定为 1e-3（不调）。在
             模型 ∈ {ridge, lgb} × h ∈ {1, 10, 60} 秒 × α ∈ {0.25, 0.5, 1, 2, 4} 里，
             选"扣 maker 费后每小时平均 PnL"最高的一组，写进 results/f5_selected.json。
             验证段用的预测都是 walk-forward 的样本外预测。
  test       在测试段（2024-03）和验证段上回放 α = 0 和选定的 α，记录每一笔成交，
             计算成交后 0 ~ 60 秒的 markout、扣费前后的 PnL、库存波动，并按天做块自助法。
             另外做稳健性检查：更严格的成交规则、不同的 γ、整个 α 网格在测试段上的表现（只展示，不参与选择）。

运行：
    .venv/bin/python experiments/f5_mm_backtest.py calibrate   # 约 1 分钟
    .venv/bin/python experiments/f5_mm_backtest.py select      # 约 2 分钟
    .venv/bin/python experiments/f5_mm_backtest.py test        # 约 6 分钟
    .venv/bin/python experiments/f5_mm_backtest.py report      # 只重新出表和图，几秒钟
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.backtest_mm import (MARKOUT_HORIZONS, TICK, calibrate, fill_times, half_spread_bps,  # noqa: E402
                              make_day, markouts, run_day, to_ticks)
from ofml.config import (ALL_DAYS, FIGURES, HORIZONS, MAKER_FEE_BPS, RESULTS, TEST_DAYS, TRAIN_DAYS,  # noqa: E402
                         features_path)
from ofml.evaluate import bootstrap_diff_of_means, bootstrap_mean_ci, mean_se  # noqa: E402
from ofml.io import load_mid_ticks, load_trades  # noqa: E402

PREDS = ROOT / "data" / "preds"
VAL_DAYS = TRAIN_DAYS[7:]
GAMMA = 1e-3                       # 风险厌恶系数，固定不调（market-making-sim 里扫描范围的中间值）
T_EPISODE = 3600                   # 一个 episode = 1 小时
Q_MAX = 10
ALPHA_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
MODELS = ("ridge", "lgb")
MIN_OK = 3500                      # 一个 episode 里至少要有这么多秒能正常报价，否则不计入统计（数据中断）
ROBUST_GAMMAS = (3e-4, 3e-3)


def load_day(day):
    t = pd.read_parquet(features_path(day), columns=["ts", "mid", "bid_px", "ask_px", "valid"])
    trades = load_trades(day)
    dd = make_day(t.ts.to_numpy(), t.mid.to_numpy(), t.bid_px.to_numpy(), t.ask_px.to_numpy(),
                  t.valid.to_numpy(), trades)
    return dd, trades


def load_pred(model, day, h):
    return pd.read_parquet(PREDS / model / f"{day.isoformat()}.parquet", columns=[f"p_{h}"])[f"p_{h}"].to_numpy()


def prev_day_params(day) -> dict:
    cal = pd.read_csv(RESULTS / "f5_calibration.csv").set_index("date")
    prev = ALL_DAYS[ALL_DAYS.index(day) - 1]
    return cal.loc[prev.isoformat()].to_dict()


def episode_rows(ep, labels, day, extra):
    rows = []
    for c, lab in enumerate(labels):
        for e in range(len(ep["episode"])):
            rows.append({"date": day.isoformat(), **extra, **lab, "episode": int(ep["episode"][e]),
                         "n_ok": int(ep["n_ok"][e]), "pnl_gross": float(ep["pnl_bps"][e, c]),
                         "notional": float(ep["notional"][e, c]), "n_fills": float(ep["n_fills"][e, c]),
                         "q_end": float(ep["q_end"][e, c]), "mean_q2": float(ep["mean_q2"][e, c]),
                         "mean_abs_q": float(ep["mean_abs_q"][e, c]), "max_abs_q": float(ep["max_abs_q"][e, c])})
    return rows


def add_net(df: pd.DataFrame, fee_bps: float = MAKER_FEE_BPS) -> pd.DataFrame:
    df = df[df.n_ok >= MIN_OK].copy()
    df["fee"] = fee_bps * df.notional
    df["pnl_net"] = df.pnl_gross - df.fee
    return df


# ------------------------------------------------------------ calibrate

def _calibrate_one(day):
    dd, _ = load_day(day)
    return {"date": day.isoformat(), **calibrate(dd)}


def stage_calibrate():
    with ProcessPoolExecutor(4) as ex:
        cal = pd.DataFrame(list(ex.map(_calibrate_one, ALL_DAYS)))
    cal["half_spread_start_bps"] = half_spread_bps(GAMMA, cal.sigma, cal.k, T_EPISODE)
    cal["half_spread_end_bps"] = half_spread_bps(GAMMA, cal.sigma, cal.k, 1)
    cal.to_csv(RESULTS / "f5_calibration.csv", index=False, float_format="%.6g")
    for name, days in (("2023-11", TRAIN_DAYS), ("2024-03", TEST_DAYS)):
        c = cal[cal.date.isin([d.isoformat() for d in days])]
        print(f"{name}: σ = {c.sigma.mean():.2f} bps/√s（{c.sigma.min():.2f} ~ {c.sigma.max():.2f}），"
              f"k = {c.k.mean():.2f}/bp，A = {c.A.mean():.3f}/s，1 bp 处每秒成交概率 {c.p_fill_1bp.mean():.3f}；"
              f"A-S 半价差 {c.half_spread_end_bps.mean():.2f} ~ {c.half_spread_start_bps.mean():.2f} bps")


# ------------------------------------------------------------ select（只用验证段）

def _select_one(day):
    dd, _ = load_day(day)
    par = prev_day_params(day)
    labels = [{"model": "none", "h": 0, "alpha": 0.0}]
    preds = [np.zeros(len(dd.grid))]
    for model in MODELS:
        for h in HORIZONS:
            p = load_pred(model, day, h)
            for a in ALPHA_GRID:
                labels.append({"model": model, "h": h, "alpha": a})
                preds.append(p)
    alphas = [lab["alpha"] for lab in labels]
    ep, _ = run_day(dd, np.vstack(preds), alphas, np.full(len(labels), GAMMA), par["sigma"], par["k"],
                    T=T_EPISODE, q_max=Q_MAX)
    return episode_rows(ep, labels, day, {})


def stage_select():
    with ProcessPoolExecutor(4) as ex:
        rows = [r for part in ex.map(_select_one, VAL_DAYS) for r in part]
    df = add_net(pd.DataFrame(rows))
    g = df.groupby(["model", "h", "alpha"])
    tab = g.agg(episodes=("pnl_net", "size"), pnl_net=("pnl_net", "mean"), pnl_gross=("pnl_gross", "mean"),
                fills=("n_fills", "mean"), rms_q=("mean_q2", lambda x: float(np.sqrt(x.mean())))).reset_index()
    tab["pnl_net_se"] = g.pnl_net.sem().to_numpy()
    tab.to_csv(RESULTS / "f5_selection.csv", index=False, float_format="%.6g")
    cand = tab[tab.model != "none"]
    best = cand.loc[cand.pnl_net.idxmax()]
    base = tab[tab.model == "none"].iloc[0]
    sel = {"selected_on": f"{VAL_DAYS[0]} ~ {VAL_DAYS[-1]}",
           "criterion": f"mean net PnL per episode (maker fee {MAKER_FEE_BPS:g} bps)",
           "gamma": GAMMA, "model": best.model, "h": int(best.h), "alpha": float(best.alpha)}
    (RESULTS / "f5_selected.json").write_text(json.dumps(sel, indent=2))

    print(f"验证段，每小时 episode 的平均值（{int(base.episodes)} 个 episode）。PnL 单位 bps × 单位。\n")
    print(f"基准 α = 0：扣费后 {base.pnl_net:+.1f} ± {base.pnl_net_se:.1f}，扣费前 {base.pnl_gross:+.1f}，"
          f"每小时成交 {base.fills:.0f} 笔，库存均方根 {base.rms_q:.2f}\n")
    print("扣 maker 费后的平均 PnL（行：模型和 h；列：α）")
    piv = cand.pivot_table(index=["model", "h"], columns="alpha", values="pnl_net")
    print(piv.round(1).to_string())
    print("\n扣费前的平均 PnL")
    print(cand.pivot_table(index=["model", "h"], columns="alpha", values="pnl_gross").round(1).to_string())
    print("\n每小时成交笔数")
    print(cand.pivot_table(index=["model", "h"], columns="alpha", values="fills").round(0).to_string())
    print(f"\n选中：模型 = {sel['model']}，h = {sel['h']}s，α = {sel['alpha']:g}")


# ------------------------------------------------------------ test

def _test_one(args):
    day, sel = args
    segment = "test" if day in TEST_DAYS else "val"
    dd, trades = load_day(day)
    par = prev_day_params(day)
    p = load_pred(sel["model"], day, sel["h"])
    zeros = np.zeros(len(dd.grid))
    tr_ticks = to_ticks(trades["px"])
    book_ts, book_mid = load_mid_ticks(day)

    runs = [("main", "touch", GAMMA, [0.0, *ALPHA_GRID]),
            ("through", "through", GAMMA, [0.0, sel["alpha"]])]
    runs += [(f"gamma={g:g}", "touch", g, [0.0, sel["alpha"]]) for g in ROBUST_GAMMAS]
    ep_rows, mo_rows = [], []
    for variant, rule, gamma, alphas in runs:
        P = np.vstack([zeros if a == 0 else p for a in alphas])
        ep, fills = run_day(dd, P, alphas, np.full(len(alphas), gamma), par["sigma"], par["k"], T=T_EPISODE,
                            q_max=Q_MAX, fill_rule=rule, record_fills=True)
        labels = [{"alpha": a} for a in alphas]
        ep_rows += episode_rows(ep, labels, day, {"segment": segment, "variant": variant})
        # 只统计"正常 episode"里的成交
        good_ep = set(ep["episode"][ep["n_ok"] >= MIN_OK].tolist())
        keep = np.isin(fills["win"] // T_EPISODE, list(good_ep))
        fills = {k: v[keep] for k, v in fills.items()}
        tau = fill_times(fills, dd.grid, trades["ts"], tr_ticks, trades["side"], fill_rule=rule)
        mo = markouts(tau, fills["px_ticks"] * TICK, fills["side"], book_ts, book_mid)
        # 成交那一刻相对"报价时的中间价"赚到的价差（bps）
        edge = fills["side"] * (dd.mid[fills["win"]] - fills["px_ticks"] * TICK) / (fills["px_ticks"] * TICK) * 1e4
        for c, a in enumerate(alphas):
            m = fills["cfg"] == c
            row = {"date": day.isoformat(), "segment": segment, "variant": variant, "alpha": a,
                   "n_fills": int(m.sum()), "edge_sum": float(edge[m].sum()),
                   "n_buys": int((fills["side"][m] > 0).sum())}
            for j, h in enumerate(MARKOUT_HORIZONS):
                x = mo[m, j]
                row[f"sum_{h:g}"] = float(np.nansum(x))
                row[f"cnt_{h:g}"] = int(np.isfinite(x).sum())
            mo_rows.append(row)
    return ep_rows, mo_rows


def boot_markout(mo: pd.DataFrame, a_sel: float, h: float):
    """按天自助法：mean markout(α*) − mean markout(α=0)。"""
    a = mo[mo.alpha == a_sel].sort_values("date")
    b = mo[mo.alpha == 0].sort_values("date")
    return bootstrap_diff_of_means(a[f"sum_{h:g}"], a[f"cnt_{h:g}"], b[f"sum_{h:g}"], b[f"cnt_{h:g}"])


def boot_arm(mo: pd.DataFrame, alpha: float, h: float):
    a = mo[mo.alpha == alpha]
    s, c = a[f"sum_{h:g}"].to_numpy(), a[f"cnt_{h:g}"].to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(s), size=(10_000, len(s)))
    boot = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(s.sum() / c.sum()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def paired_pnl(ep: pd.DataFrame, a_sel: float, col: str):
    """同一个 episode 上 α* 减 α=0 的 PnL 之差，按天分块。"""
    w = ep.pivot_table(index=["date", "episode"], columns="alpha", values=col)
    d = (w[a_sel] - w[0.0]).dropna()
    return bootstrap_mean_ci([g.to_numpy() for _, g in d.groupby(level="date")])


def report(ep_all: pd.DataFrame, mo_all: pd.DataFrame, sel: dict) -> dict:
    a_sel = sel["alpha"]
    summary = {"selected": sel, "maker_fee_bps": MAKER_FEE_BPS}
    names = {"val": "验证段 2023-11-08 ~ 11-21", "test": "测试段 2024-03-01 ~ 03-14"}
    for seg in ("val", "test"):
        ep = add_net(ep_all[(ep_all.segment == seg) & (ep_all.variant == "main")])
        mo = mo_all[(mo_all.segment == seg) & (mo_all.variant == "main")]
        n_ep = ep[ep.alpha == 0].shape[0]
        print(f"\n## {names[seg]}：{ep.date.nunique()} 天，{n_ep} 个 1 小时 episode\n")
        print(f"| 指标 | α = 0（原 A-S） | α = {a_sel:g}（{sel['model']}，h = {sel['h']}s） | 差值（95% 区间，按天自助法） |")
        print("|---|---|---|---|")
        seg_sum = {}
        for h in (1.0, 10.0, 60.0):
            m0, ms = boot_arm(mo, 0.0, h), boot_arm(mo, a_sel, h)
            d = boot_markout(mo, a_sel, h)
            seg_sum[f"markout_{h:g}s"] = {"base": m0[0], "signal": ms[0], "diff": d[0], "ci": [d[1], d[2]]}
            print(f"| 成交后 {h:g}s 的 markout（bps/笔） | {m0[0]:+.3f} | {ms[0]:+.3f} | {d[0]:+.3f}（{d[1]:+.3f} ~ {d[2]:+.3f}） |")
        for col, label in (("pnl_gross", "扣费前 PnL（bps × 单位 / 小时）"),
                           ("pnl_net", f"扣 maker 费 {MAKER_FEE_BPS:g} bps 后 PnL"),
                           ("n_fills", "成交笔数 / 小时")):
            b, s = ep[ep.alpha == 0][col], ep[ep.alpha == a_sel][col]
            d = paired_pnl(ep, a_sel, col)
            seg_sum[col] = {"base": float(b.mean()), "signal": float(s.mean()), "diff": d[0], "ci": [d[1], d[2]],
                            "base_se": float(b.sem()), "signal_se": float(s.sem())}
            print(f"| {label} | {b.mean():+.1f} ± {b.sem():.1f} | {s.mean():+.1f} ± {s.sem():.1f} | "
                  f"{d[0]:+.1f}（{d[1]:+.1f} ~ {d[2]:+.1f}） |")
        for alpha, key in ((0.0, "base"), (a_sel, "signal")):
            e = ep[ep.alpha == alpha]
            seg_sum.setdefault("rms_q", {})[key] = float(np.sqrt(e.mean_q2.mean()))
            seg_sum.setdefault("abs_q_end", {})[key] = float(e.q_end.abs().mean())
            seg_sum.setdefault("pnl_std", {})[key] = float(e.pnl_gross.std())
            m = mo[mo.alpha == alpha]
            seg_sum.setdefault("edge_at_fill", {})[key] = float(m.edge_sum.sum() / m.n_fills.sum())
        print(f"| 库存均方根（单位） | {seg_sum['rms_q']['base']:.2f} | {seg_sum['rms_q']['signal']:.2f} | |")
        print(f"| episode 结束时 \\|q\\| 的均值 | {seg_sum['abs_q_end']['base']:.2f} | {seg_sum['abs_q_end']['signal']:.2f} | |")
        print(f"| 每小时 PnL 的标准差（扣费前） | {seg_sum['pnl_std']['base']:.0f} | {seg_sum['pnl_std']['signal']:.0f} | |")
        print(f"| 成交价相对报价时中间价的距离（bps/笔） | {seg_sum['edge_at_fill']['base']:.3f} | {seg_sum['edge_at_fill']['signal']:.3f} | |")
        summary[seg] = seg_sum

    # ---- 稳健性（测试段）
    print("\n## 稳健性检查（测试段）\n")
    print("| 设定 | α | 成交/小时 | 10s markout（bps/笔） | 扣费前 PnL | 扣费后 PnL | 库存均方根 |")
    print("|---|---|---|---|---|---|---|")
    rob = []
    for variant in ["main", "through"] + [f"gamma={g:g}" for g in ROBUST_GAMMAS]:
        ep = add_net(ep_all[(ep_all.segment == "test") & (ep_all.variant == variant)])
        mo = mo_all[(mo_all.segment == "test") & (mo_all.variant == variant)]
        label = {"main": f"主设定（碰到即成交，γ = {GAMMA:g}）", "through": "成交规则改为'必须越过报价'"}.get(variant, variant.replace("gamma=", "γ = "))
        for alpha in sorted(ep.alpha.unique()):
            e, m = ep[ep.alpha == alpha], mo[mo.alpha == alpha]
            mk = m["sum_10"].sum() / m["cnt_10"].sum()
            rob.append({"variant": variant, "alpha": alpha, "fills": e.n_fills.mean(), "markout_10s": mk,
                        "pnl_gross": e.pnl_gross.mean(), "pnl_net": e.pnl_net.mean(),
                        "rms_q": float(np.sqrt(e.mean_q2.mean()))})
            mark = "（选定）" if (alpha == a_sel) else ("（基准）" if alpha == 0 else "（未选，仅展示）")
            print(f"| {label} | {alpha:g}{mark} | {e.n_fills.mean():.0f} | {mk:+.3f} | {e.pnl_gross.mean():+.1f} | "
                  f"{e.pnl_net.mean():+.1f} | {np.sqrt(e.mean_q2.mean()):.2f} |")
    pd.DataFrame(rob).to_csv(RESULTS / "f5_robustness.csv", index=False, float_format="%.6g")

    print(f"\nα = {a_sel:g} 减 α = 0 的差值（测试段，95% 区间，按天自助法）\n")
    print("| 设定 | 10s markout（bps/笔） | 扣费前 PnL / 小时 | 扣费后 PnL / 小时 | 成交笔数 / 小时 |")
    print("|---|---|---|---|---|")
    diffs = []
    for variant in ["main", "through"] + [f"gamma={g:g}" for g in ROBUST_GAMMAS]:
        ep = add_net(ep_all[(ep_all.segment == "test") & (ep_all.variant == variant)])
        mo = mo_all[(mo_all.segment == "test") & (mo_all.variant == variant)]
        mk = boot_markout(mo, a_sel, 10.0)
        cells = {col: paired_pnl(ep, a_sel, col) for col in ("pnl_gross", "pnl_net", "n_fills")}
        diffs.append({"variant": variant, "markout_10s": mk[0], "markout_10s_lo": mk[1], "markout_10s_hi": mk[2],
                      **{f"{c}{suf}": v[i] for c, v in cells.items() for i, suf in enumerate(("", "_lo", "_hi"))}})
        label = {"main": "主设定", "through": "必须越过报价才成交"}.get(variant, variant.replace("gamma=", "γ = "))
        g, n, f = cells["pnl_gross"], cells["pnl_net"], cells["n_fills"]
        print(f"| {label} | {mk[0]:+.3f}（{mk[1]:+.3f} ~ {mk[2]:+.3f}） | {g[0]:+.1f}（{g[1]:+.1f} ~ {g[2]:+.1f}） | "
              f"{n[0]:+.1f}（{n[1]:+.1f} ~ {n[2]:+.1f}） | {f[0]:+.1f}（{f[1]:+.1f} ~ {f[2]:+.1f}） |")
    pd.DataFrame(diffs).to_csv(RESULTS / "f5_robustness_diffs.csv", index=False, float_format="%.6g")
    summary["robustness_diffs_test"] = diffs
    return summary


def markout_figure(mo_all: pd.DataFrame, sel: dict):
    a_sel = sel["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    mo = mo_all[(mo_all.segment == "test") & (mo_all.variant == "main")]
    # h = 0 不画：那一刻取到的往往还是成交之前的最后一条报价（盘口更新比成交晚几毫秒），没有信息量
    hs = MARKOUT_HORIZONS[MARKOUT_HORIZONS > 0]
    ticks = [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60]
    ax = axes[0]
    for alpha, color, label in ((0.0, "tab:gray", r"$\alpha = 0$ (plain Avellaneda–Stoikov)"),
                                (a_sel, "tab:blue", rf"$\alpha = {a_sel:g}$ (quotes skewed by the {sel['h']}s forecast)")):
        arm = np.array([boot_arm(mo, alpha, h) for h in hs])
        ax.plot(hs, arm[:, 0], "o-", ms=3.5, color=color, label=label)
        ax.fill_between(hs, arm[:, 1], arm[:, 2], color=color, alpha=0.18, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xscale="log", xlabel="seconds after the fill (log scale)", ylabel="mean markout per fill (bps)",
           title="Markout after a fill, test days 2024-03-01 to 03-14")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3, lw=0.3)
    ax = axes[1]
    d = np.array([boot_markout(mo, a_sel, h) for h in hs])
    ax.plot(hs, d[:, 0], "o-", ms=3.5, color="tab:green")
    ax.fill_between(hs, d[:, 1], d[:, 2], color="tab:green", alpha=0.2, lw=0, label="95% CI, block bootstrap by day")
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xscale="log", xlabel="seconds after the fill (log scale)", ylabel="markout improvement per fill (bps)",
           title=rf"Difference: $\alpha = {a_sel:g}$ minus $\alpha = 0$")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, lw=0.3)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "f5_markout_curve.png", dpi=130)


def stage_test():
    sel = json.loads((RESULTS / "f5_selected.json").read_text())
    days = VAL_DAYS + TEST_DAYS
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(_test_one, [(d, sel) for d in days]))
    ep_all = pd.DataFrame([r for p in parts for r in p[0]])
    mo_all = pd.DataFrame([r for p in parts for r in p[1]])
    ep_all.to_csv(RESULTS / "f5_episodes.csv", index=False, float_format="%.6g")
    mo_all.to_csv(RESULTS / "f5_markout_daily.csv", index=False, float_format="%.8g")
    stage_report()


def stage_report():
    """只根据已保存的回放结果重新出表和图（不重新回放）。"""
    sel = json.loads((RESULTS / "f5_selected.json").read_text())
    ep_all = pd.read_csv(RESULTS / "f5_episodes.csv")
    mo_all = pd.read_csv(RESULTS / "f5_markout_daily.csv")
    summary = report(ep_all, mo_all, sel)
    (RESULTS / "f5_summary.json").write_text(json.dumps(summary, indent=2))
    markout_figure(mo_all, sel)
    excluded = ep_all[(ep_all.variant == "main") & (ep_all.alpha == 0) & (ep_all.n_ok < MIN_OK)]
    print(f"\n因数据中断被排除的 episode：{len(excluded)} 个 "
          f"（{', '.join(f'{r.date} 第 {r.episode} 小时' for r in excluded.itertuples())}）")
    print("saved results/f5_*.csv, results/f5_summary.json, figures/f5_markout_curve.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calibrate", "select", "test", "report"])
    {"calibrate": stage_calibrate, "select": stage_select, "test": stage_test,
     "report": stage_report}[ap.parse_args().stage]()
