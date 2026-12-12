"""F3：基准模型，按天滚动（walk-forward）评估。

模型（对每个 h ∈ {1, 10, 60} 秒分别训练）：
    zero   永远预测 0
    ofi    只用过去 1/5/30 秒的 OFI 做线性回归（OLS）
    ridge  用全部 18 个特征的 Ridge 回归

流程分两步，第二步不会反过来影响第一步：
  A. 选超参数——只用验证段（2023-11）。对训练窗口长度 k ∈ {1,3,5,7} 天和 Ridge 惩罚 λ，
     在 11-08 ~ 11-21 这 14 天上做 walk-forward，每个 h 选平均样本外 R² 最高的 (k, λ)。
     结果写进 results/f3_selected.json。
  B. 用选定的配置在验证段和测试段（2024-03 的 14 天）上各跑一遍 walk-forward，输出每天的指标。
     另外跑一个"冻结"版本：只用 2023-11 最后 k 天训练一次，直接用在整个 2024-03 上，
     用来看三个多月不更新模型时信号还剩多少。

运行（约 3 分钟）：
    .venv/bin/python experiments/f3_baselines.py              # 全部
    .venv/bin/python experiments/f3_baselines.py --val-only   # 只看验证段（开发时用，不碰测试段）
输出：results/f3_selection.csv、f3_selected.json、f3_daily_metrics.csv、f3_summary.csv，
      以及 data/preds/ridge/ 下每天的预测（F5 要用）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.config import ALL_DAYS, HORIZONS, RESULTS, ROOT as _ROOT, TEST_DAYS, TRAIN_DAYS  # noqa: E402
from ofml.evaluate import daily_metrics, mean_se  # noqa: E402
from ofml.features import feature_names  # noqa: E402
from ofml.models import RidgeModel, ZeroModel  # noqa: E402
from ofml.walkforward import load_tables, stack, walk_forward  # noqa: E402

K_GRID = (1, 3, 5, 7)
LAM_GRID = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
VAL_DAYS = TRAIN_DAYS[max(K_GRID):]            # 11-08 ~ 11-21：每个 k 都有足够的历史，可以公平比较
OFI_COLS = ["ofi_1", "ofi_5", "ofi_30"]
ALL_COLS = feature_names()
PREDS = _ROOT / "data" / "preds"


def select(tables) -> "tuple[pd.DataFrame, dict]":
    rows = []
    for k in K_GRID:
        for lam in LAM_GRID:
            m, _ = walk_forward(tables, k, lambda h: RidgeModel(lam=lam), ALL_COLS, test_days=VAL_DAYS)
            for h, g in m.groupby("h"):
                r2, se = mean_se(g.r2)
                rows.append({"h": h, "k": k, "lam": lam, "r2_mean": r2, "r2_se": se, "ic_mean": g.ic.mean()})
    sel = pd.DataFrame(rows)
    best = {}
    for h, g in sel.groupby("h"):
        b = g.loc[g.r2_mean.idxmax()]
        best[int(h)] = {"k": int(b.k), "lam": float(b.lam)}
    return sel, best


def summarize(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (seg, h, model), g in daily.groupby(["segment", "h", "model"], sort=False):
        r2, r2_se = mean_se(g.r2)
        acc, acc_se = mean_se(g.acc)
        ic, ic_se = mean_se(g.ic)
        rows.append({"segment": seg, "h": h, "model": model, "days": len(g), "r2_mean": r2, "r2_se": r2_se,
                     "r2_pooled": 1 - g.sse.sum() / g.ss0.sum(), "acc_mean": acc, "acc_se": acc_se,
                     "ic_mean": ic, "ic_se": ic_se, "days_r2_positive": int((g.r2 > 0).sum())})
    return pd.DataFrame(rows)


def fmt(mean, se, scale=1.0, digits=2):
    if not np.isfinite(mean):
        return "—"
    return f"{mean * scale:.{digits}f} ± {se * scale:.{digits}f}"


def print_summary(summary: pd.DataFrame, models):
    names = {"val": "验证段 2023-11-08 ~ 11-21", "test": "测试段 2024-03-01 ~ 03-14"}
    for seg in ("val", "test"):
        print(f"\n### {names[seg]}（每天一个值，均值 ± 标准误）\n")
        print("| h | 模型 | 样本外 R²（%） | 合并 R²（%） | 方向准确率（%） | IC | R² > 0 的天数 |")
        print("|---|---|---|---|---|---|---|")
        for h in HORIZONS:
            for model in models:
                s = summary[(summary.segment == seg) & (summary.h == h) & (summary.model == model)]
                if s.empty:
                    continue
                s = s.iloc[0]
                print(f"| {h}s | {model} | {fmt(s.r2_mean, s.r2_se, 100)} | {s.r2_pooled * 100:.2f} | "
                      f"{fmt(s.acc_mean, s.acc_se, 100, 1)} | {fmt(s.ic_mean, s.ic_se, 1, 3)} | "
                      f"{s.days_r2_positive}/{s.days} |")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-only", action="store_true", help="只在验证段上评估，不读取测试段的任何结果")
    a = ap.parse_args(argv)
    tables = load_tables(TRAIN_DAYS if a.val_only else ALL_DAYS)

    # ---------------- A. 只用验证段选超参数
    sel, best = select(tables)
    RESULTS.mkdir(exist_ok=True)
    sel.to_csv(RESULTS / "f3_selection.csv", index=False, float_format="%.6g")
    (RESULTS / "f3_selected.json").write_text(json.dumps(
        {"selected_on": f"{VAL_DAYS[0]} ~ {VAL_DAYS[-1]}", "criterion": "mean daily out-of-sample R2 of ridge",
         "by_horizon": best}, indent=2))
    print("## A. 超参数选择（只用验证段）\n")
    print("Ridge 的平均样本外 R²（%），行是训练窗口 k（天），列是 λ：")
    for h in HORIZONS:
        piv = sel[sel.h == h].pivot(index="k", columns="lam", values="r2_mean") * 100
        print(f"\nh = {h}s（选中 k = {best[h]['k']}，λ = {best[h]['lam']:g}）")
        print(piv.round(3).to_string())

    # ---------------- B. 用选定配置评估
    eval_days = VAL_DAYS if a.val_only else VAL_DAYS + TEST_DAYS
    daily, preds = [], {d: {} for d in eval_days}
    for h in HORIZONS:
        k, lam = best[h]["k"], best[h]["lam"]
        for name, make, cols in (("zero", lambda _: ZeroModel(), ALL_COLS),
                                 ("ofi", lambda _: RidgeModel(lam=0.0), OFI_COLS),
                                 ("ridge", lambda _: RidgeModel(lam=lam), ALL_COLS)):
            m, p = walk_forward(tables, k, make, cols, test_days=eval_days, horizons=(h,),
                                keep_predictions=(name == "ridge"))
            m["model"] = name
            daily.append(m)
            for d in p:
                preds[d][h] = p[d][h]
        if a.val_only:
            continue
        # 冻结版本：只用 2023-11 最后 k 天训练一次，用在整个测试段
        train = TRAIN_DAYS[-k:]
        X, y = stack(tables, train, ALL_COLS, f"r_{h}")
        frozen = RidgeModel(lam=lam).fit(X, y)
        for d in TEST_DAYS:
            t = tables[d]
            v = t.valid.to_numpy()
            m = daily_metrics(t.loc[v, f"r_{h}"].to_numpy(np.float64), frozen.predict(t.loc[v, ALL_COLS].to_numpy()))
            m.update(date=d.isoformat(), segment="test", h=h, k=k, train_first=train[0].isoformat(),
                     train_last=train[-1].isoformat(), model="ridge_frozen")
            daily.append(pd.DataFrame([m]))
    daily = pd.concat(daily, ignore_index=True)
    summary = summarize(daily)
    if a.val_only:
        print("\n## B. 评估（只有验证段）")
        print_summary(summary, ["zero", "ofi", "ridge"])
        return
    daily.to_csv(RESULTS / "f3_daily_metrics.csv", index=False, float_format="%.6g")
    summary.to_csv(RESULTS / "f3_summary.csv", index=False, float_format="%.6g")

    out_dir = PREDS / "ridge"
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in eval_days:
        pd.DataFrame({"ts": tables[d].ts.to_numpy(), **{f"p_{h}": preds[d][h] for h in HORIZONS}}).to_parquet(
            out_dir / f"{d.isoformat()}.parquet", index=False)

    print("\n## B. 评估")
    print_summary(summary, ["zero", "ofi", "ridge", "ridge_frozen"])
    print(f"\n目标里恰好为 0 的比例（测试段）："
          + "，".join(f"h={h}s {daily[(daily.segment == 'test') & (daily.h == h) & (daily.model == 'zero')].frac_zero.mean():.1%}"
                     for h in HORIZONS))
    print(f"\nsaved {RESULTS / 'f3_daily_metrics.csv'} 等")


if __name__ == "__main__":
    main()
