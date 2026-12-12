"""按天滚动（walk-forward）：用前 k 天训练，预测下一天；一天都不会用到它自己或之后的数据。

天的顺序是 ALL_DAYS（2023-11 的 21 天接着 2024-03 的 14 天）。所以 2024-03 最初几天的训练窗口里
有 2023-11 的数据——这相当于"隔了三个多月没有更新模型"，是对信号稳定性的一个偏严格的检验。
"""
from __future__ import annotations

import datetime as dt
from typing import Callable

import numpy as np
import pandas as pd

from .config import ALL_DAYS, HORIZONS, TEST_DAYS, features_path
from .evaluate import daily_metrics


def load_tables(days=ALL_DAYS) -> "dict[dt.date, pd.DataFrame]":
    return {d: pd.read_parquet(features_path(d)) for d in days}


def segment_of(day: dt.date) -> str:
    return "test" if day in TEST_DAYS else "val"


def training_days(day: dt.date, k: int, days=ALL_DAYS) -> "list[dt.date]":
    """day 之前的 k 天（按 days 的顺序）；不足 k 天时返回空列表。"""
    i = days.index(day)
    return list(days[i - k:i]) if i >= k else []


def stack(tables, days, cols, target=None):
    """把若干天的有效行叠在一起。"""
    X = np.concatenate([tables[d].loc[tables[d].valid, cols].to_numpy(np.float64) for d in days])
    if target is None:
        return X
    y = np.concatenate([tables[d].loc[tables[d].valid, target].to_numpy(np.float64) for d in days])
    return X, y


def walk_forward(tables, k: int, make_model: Callable[[int], object], cols: "list[str]",
                 test_days=None, horizons=HORIZONS, days=ALL_DAYS, keep_predictions: bool = False):
    """对每个测试日、每个 h：用前 k 天训练 make_model(h)，在当天的有效行上评估。

    返回 (metrics, preds)。metrics 是每 (date, h) 一行的 DataFrame；
    keep_predictions=True 时 preds[date][h] 是当天全部格点上的预测（特征缺失的格点为 NaN）。
    """
    if test_days is None:
        test_days = [d for d in days if training_days(d, k, days)]
    rows, preds = [], {}
    for day in test_days:
        train = training_days(day, k, days)
        if not train:
            raise ValueError(f"{day} 之前不足 {k} 天，无法训练")
        t = tables[day]
        v = t.valid.to_numpy()
        X_te = t.loc[v, cols].to_numpy(np.float64)
        X_tr = stack(tables, train, cols)
        if keep_predictions:
            X_all = t[cols].to_numpy(np.float64)
            finite = np.isfinite(X_all).all(axis=1)
            preds[day] = {}
        for h in horizons:
            y_tr = np.concatenate([tables[d].loc[tables[d].valid, f"r_{h}"].to_numpy(np.float64) for d in train])
            model = make_model(h).fit(X_tr, y_tr)
            y_te = t.loc[v, f"r_{h}"].to_numpy(np.float64)
            m = daily_metrics(y_te, model.predict(X_te))
            m.update(date=day.isoformat(), segment=segment_of(day), h=h, k=k,
                     train_first=train[0].isoformat(), train_last=train[-1].isoformat())
            rows.append(m)
            if keep_predictions:
                p = np.full(len(t), np.nan)
                p[finite] = model.predict(X_all[finite])
                preds[day][h] = p
    return pd.DataFrame(rows), preds
