"""把一天的报价和成交变成一张"格点表"：每个格点一行，含特征、目标和有效标记。

格点：t_j = 当天 00:00:00 UTC + j·Δ，j = 1 … 86400/Δ，默认 Δ = 1s。
选 1s 而不是 100ms 的原因：F5 的做市回放每 1 秒重新报价一次，信号只在这些时刻用得上；
h = 1s 的目标在 1s 格点上互不重叠；每天 86,400 个样本对线性模型和 LightGBM 都足够。
特征本身是在逐条数据上算的（见 features.py），格点只决定在哪些时刻取样。

有效标记 valid：
- 所有特征和所有目标都有值（一天开头 30 秒和结尾 60 秒因此无效，不跨日拼接）；
- [t − 30s, t + 60s] 内没有超过 MAX_QUOTE_GAP_MS 的报价中断。
所有步长 h 共用同一个 valid，这样不同 h 的结果是在同一批样本上比较的。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import DAY_MS, HORIZONS, WINDOWS, day_start_ms
from .features import build_features, feature_names
from .targets import build_targets

MAX_QUOTE_GAP_MS = 10_000      # 正常情况下最长的报价间隔约 4.7 秒（质量报告），超过 10 秒视为数据中断


def gap_free(book_ts: np.ndarray, grid_ms: np.ndarray, lookback_ms: int, lookahead_ms: int,
             max_gap_ms: int = MAX_QUOTE_GAP_MS) -> np.ndarray:
    """对每个格点 t，[t − lookback, t + lookahead] 是否不与任何报价中断区间相交。

    中断区间 = 相邻两条报价之间超过 max_gap_ms 的那段开区间 (ts[i], ts[i+1])。
    """
    gap = np.flatnonzero(np.diff(book_ts) > max_gap_ms)
    ok = np.ones(len(grid_ms), dtype=bool)
    for i in gap:
        g0, g1 = book_ts[i], book_ts[i + 1]
        ok &= ~((grid_ms + lookahead_ms > g0) & (grid_ms - lookback_ms < g1))
    return ok


def build_day_table(book: dict, trades: dict, day: dt.date, dt_ms: int = 1000,
                    windows=WINDOWS, horizons=HORIZONS) -> pd.DataFrame:
    if DAY_MS % dt_ms:
        raise ValueError("一天必须是格点步长的整数倍")
    t0 = day_start_ms(day)
    grid = t0 + dt_ms * np.arange(1, DAY_MS // dt_ms + 1, dtype=np.int64)
    f = build_features(book, trades, grid, windows)
    y = build_targets(f["mid"], dt_ms, horizons)

    names = feature_names(windows)
    cols = {"ts": grid, "mid": f["mid"], "bid_px": f["bid_px"], "ask_px": f["ask_px"],
            "quote_age_ms": f["quote_age_ms"]}
    cols.update({n: f[n].astype(np.float32) for n in names})
    cols.update({k: v.astype(np.float32) for k, v in y.items()})
    df = pd.DataFrame(cols)
    finite = np.isfinite(df[names + list(y)].to_numpy()).all(axis=1)
    df["valid"] = finite & gap_free(book["ts"], grid, int(max(windows) * 1000), int(max(horizons) * 1000))
    return df
