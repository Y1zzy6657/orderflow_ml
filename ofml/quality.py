"""数据质量指标。输入是按文件原始顺序排列的 numpy 数组，输出是一个 dict（质量报告的一行）。"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .config import DAY_MS, day_start_ms


def _iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _gaps(ts_sorted: np.ndarray, day: dt.date, threshold_ms: int) -> dict:
    """相邻两行的最长间隔（把当天 00:00 和 24:00 也算作端点，所以开头/结尾缺数据也会被算进去）。"""
    t0 = day_start_ms(day)
    edges = np.concatenate(([t0], ts_sorted, [t0 + DAY_MS]))
    gap = np.diff(edges)
    i = int(gap.argmax())
    return {"max_gap_ms": int(gap[i]), "max_gap_at": _iso(int(edges[i])),
            f"n_gaps_gt_{threshold_ms // 1000}s": int((gap > threshold_ms).sum())}


def book_quality(day: dt.date, ts, update_id, bid_px, bid_qty, ask_px, ask_qty) -> dict:
    t0 = day_start_ms(day)
    d_id, d_ts = np.diff(update_id), np.diff(ts)
    out = {
        "date": day.isoformat(), "kind": "book", "n_rows": int(len(ts)),
        "first_ts": _iso(int(ts.min())), "last_ts": _iso(int(ts.max())),
        "n_outside_day": int(((ts < t0) | (ts >= t0 + DAY_MS)).sum()),
        "id_strictly_increasing": bool((d_id > 0).all()),      # update_id 在文件顺序下严格递增
        "n_id_not_increasing": int((d_id <= 0).sum()),
        "ts_nondecreasing": bool((d_ts >= 0).all()),           # 时间戳在文件顺序下不减
        "n_ts_decreasing": int((d_ts < 0).sum()),
        "n_bid_ge_ask": int((bid_px >= ask_px).sum()),
        "n_nonpositive": int(((bid_px <= 0) | (ask_px <= 0) | (bid_qty <= 0) | (ask_qty <= 0)).sum()),
        "median_spread_bps": float(np.median((ask_px - bid_px) / ((ask_px + bid_px) / 2)) * 1e4),
    }
    out.update(_gaps(np.sort(ts), day, 1000))
    return out


def trades_quality(day: dt.date, ts, agg_id, px, qty, side) -> dict:
    t0 = day_start_ms(day)
    d_id, d_ts = np.diff(agg_id), np.diff(ts)
    out = {
        "date": day.isoformat(), "kind": "trades", "n_rows": int(len(ts)),
        "first_ts": _iso(int(ts.min())), "last_ts": _iso(int(ts.max())),
        "n_outside_day": int(((ts < t0) | (ts >= t0 + DAY_MS)).sum()),
        "id_strictly_increasing": bool((d_id > 0).all()),
        "n_id_not_increasing": int((d_id <= 0).sum()),
        "id_contiguous": bool((d_id == 1).all()),              # agg_trade_id 每次加 1，说明中间没有丢成交
        "n_id_missing": int((d_id[d_id > 1] - 1).sum()),
        "ts_nondecreasing": bool((d_ts >= 0).all()),
        "n_ts_decreasing": int((d_ts < 0).sum()),
        "n_nonpositive": int(((px <= 0) | (qty <= 0)).sum()),
        "buy_frac": float((side > 0).mean()),
    }
    out.update(_gaps(np.sort(ts), day, 1000))
    return out


def side_consistency(book_ts, bid_px, ask_px, tr_ts, tr_px, tr_side) -> float:
    """检查两张表的时钟和 side 的定义是否对得上：主动买应该成交在卖一价或更高，主动卖在买一价或更低。

    报价取成交时间戳之前（严格早于）的最后一条；返回满足条件的成交占比。book_ts 必须已排序。
    side 如果定义反了，这个比例会接近 0。
    """
    i = np.searchsorted(book_ts, tr_ts, side="left") - 1
    ok = i >= 0
    i = np.where(ok, i, 0)
    good = np.where(tr_side > 0, tr_px >= ask_px[i] - 1e-9, tr_px <= bid_px[i] + 1e-9)
    return float(good[ok].mean())
