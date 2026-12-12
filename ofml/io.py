"""读取每日 parquet，并做最少量的清洗。清洗规则都来自 F1 的质量报告（results/data_quality.csv）：

1. 报价按 update_id 排序。35 天里有 1 天（2023-11-21）的原始文件是两段数据交错写入的，
   按 update_id 排序后时间戳完全不减、没有重复的 id；其余 34 天本来就有序，排序不改变任何东西。
2. bid ≥ ask 的行丢弃。实际数据里一行也没有，保留这条规则是为了让下游可以放心假设 bid < ask。
3. 成交本来就按 agg_trade_id 连续递增，不做处理，只检查。

报价中断（最长的一次在 2024-03-08，约 66 分钟）不在这里处理，由 dataset.py 把受影响的格点标成无效。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow.parquet as pq

from .config import book_path, trades_path

BOOK_COLS = ("ts", "bid_px", "bid_qty", "ask_px", "ask_qty")
TRADE_COLS = ("ts", "px", "qty", "side")


def clean_book(ts, update_id, bid_px, bid_qty, ask_px, ask_qty) -> "dict[str, np.ndarray]":
    cols = {"ts": ts, "bid_px": bid_px, "bid_qty": bid_qty, "ask_px": ask_px, "ask_qty": ask_qty}
    if len(update_id) > 1 and not (np.diff(update_id) > 0).all():
        order = np.argsort(update_id, kind="stable")
        cols = {k: v[order] for k, v in cols.items()}
    keep = cols["bid_px"] < cols["ask_px"]
    if not keep.all():
        cols = {k: v[keep] for k, v in cols.items()}
    if len(cols["ts"]) > 1 and not (np.diff(cols["ts"]) >= 0).all():
        raise ValueError("按 update_id 排序后时间戳仍然有倒退，数据有问题")
    return cols


def load_book(day: dt.date) -> "dict[str, np.ndarray]":
    """一天的一档报价：ts, bid_px, bid_qty, ask_px, ask_qty，按时间排好，保证 bid < ask。"""
    t = pq.read_table(book_path(day), columns=["update_id", *BOOK_COLS])
    return clean_book(t["ts"].to_numpy(), t["update_id"].to_numpy(),
                      *(t[c].to_numpy() for c in BOOK_COLS[1:]))


def load_trades(day: dt.date) -> "dict[str, np.ndarray]":
    """一天的逐笔成交：ts, px, qty, side（+1 主动买，-1 主动卖），按时间排好。"""
    t = pq.read_table(trades_path(day), columns=list(TRADE_COLS))
    out = {c: t[c].to_numpy() for c in TRADE_COLS}
    if len(out["ts"]) > 1 and not (np.diff(out["ts"]) >= 0).all():
        raise ValueError(f"{day} 的成交时间戳有倒退")
    return out


def load_mid_ticks(day: dt.date) -> "tuple[np.ndarray, np.ndarray]":
    """一天的逐条中间价 (ts, mid)，按时间排好。只读需要的列，比 load_book 省一半内存；算 markout 用。"""
    t = pq.read_table(book_path(day), columns=["update_id", "ts", "bid_px", "ask_px"])
    uid, ts = t["update_id"].to_numpy(), t["ts"].to_numpy()
    mid = (t["bid_px"].to_numpy() + t["ask_px"].to_numpy()) / 2
    if not (np.diff(uid) > 0).all():
        order = np.argsort(uid, kind="stable")
        ts, mid = ts[order], mid[order]
    return ts, mid
