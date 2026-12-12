"""ofml/quality.py 的单元测试：用手工构造的小数组，检查每个指标确实能抓到对应的问题。"""
import datetime as dt

import numpy as np

from ofml.config import DAY_MS, day_start_ms
from ofml.quality import book_quality, side_consistency, trades_quality

DAY = dt.date(2023, 11, 1)
T0 = day_start_ms(DAY)


def book(ts, ids=None, bid=None, ask=None, bq=None, aq=None):
    n = len(ts)
    return dict(ts=np.asarray(ts, dtype=np.int64),
                update_id=np.arange(n, dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64),
                bid_px=np.full(n, 100.0) if bid is None else np.asarray(bid, dtype=float),
                bid_qty=np.ones(n) if bq is None else np.asarray(bq, dtype=float),
                ask_px=np.full(n, 100.1) if ask is None else np.asarray(ask, dtype=float),
                ask_qty=np.ones(n) if aq is None else np.asarray(aq, dtype=float))


def test_day_start_ms():
    assert T0 == 1698796800000          # 2023-11-01 00:00:00 UTC


def test_clean_book_day():
    ts = T0 + np.arange(0, DAY_MS, 500)
    q = book_quality(DAY, **book(ts))
    assert q["n_rows"] == len(ts)
    assert q["id_strictly_increasing"] and q["ts_nondecreasing"]
    assert q["n_bid_ge_ask"] == 0 and q["n_nonpositive"] == 0 and q["n_outside_day"] == 0
    assert q["max_gap_ms"] == 500 and q["n_gaps_gt_1s"] == 0
    assert abs(q["median_spread_bps"] - 0.1 / 100.05 * 1e4) < 1e-9


def test_book_problems_are_counted():
    ts = [T0 + 10, T0 + 20, T0 + 15, T0 + 30, T0 + DAY_MS + 5]      # 第 3 行时间倒退，最后一行跨到第二天
    q = book_quality(DAY, **book(ts, ids=[1, 2, 2, 5, 4],            # 一次重复、一次倒退
                                 bid=[100, 100.1, 100.2, 100, 100],  # 第 2 行 bid == ask，第 3 行 bid > ask
                                 bq=[1, 1, 1, 0, 1]))                # 第 4 行数量为 0
    assert not q["id_strictly_increasing"] and q["n_id_not_increasing"] == 2
    assert not q["ts_nondecreasing"] and q["n_ts_decreasing"] == 1
    assert q["n_bid_ge_ask"] == 2
    assert q["n_nonpositive"] == 1
    assert q["n_outside_day"] == 1


def test_gap_includes_day_edges():
    # 数据从 00:00:05 才开始、23:59:50 就结束：两头的缺口也要算
    ts = T0 + np.arange(5_000, DAY_MS - 10_000 + 1, 1_000)
    q = book_quality(DAY, **book(ts))
    assert q["max_gap_ms"] == 10_000
    assert q["max_gap_at"] == "2023-11-01 23:59:50.000"
    assert q["n_gaps_gt_1s"] == 2

    # 中间断 3 分钟：最后一条在 00:59:59，下一条在 01:02:59
    ts = np.concatenate([T0 + np.arange(0, 3_600_000, 1_000), T0 + np.arange(3_779_000, DAY_MS, 1_000)])
    q = book_quality(DAY, **book(ts))
    assert q["max_gap_ms"] == 180_000 and q["max_gap_at"] == "2023-11-01 00:59:59.000"


def test_trades_contiguity():
    ts = T0 + np.arange(5) * 100
    args = dict(ts=ts, px=np.full(5, 100.0), qty=np.ones(5), side=np.array([1, -1, 1, 1, -1], dtype=np.int8))
    q = trades_quality(DAY, agg_id=np.array([10, 11, 12, 13, 14]), **args)
    assert q["id_contiguous"] and q["n_id_missing"] == 0 and q["buy_frac"] == 0.6
    q = trades_quality(DAY, agg_id=np.array([10, 11, 14, 15, 16]), **args)      # 丢了 12、13
    assert not q["id_contiguous"] and q["n_id_missing"] == 2 and q["id_strictly_increasing"]


def test_side_consistency_detects_flipped_side():
    book_ts = np.array([0, 100, 200], dtype=np.int64)
    bid = np.array([100.0, 100.1, 100.2])
    ask = bid + 0.1
    tr_ts = np.array([50, 150, 250], dtype=np.int64)
    tr_px = np.array([100.1, 100.1, 100.3])            # 买在卖一、卖在买一、买在卖一
    side = np.array([1, -1, 1], dtype=np.int8)
    assert side_consistency(book_ts, bid, ask, tr_ts, tr_px, side) == 1.0
    assert side_consistency(book_ts, bid, ask, tr_ts, tr_px, -side) == 0.0


def test_side_consistency_uses_quote_strictly_before_trade():
    # 成交和它引起的报价更新时间戳相同：必须用之前那条报价，否则会拿成交之后的盘口去比
    book_ts = np.array([0, 100], dtype=np.int64)
    bid, ask = np.array([100.0, 100.1]), np.array([100.1, 100.2])
    assert side_consistency(book_ts, bid, ask, np.array([100]), np.array([100.1]), np.array([1], dtype=np.int8)) == 1.0
    # 报价之前的成交没有可比的盘口，不计入
    assert side_consistency(book_ts, bid, ask, np.array([0, 100]), np.array([1.0, 100.1]),
                            np.array([1, 1], dtype=np.int8)) == 1.0
