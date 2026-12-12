"""ofml/io.py 的清洗和 ofml/dataset.py 的格点表（合成数据，不依赖真实数据）。"""
import datetime as dt

import numpy as np
import pytest

from ofml.config import DAY_MS, day_start_ms
from ofml.dataset import MAX_QUOTE_GAP_MS, build_day_table, gap_free
from ofml.features import feature_names
from ofml.io import clean_book

DAY = dt.date(2023, 11, 1)
T0 = day_start_ms(DAY)


def synthetic_day(seed=0, n_book=400_000, n_trades=60_000, hole=None):
    """一整天的合成数据。hole=(a_ms, b_ms) 时，把这段时间内的报价删掉，模拟数据中断。"""
    rng = np.random.default_rng(seed)
    ts = np.sort(T0 + rng.integers(0, DAY_MS, n_book))
    if hole:
        ts = ts[(ts <= T0 + hole[0]) | (ts >= T0 + hole[1])]
    n = len(ts)
    bid = np.round(30_000 + np.cumsum(rng.choice([-0.1, 0.0, 0.0, 0.1], n)), 1)
    book = {"ts": ts, "bid_px": bid, "ask_px": np.round(bid + 0.1, 1),
            "bid_qty": rng.exponential(3.0, n) + 0.001, "ask_qty": rng.exponential(3.0, n) + 0.001}
    trades = {"ts": np.sort(T0 + rng.integers(0, DAY_MS, n_trades)),
              "qty": rng.exponential(0.2, n_trades) + 0.001,
              "side": rng.choice(np.array([-1, 1], dtype=np.int8), n_trades)}
    return book, trades


# ------------------------------------------------------------ clean_book

def test_clean_book_sorts_interleaved_file_by_update_id():
    # 模拟 2023-11-21：文件里两段数据交错出现
    ids = np.array([5, 1, 6, 2, 7, 3, 4])
    ts = 1000 + ids * 10
    px = 100 + ids * 0.1
    out = clean_book(ts, ids, px, np.ones(7), px + 0.1, np.ones(7))
    assert list(out["ts"]) == sorted(ts)
    assert np.allclose(out["bid_px"], 100 + np.arange(1, 8) * 0.1)
    assert (out["bid_px"] < out["ask_px"]).all()


def test_clean_book_leaves_ordered_data_untouched():
    ids = np.arange(5)
    ts = np.array([10, 10, 11, 15, 15])
    bid = np.array([100.0, 100.1, 100.0, 100.2, 100.1])
    out = clean_book(ts, ids, bid, np.ones(5), bid + 0.1, np.ones(5))
    assert out["ts"] is ts and out["bid_px"] is bid          # 没有复制，原样返回


def test_clean_book_drops_crossed_rows():
    bid = np.array([100.0, 100.2, 100.0, 100.1])
    ask = np.array([100.1, 100.2, 100.1, 100.0])               # 第 2 行锁定、第 4 行倒挂
    out = clean_book(np.arange(4), np.arange(4), bid, np.ones(4), ask, np.ones(4))
    assert list(out["ts"]) == [0, 2]


def test_clean_book_raises_if_time_still_goes_backwards():
    with pytest.raises(ValueError):
        clean_book(np.array([10, 5]), np.array([1, 2]), np.array([1.0, 1.0]), np.ones(2),
                   np.array([1.1, 1.1]), np.ones(2))


# ------------------------------------------------------------ gap_free

def test_gap_free_masks_points_whose_window_touches_a_gap():
    book_ts = np.array([0, 1_000, 2_000, 100_000, 101_000])     # (2s, 100s) 是一段 98 秒的中断
    grid = np.arange(0, 200_001, 1_000)
    ok = gap_free(book_ts, grid, lookback_ms=30_000, lookahead_ms=60_000)
    bad = grid[~ok]
    # [t − 30s, t + 60s] 与 (2s, 100s) 相交  ⇔  t + 60s > 2s 且 t − 30s < 100s  ⇔  −58s < t < 130s
    assert bad.min() == 0 and bad.max() == 129_000
    assert ok[grid >= 130_000].all()


def test_gap_free_ignores_normal_gaps():
    book_ts = np.array([0, MAX_QUOTE_GAP_MS, 2 * MAX_QUOTE_GAP_MS])     # 间隔恰好等于阈值，不算中断
    assert gap_free(book_ts, np.arange(0, 30_000, 1_000), 30_000, 60_000).all()


# ------------------------------------------------------------ build_day_table

def test_day_table_shape_and_valid_edges():
    book, trades = synthetic_day()
    df = build_day_table(book, trades, DAY)
    assert len(df) == 86_400
    assert df.ts.iloc[0] == T0 + 1_000 and df.ts.iloc[-1] == T0 + DAY_MS
    assert list(df.columns) == (["ts", "mid", "bid_px", "ask_px", "quote_age_ms"] + feature_names()
                                + ["r_1", "r_10", "r_60", "valid"])
    v = df.valid.to_numpy()
    assert not v[:29].any()            # 开头不足 30 秒的回看窗口
    assert not v[-60:].any()           # 结尾 60 秒没有 r_60
    assert v[40:-70].all()
    assert np.isfinite(df.loc[df.valid, feature_names() + ["r_1", "r_10", "r_60"]].to_numpy()).all()
    assert (df.bid_px[v] < df.ask_px[v]).all()


def test_day_table_targets_match_mid():
    book, trades = synthetic_day(1)
    df = build_day_table(book, trades, DAY)
    mid = df.mid.to_numpy()
    for h in (1, 10, 60):
        want = (mid[h:] / mid[:-h] - 1) * 1e4
        got = df[f"r_{h}"].to_numpy()[:-h]
        assert np.allclose(got, want, atol=1e-3, equal_nan=True)       # 存成 float32，所以给一点容差


def test_day_table_marks_quote_outage_invalid():
    a, b = 16 * 3_600_000, 17 * 3_600_000                               # 16:00–17:00 没有报价
    book, trades = synthetic_day(2, hole=(a, b))
    df = build_day_table(book, trades, DAY)
    rel = df.ts.to_numpy() - T0
    inside = (rel > a - 60_000 + 500) & (rel < b + 30_000 - 500)
    assert not df.valid[inside].any()
    assert df.valid[(rel > 3_600_000) & (rel < a - 61_000)].all()
    assert df.valid[(rel > b + 31_000) & (rel < DAY_MS - 61_000)].all()
    assert df.quote_age_ms.max() > 3_500_000


def test_day_table_no_lookahead_end_to_end():
    """整条流水线的无前视：改掉 12:00 之后的全部数据，12:00 及之前每一行的特征不变。"""
    book, trades = synthetic_day(3)
    cut = T0 + 12 * 3_600_000
    base = build_day_table(book, trades, DAY)
    rng = np.random.default_rng(9)
    book2 = {k: v.copy() for k, v in book.items()}
    trades2 = {k: v.copy() for k, v in trades.items()}
    fb, ft = book["ts"] > cut, trades["ts"] > cut
    book2["bid_px"][fb] = np.round(rng.uniform(1_000, 90_000, fb.sum()), 1)
    book2["ask_px"][fb] = book2["bid_px"][fb] + 0.1
    book2["bid_qty"][fb] = rng.exponential(50, fb.sum()) + 0.001
    book2["ask_qty"][fb] = rng.exponential(50, fb.sum()) + 0.001
    trades2["qty"][ft] *= 37.0
    trades2["side"][ft] *= -1
    new = build_day_table(book2, trades2, DAY)
    past = (base.ts <= cut).to_numpy()
    cols = ["mid", "bid_px", "ask_px", "quote_age_ms"] + feature_names()
    assert np.array_equal(base.loc[past, cols].to_numpy(), new.loc[past, cols].to_numpy(), equal_nan=True)
    assert not np.array_equal(base.loc[~past, "ofi_1"].to_numpy(), new.loc[~past, "ofi_1"].to_numpy())
