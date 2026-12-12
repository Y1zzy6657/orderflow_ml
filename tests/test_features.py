"""特征和目标的单元测试。最重要的是无前视测试：把 t 之后的数据随便改掉，t 时刻的特征不变。"""
import numpy as np
import pytest

from ofml.features import build_features, feature_names, ofi_events
from ofml.targets import build_targets, future_return_bps

T0 = 1_698_796_800_000
WINDOWS = (1, 5, 30)


def synthetic(seed=0, n_book=20_000, n_trades=4_000, span_ms=120_000):
    """随机生成两分钟的报价和成交：价格在 0.1 的价位上随机游走，bid < ask 恒成立，时间戳有重复。"""
    rng = np.random.default_rng(seed)
    ts = np.sort(T0 + rng.integers(0, span_ms, n_book))
    bid = np.round(30_000 + np.cumsum(rng.choice([-0.1, 0.0, 0.0, 0.1], n_book)), 1)
    ask = np.round(bid + rng.choice([0.1, 0.1, 0.1, 0.2], n_book), 1)
    book = {"ts": ts, "bid_px": bid, "ask_px": ask,
            "bid_qty": np.round(rng.exponential(3.0, n_book) + 0.001, 3),
            "ask_qty": np.round(rng.exponential(3.0, n_book) + 0.001, 3)}
    trades = {"ts": np.sort(T0 + rng.integers(0, span_ms, n_trades)),
              "qty": np.round(rng.exponential(0.2, n_trades) + 0.001, 3),
              "side": rng.choice(np.array([-1, 1], dtype=np.int8), n_trades)}
    grid = T0 + np.arange(1_000, span_ms + 1, 1_000)
    return book, trades, grid


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


# ------------------------------------------------------------ OFI

def test_ofi_events_hand_example():
    #            买一价上移      买一量减少      卖一价下移       卖一价上移
    bid = np.array([100.0, 100.1, 100.1, 100.1, 100.1])
    qb = np.array([5.0, 2.0, 1.5, 1.5, 1.5])
    ask = np.array([100.3, 100.3, 100.3, 100.2, 100.3])
    qa = np.array([4.0, 4.0, 4.0, 1.0, 7.0])
    e = ofi_events(bid, qb, ask, qa)
    assert e[0] == 0
    assert e[1] == pytest.approx(2.0)          # 买一价上移：+新买一量 2；卖侧没变：−4 + 4 = 0
    assert e[2] == pytest.approx(-0.5)         # 买一价不变：1.5 − 2 = −0.5（撤单/被吃）
    assert e[3] == pytest.approx(-1.0)         # 卖一价下移：−新卖一量 1
    assert e[4] == pytest.approx(1.0)          # 卖一价上移：+旧卖一量 1（卖方后退，偏多）


def test_ofi_events_matches_naive_loop():
    book, _, _ = synthetic(1, n_book=3_000)
    pb, qb, pa, qa = book["bid_px"], book["bid_qty"], book["ask_px"], book["ask_qty"]
    naive = np.zeros(len(pb))
    for n in range(1, len(pb)):
        naive[n] = ((qb[n] if pb[n] >= pb[n - 1] else 0) - (qb[n - 1] if pb[n] <= pb[n - 1] else 0)
                    - (qa[n] if pa[n] <= pa[n - 1] else 0) + (qa[n - 1] if pa[n] >= pa[n - 1] else 0))
    assert np.allclose(ofi_events(pb, qb, pa, qa), naive, atol=1e-12)


# ------------------------------------------------------------ 和逐点暴力计算对比

def test_features_match_brute_force():
    book, trades, grid = synthetic(2, n_book=5_000, n_trades=1_500, span_ms=60_000)
    f = build_features(book, trades, grid, WINDOWS)
    ts, tts = book["ts"], trades["ts"]
    e = ofi_events(book["bid_px"], book["bid_qty"], book["ask_px"], book["ask_qty"])
    mid_tick = (book["bid_px"] + book["ask_px"]) / 2
    dlog2 = np.r_[0.0, np.diff(np.log(mid_tick))] ** 2

    for j in range(len(grid)):
        t = grid[j]
        seen = np.flatnonzero(ts <= t)
        if len(seen) == 0:
            assert np.isnan(f["mid"][j])
            continue
        i = seen[-1]
        b, a, q_b, q_a = book["bid_px"][i], book["ask_px"][i], book["bid_qty"][i], book["ask_qty"][i]
        m = (a + b) / 2
        assert f["mid"][j] == m and f["bid_px"][j] == b and f["ask_px"][j] == a
        assert f["quote_age_ms"][j] == t - ts[i]
        assert f["imb"][j] == pytest.approx((q_b - q_a) / (q_b + q_a))
        assert f["mpd"][j] == pytest.approx(((a * q_b + b * q_a) / (q_b + q_a) - m) / m * 1e4)
        assert f["spread"][j] == pytest.approx((a - b) / m * 1e4)
        for w in WINDOWS:
            lo = t - w * 1000
            if lo < ts[0]:
                for k in ("ofi", "tfi", "ntr", "rv", "ret"):
                    assert np.isnan(f[f"{k}_{w}"][j])
                continue
            inb = (ts > lo) & (ts <= t)
            intr = (tts > lo) & (tts <= t)
            m_lo = mid_tick[np.flatnonzero(ts <= lo)[-1]]
            assert f[f"ofi_{w}"][j] == pytest.approx(e[inb].sum(), abs=1e-7)
            assert f[f"rv_{w}"][j] == pytest.approx(np.sqrt(dlog2[inb].sum()) * 1e4, abs=1e-6)
            assert f[f"ret_{w}"][j] == pytest.approx((m / m_lo - 1) * 1e4, abs=1e-9)
            assert f[f"tfi_{w}"][j] == pytest.approx((trades["side"][intr] * trades["qty"][intr]).sum(), abs=1e-9)
            assert f[f"ntr_{w}"][j] == intr.sum()


def test_feature_names_cover_everything_but_quotes():
    book, trades, grid = synthetic(3, n_book=2_000, n_trades=500, span_ms=60_000)
    f = build_features(book, trades, grid, WINDOWS)
    assert set(feature_names(WINDOWS)) == set(f) - {"mid", "bid_px", "ask_px", "quote_age_ms"}
    assert len(feature_names(WINDOWS)) == 18


# ------------------------------------------------------------ 无前视

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("cut_s", [31, 60, 119])
def test_no_lookahead_changing_the_future_does_not_change_features(seed, cut_s):
    """把时间戳 > t 的所有报价和成交都换成乱数，格点 ≤ t 的全部特征必须逐位相同。"""
    book, trades, grid = synthetic(seed)
    t = T0 + cut_s * 1000
    base = build_features(book, trades, grid, WINDOWS)

    rng = np.random.default_rng(100 + seed)
    book2 = {k: v.copy() for k, v in book.items()}
    trades2 = {k: v.copy() for k, v in trades.items()}
    fb, ft = book["ts"] > t, trades["ts"] > t
    assert fb.sum() > 100 and ft.sum() > 10
    book2["bid_px"][fb] = np.round(rng.uniform(1_000, 90_000, fb.sum()), 1)
    book2["ask_px"][fb] = book2["bid_px"][fb] + np.round(rng.uniform(0.1, 500, fb.sum()), 1)
    book2["bid_qty"][fb] = rng.exponential(50, fb.sum()) + 0.001
    book2["ask_qty"][fb] = rng.exponential(50, fb.sum()) + 0.001
    trades2["qty"][ft] = rng.exponential(100, ft.sum())
    trades2["side"][ft] = -trades["side"][ft]
    changed = build_features(book2, trades2, grid, WINDOWS)

    past = grid <= t
    assert past.sum() == cut_s
    for name in base:
        assert same(base[name][past], changed[name][past]), name
    # 反过来确认这个测试有效：t 之后的特征确实变了
    assert not same(base["ofi_1"][~past], changed["ofi_1"][~past])


def test_no_lookahead_truncating_the_future():
    """把 t 之后的数据整个删掉，结果也一样（实盘里 t 之后的数据根本还不存在）。"""
    book, trades, grid = synthetic(7)
    t = T0 + 75_000
    base = build_features(book, trades, grid, WINDOWS)
    book2 = {k: v[book["ts"] <= t] for k, v in book.items()}
    trades2 = {k: v[trades["ts"] <= t] for k, v in trades.items()}
    cut = build_features(book2, trades2, grid[grid <= t], WINDOWS)
    for name in base:
        assert same(base[name][grid <= t], cut[name]), name


def test_no_lookahead_same_timestamp_is_allowed_but_not_later():
    """时间戳恰好等于 t 的更新算"已知"，t + 1ms 的不算。"""
    ts = np.array([T0, T0 + 1_000, T0 + 1_001])
    book = {"ts": ts, "bid_px": np.array([100.0, 101.0, 102.0]), "ask_px": np.array([100.1, 101.1, 102.1]),
            "bid_qty": np.ones(3), "ask_qty": np.ones(3)}
    trades = {"ts": np.array([T0 + 1_000, T0 + 1_001]), "qty": np.array([2.0, 5.0]),
              "side": np.array([1, 1], dtype=np.int8)}
    f = build_features(book, trades, np.array([T0 + 1_000]), (1,))
    assert f["mid"][0] == pytest.approx(101.05)
    assert f["tfi_1"][0] == 2.0 and f["ntr_1"][0] == 1


def test_forward_fill_never_backward_fill():
    book, trades, _ = synthetic(4)
    early = np.array([book["ts"][0] - 5, book["ts"][0] - 1])       # 第一条报价之前的格点
    f = build_features(book, trades, early, WINDOWS)
    for name in ("mid", "bid_px", "ask_px", "imb", "mpd", "spread", "ofi_1", "ret_1"):
        assert np.isnan(f[name]).all(), name

    # 报价中断期间，格点上一直是中断前最后一条报价，quote_age 随时间增长
    quiet = {k: v[:10] for k, v in book.items()}
    t_last = quiet["ts"][-1]
    grid = t_last + np.array([1_000, 2_000, 3_000])
    f = build_features(quiet, trades, grid, (1,))
    assert (f["mid"] == (quiet["bid_px"][-1] + quiet["ask_px"][-1]) / 2).all()
    assert list(f["quote_age_ms"]) == [1_000, 2_000, 3_000]
    assert (f["ofi_1"] == 0).all() and (f["ret_1"] == 0).all()


def test_warmup_is_nan_until_window_is_covered():
    book, trades, grid = synthetic(5)
    f = build_features(book, trades, grid, WINDOWS)
    first = book["ts"][0]
    for w in WINDOWS:
        covered = grid - w * 1000 >= first
        assert np.isnan(f[f"ofi_{w}"][~covered]).all()
        assert np.isfinite(f[f"ofi_{w}"][covered]).all()
    assert np.isnan(f["ofi_30"][:29]).all() and np.isfinite(f["ofi_1"][1:]).all()


# ------------------------------------------------------------ 目标

def test_future_return_values_and_tail():
    mid = np.array([100.0, 101.0, 102.0, 100.0, 99.0])
    r = future_return_bps(mid, 2)
    assert r[:3] == pytest.approx([200.0, (100 / 101 - 1) * 1e4, (99 / 102 - 1) * 1e4])
    assert np.isnan(r[3:]).all()
    assert np.isnan(future_return_bps(mid, 10)).all()
    with pytest.raises(ValueError):
        future_return_bps(mid, 0)


def test_targets_use_data_up_to_t_plus_h_only():
    rng = np.random.default_rng(0)
    mid = 30_000 + np.cumsum(rng.normal(0, 1, 500))
    base = build_targets(mid, 1000, (1, 10, 60))
    mid2 = mid.copy()
    mid2[300:] = rng.uniform(1, 2, 200)                 # 改掉第 300 个格点及以后
    new = build_targets(mid2, 1000, (1, 10, 60))
    for h in (1, 10, 60):
        assert same(base[f"r_{h}"][:300 - h], new[f"r_{h}"][:300 - h])      # t + h < 300 的目标不变
        assert not same(base[f"r_{h}"][300 - h:300], new[f"r_{h}"][300 - h:300])
        assert np.isnan(base[f"r_{h}"][-h:]).all()


def test_targets_reject_misaligned_horizon():
    with pytest.raises(ValueError):
        build_targets(np.ones(10), 300, (1,))           # 1s 不是 300ms 的整数倍
    assert set(build_targets(np.ones(10), 100, (1,))) == {"r_1"}
