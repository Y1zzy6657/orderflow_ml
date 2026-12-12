"""做市回放引擎的单元测试（合成数据）。"""
import math

import numpy as np
import pytest

from ofml.backtest_mm import (NO_BUY, NO_SELL, DayData, calibrate, fill_times, half_spread_bps, make_day,
                              markouts, run_day, to_ticks, window_extremes)

T0 = 1_700_000_000_000
SIGMA, K, GAMMA = 0.8, 1.2, 1e-3


def flat_day(n=11, mid=30_000.05, trades=None, ok=None):
    """n 个格点、中间价不动（买一 30000.0、卖一 30000.1）的一天；trades = [(ts, px, side), …]。"""
    grid = T0 + 1000 * np.arange(n)
    tr = np.array(trades if trades else np.zeros((0, 3)), dtype=np.float64).reshape(-1, 3)
    trd = {"ts": tr[:, 0].astype(np.int64), "px": tr[:, 1], "side": tr[:, 2].astype(np.int8)}
    m = np.full(n, mid)
    return make_day(grid, m, m - 0.05, m + 0.05, np.ones(n, bool) if ok is None else ok, trd), trd


def quotes(mid, res_bps, half_bps):
    """按文档里的公式手算买价和卖价（tick）。"""
    return (math.floor(mid / 0.1 * (1 + (res_bps - half_bps) * 1e-4) + 1e-9),
            math.ceil(mid / 0.1 * (1 + (res_bps + half_bps) * 1e-4) - 1e-9))


def naive_run(day: DayData, pred, alpha, gamma, sigma, k, T, q_max, strict=False):
    """独立写的逐秒标量版本，用来和向量化的 run_day 对照。返回 (每个 episode 的 pnl, 成交列表)。"""
    n_win = len(day.grid) - 1
    pnl, fills = [], []
    q = cash = 0.0
    m0 = None
    for j in range(n_win):
        s = j % T
        if day.ok[j] and np.isfinite(pred[j]):
            if m0 is None:
                m0 = day.mid[j]
            tl = T - s
            half = 0.5 * (gamma * sigma ** 2 * tl + 2 / gamma * math.log1p(gamma / k))
            res = alpha * pred[j] - q * gamma * sigma ** 2 * tl
            bid, ask = quotes(day.mid[j], res, half)
            bid, ask = min(bid, day.bid_ticks[j]), max(ask, day.ask_ticks[j])
            hit_b = q < q_max and (day.lo[j] < bid if strict else day.lo[j] <= bid)
            hit_a = q > -q_max and (day.hi[j] > ask if strict else day.hi[j] >= ask)
            if hit_b:
                cash -= bid
                fills.append((j, 1, bid))
            if hit_a:
                cash += ask
                fills.append((j, -1, ask))
            q += int(hit_b) - int(hit_a)
        if s == T - 1 or j == n_win - 1:
            pnl.append((cash + q * day.mid[j + 1] / 0.1) / (m0 / 0.1) * 1e4 if m0 else float("nan"))
            q = cash = 0.0
            m0 = None
    return np.array(pnl), fills


def random_day(seed=0, n=1801):
    rng = np.random.default_rng(seed)
    grid = T0 + 1000 * np.arange(n)
    bid = np.round(30_000 + np.cumsum(rng.choice([-0.5, -0.1, 0, 0.1, 0.5], n)), 1)
    mid = bid + 0.05
    n_tr = 8 * n
    ts = np.sort(T0 + rng.integers(1, 1000 * (n - 1) + 1, n_tr))
    j = np.searchsorted(grid, ts, side="left") - 1
    side = rng.choice(np.array([-1, 1], dtype=np.int8), n_tr)
    px = np.round(mid[j] + side * 0.05 + side * rng.choice([0, 0, 0.5, 2, 6, 15], n_tr), 1)   # 偶尔扫穿好几档
    trades = {"ts": ts, "px": px, "side": side}
    ok = np.ones(n, bool)
    ok[rng.choice(n, 20, replace=False)] = False
    pred = rng.normal(0, 1.0, n)
    return make_day(grid, mid, bid, bid + 0.1, ok, trades), trades, pred


# ------------------------------------------------------------ 窗口极值

def test_window_extremes_boundaries():
    grid = T0 + 1000 * np.arange(4)
    ts = np.array([T0, T0 + 1, T0 + 1000, T0 + 1001, T0 + 2500, T0 + 3000, T0 + 3001])
    px = to_ticks([1.0, 100.0, 101.0, 99.0, 98.0, 97.0, 5.0])
    side = np.array([1, 1, -1, 1, -1, -1, 1], dtype=np.int8)
    hi, lo = window_extremes(grid, ts, px, side)
    # 时间戳恰好等于格点的成交属于前一个窗口（当时的报价是上一秒挂的）；T0 那笔在第一个窗口之前，被忽略
    assert list(hi) == [1000, 990, NO_BUY]
    assert list(lo) == [1010, NO_SELL, 970]


def test_to_ticks_is_exact_on_decimal_prices():
    px = np.array([34651.3, 34651.2, 0.1, 73127.6, 30000.05])
    assert list(to_ticks(px)) == [346513, 346512, 1, 731276, 300000]      # .05 四舍五入到偶数


# ------------------------------------------------------------ 成交规则

def test_no_trades_no_fills_zero_pnl():
    day, _ = flat_day()
    ep, fills = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=10, record_fills=True)
    assert ep["n_fills"].sum() == 0 and len(fills["win"]) == 0
    assert np.allclose(ep["pnl_bps"], 0) and ep["n_ok"].tolist() == [10]


def test_touch_and_through_rules():
    half = half_spread_bps(GAMMA, SIGMA, K, 10)
    bid, ask = quotes(30_000.05, 0.0, half)
    assert bid < 300_000 and ask > 300_001                 # 报价在盘口之外
    trades = [(T0 + 500, bid * 0.1, -1),                   # 主动卖正好打到我们的买价
              (T0 + 1500, ask * 0.1 + 0.1, 1)]             # 下一秒主动买越过我们的卖价
    day, _ = flat_day(trades=trades)
    ep, f = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=10, record_fills=True)
    assert f["win"].tolist() == [0, 1] and f["side"].tolist() == [1, -1]
    assert f["px_ticks"][0] == bid
    ep2, f2 = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=10, fill_rule="through",
                      record_fills=True)
    assert f2["win"].tolist() == [1] and f2["side"].tolist() == [-1]      # 只碰到不算，越过才算
    with pytest.raises(ValueError):
        run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, fill_rule="x")


def test_wrong_side_aggressor_does_not_fill():
    half = half_spread_bps(GAMMA, SIGMA, K, 10)
    bid, ask = quotes(30_000.05, 0.0, half)
    # 主动买单的成交价低于我们的买价、主动卖单的成交价高于我们的卖价：方向不对，都不该成交
    day, _ = flat_day(trades=[(T0 + 500, bid * 0.1 - 1, 1), (T0 + 600, ask * 0.1 + 1, -1)])
    ep, _ = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=10)
    assert ep["n_fills"].sum() == 0


def test_pnl_of_a_round_trip_equals_captured_spread():
    half = half_spread_bps(GAMMA, SIGMA, K, 10)
    bid, ask = quotes(30_000.05, 0.0, half)
    day, _ = flat_day(trades=[(T0 + 500, bid * 0.1, -1), (T0 + 600, ask * 0.1, 1)])     # 同一秒两侧都成交
    ep, _ = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=10)
    assert ep["n_fills"][0, 0] == 2 and ep["q_end"][0, 0] == 0
    assert ep["pnl_bps"][0, 0] == pytest.approx((ask - bid) * 0.1 / 30_000.05 * 1e4)
    assert ep["notional"][0, 0] == pytest.approx((ask + bid) * 0.1 / 30_000.05)


def test_alpha_shifts_both_quotes_toward_prediction():
    """预测要涨（r̂ > 0）：买价和卖价都上移。原来够不着的卖单成交不再发生，原来够不着的买单成交了。"""
    half = half_spread_bps(GAMMA, SIGMA, K, 10)
    bid0, ask0 = quotes(30_000.05, 0.0, half)
    bid1, ask1 = quotes(30_000.05, 0.5, half)              # α·r̂ = 0.5 bp
    assert bid0 < bid1 < 300_000 and ask1 > ask0 > 300_001  # 都上移了，且仍在盘口之外
    trades = [(T0 + 500, ask0 * 0.1, 1),                   # 只够得着 α = 0 的卖价
              (T0 + 1500, bid1 * 0.1, -1)]                 # 只够得着 α = 1 的买价
    day, _ = flat_day(trades=trades)
    pred = np.vstack([np.zeros(11), np.full(11, 0.5)])
    ep, f = run_day(day, pred, [0.0, 1.0], [GAMMA, GAMMA], SIGMA, K, T=10, record_fills=True)
    got = sorted(zip(f["cfg"].tolist(), f["win"].tolist(), f["side"].tolist()))
    assert got == [(0, 0, -1), (1, 1, 1)]


def test_quotes_never_cross_the_touch():
    """预测值再大，买价也不会高于买一（只做挂单方）。"""
    day, _ = flat_day(trades=[(T0 + 500, 30_000.0, -1)])                  # 主动卖打在买一
    pred = np.vstack([np.zeros(11), np.full(11, 500.0)])
    ep, f = run_day(day, pred, [0.0, 1.0], [GAMMA, GAMMA], SIGMA, K, T=10, record_fills=True)
    assert f["cfg"].tolist() == [1] and f["px_ticks"].tolist() == [300_000]   # 成交价就是买一，没有更高


def test_inventory_skew_and_limit():
    # 每秒都有一笔很低的主动卖：买单每秒成交一次，直到库存上限
    trades = [(T0 + 1000 * j + 500, 29_000.0, -1) for j in range(10)]
    day, _ = flat_day(trades=trades)
    # T = 3600：每多 1 个单位库存，保留价下移 γσ²(T−t) ≈ 2.3 bps ≈ 6.9 美元 ≈ 69 个 tick
    ep, f = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=3600, q_max=3, record_fills=True)
    assert ep["q_end"][0, 0] == 3 and ep["n_fills"][0, 0] == 3 and ep["max_abs_q"][0, 0] == 3
    px = f["px_ticks"]
    assert f["win"].tolist() == [0, 1, 2]                  # 到上限后不再买
    assert px[0] == 299_940                                # 300000.5 − 半价差 1.985 bps（59.6 tick），向下取整
    assert px[0] - px[1] in (69, 70) and px[1] - px[2] in (69, 70)   # 库存越多，买价越低
    assert ep["pnl_bps"][0, 0] > 0                         # 低价买到、按 30000.05 盯市


def test_episodes_reset_and_skip_invalid_windows():
    ok = np.ones(21, bool)
    ok[3:6] = False
    trades = [(T0 + 500, 29_000.0, -1), (T0 + 4500, 29_000.0, -1), (T0 + 12_500, 31_000.0, 1)]
    day, _ = flat_day(n=21, trades=trades, ok=ok)
    ep, f = run_day(day, np.zeros((1, 21)), [0.0], [GAMMA], SIGMA, K, T=10, record_fills=True)
    assert ep["episode"].tolist() == [0, 1] and ep["n_ok"].tolist() == [7, 10]
    assert f["win"].tolist() == [0, 12]                    # 第 4 秒不能报价，那笔成交没有我们的份
    assert ep["q_end"][:, 0].tolist() == [1, -1]           # 第二个 episode 从空仓重新开始


# ------------------------------------------------------------ 与朴素实现对照 + 无前视

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("rule", ["touch", "through"])
def test_run_day_matches_naive_reference(seed, rule):
    day, _, pred = random_day(seed)
    alphas, gammas = [0.0, 1.0, 3.0], [1e-3, 1e-3, 5e-3]
    P = np.vstack([np.zeros_like(pred), pred, pred])
    ep, f = run_day(day, P, alphas, gammas, SIGMA, K, T=600, q_max=5, fill_rule=rule, record_fills=True)
    assert f["win"].size > 50
    for c in range(3):
        pnl, fills = naive_run(day, P[c], alphas[c], gammas[c], SIGMA, K, 600, 5, strict=(rule == "through"))
        assert np.allclose(ep["pnl_bps"][:, c], pnl, atol=1e-9)
        mine = sorted(zip(f["win"][f["cfg"] == c].tolist(), f["side"][f["cfg"] == c].tolist(),
                          f["px_ticks"][f["cfg"] == c].tolist()))
        assert mine == sorted(fills)
        assert ep["n_fills"][:, c].sum() == len(fills)


def test_backtest_no_lookahead():
    """改掉第 900 秒之后的成交、预测和行情，前 900 秒的成交记录必须完全一样。"""
    day, trades, pred = random_day(3)
    P = pred[None, :]
    _, base = run_day(day, P, [1.0], [GAMMA], SIGMA, K, T=600, record_fills=True)

    rng = np.random.default_rng(1)
    cut = 900
    tr2 = {k: v.copy() for k, v in trades.items()}
    later = trades["ts"] > day.grid[cut]
    tr2["px"][later] = np.round(rng.uniform(20_000, 40_000, later.sum()), 1)
    tr2["side"][later] *= -1
    mid2 = day.mid.copy()
    mid2[cut + 1:] += 300.0
    pred2 = pred.copy()
    pred2[cut + 1:] = rng.normal(0, 50, len(pred) - cut - 1)
    day2 = make_day(day.grid, mid2, mid2 - 0.05, mid2 + 0.05, day.ok, tr2)
    _, new = run_day(day2, pred2[None, :], [1.0], [GAMMA], SIGMA, K, T=600, record_fills=True)

    def before(f):
        m = f["win"] < cut
        return list(zip(f["win"][m].tolist(), f["side"][m].tolist(), f["px_ticks"][m].tolist()))
    assert before(base) == before(new) and len(before(base)) > 20
    assert len(new["win"]) != len(base["win"]) or not np.array_equal(new["px_ticks"], base["px_ticks"])


# ------------------------------------------------------------ 成交时间和 markout

def test_fill_times_pick_first_crossing_trade():
    half = half_spread_bps(GAMMA, SIGMA, K, 10)
    bid, _ = quotes(30_000.05, 0.0, half)
    trades = [(T0 + 100, bid * 0.1 + 0.1, -1),       # 没到我们的买价
              (T0 + 200, bid * 0.1 - 5, 1),          # 方向不对
              (T0 + 300, bid * 0.1, -1),             # 第一笔打到
              (T0 + 400, bid * 0.1 - 1, -1)]
    day, trd = flat_day(trades=trades)
    _, f = run_day(day, np.zeros((1, 11)), [0.0], [GAMMA], SIGMA, K, T=10, record_fills=True)
    tau = fill_times(f, day.grid, trd["ts"], to_ticks(trd["px"]), trd["side"])
    assert tau.tolist() == [T0 + 300]
    tau = fill_times(f, day.grid, trd["ts"], to_ticks(trd["px"]), trd["side"], fill_rule="through")
    assert tau.tolist() == [T0 + 400]


def test_markouts_sign_and_forward_fill():
    book_ts = np.array([0, 1_000, 2_000, 10_000])
    book_mid = np.array([100.0, 100.5, 99.0, 101.0])
    fill_ts = np.array([1_000, 1_000])
    px = np.array([100.0, 100.0])
    side = np.array([1, -1])                                   # 一笔买入、一笔卖出，价格都是 100
    mo = markouts(fill_ts, px, side, book_ts, book_mid, np.array([0.0, 0.5, 1.0, 5.0, 9.0, 20.0]))
    assert mo[0].tolist()[:5] == pytest.approx([50.0, 50.0, -100.0, -100.0, 100.0])   # 买入后涨 = 赚
    assert mo[1].tolist()[:5] == pytest.approx([-50.0, -50.0, 100.0, 100.0, -100.0])  # 卖出后涨 = 亏
    assert np.isnan(mo[:, 5]).all()                            # 超出数据范围


# ------------------------------------------------------------ 校准

def test_calibrate_recovers_known_parameters():
    """按已知的 σ、A、k 生成数据，校准结果应当还原它们。"""
    rng = np.random.default_rng(0)
    n, sigma, A, k = 400_001, 0.7, 0.6, 1.3
    mid = 30_000 * np.exp(np.cumsum(rng.normal(0, sigma * 1e-4, n)))
    # P(窗口内极值 ≥ δ) = 1 − exp(−A·e^{−kδ})  ⇒  极值 = −ln(−ln(1−U)/A)/k
    def excursion():
        u = rng.uniform(size=n - 1)
        with np.errstate(divide="ignore"):
            return -np.log(-np.log1p(-u) / A) / k
    up, dn = excursion(), excursion()
    hi = np.where(up > 0, np.ceil(mid[:-1] * (1 + up * 1e-4) / 0.1), NO_BUY).astype(np.int64)
    lo = np.where(dn > 0, np.floor(mid[:-1] * (1 - dn * 1e-4) / 0.1), NO_SELL).astype(np.int64)
    day = DayData(grid=T0 + 1000 * np.arange(n), mid=mid, bid_ticks=to_ticks(mid) - 1, ask_ticks=to_ticks(mid) + 1,
                  ok=np.ones(n, bool), hi=hi, lo=lo)
    c = calibrate(day)
    assert c["sigma"] == pytest.approx(sigma, rel=0.01)
    assert c["k"] == pytest.approx(k, rel=0.05)
    assert c["A"] == pytest.approx(A, rel=0.08)
