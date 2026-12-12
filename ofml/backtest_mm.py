"""把预测信号接入 Avellaneda–Stoikov 做市，在真实成交上回放。

报价（每 1 秒重新报一次，时间 t 在格点上）：

    保留价   r_t = m_t · (1 + (α·r̂_t − q_t·γ·σ²·(T−t)) / 10⁴)
    半价差   δ_t = ½·[γσ²(T−t) + (2/γ)·ln(1 + γ/k)]            （bps）
    买价 = r_t·(1 − δ_t/10⁴) 向下取整到最小价位；卖价 = r_t·(1 + δ_t/10⁴) 向上取整

α = 0 就是原来的 A-S；α > 0 时把保留价朝预测方向移动：预测要涨，买价抬高、卖价抬得更高，
于是更不容易在上涨前被人买走。单位：σ 是 bps/√秒，γ 是 1/bps，k 是 1/bps，r̂ 是 bps。

成交规则沿用 market-making-sim/experiments/calibrate_real.py：
  我们的卖单在 (t, t+1s] 内成交，当且仅当这段时间里有主动买单的成交价 ≥ 我们的卖价
  （fill_rule="touch"，即假设排在该价位的队首）。买单对称。每侧每秒最多成交 1 个单位。
  fill_rule="through" 更严格：要求成交价严格越过我们的报价，用来做稳健性检查。
其他约定：
- 只做挂单方：买价不高于当时的买一，卖价不低于当时的卖一。
- 库存上限 q_max：到了上限那一侧就不再挂单。
- 一天按 T 秒（默认 1 小时）切成若干个 episode，每个 episode 结束时按中间价平掉库存、重新开始。
- 盈亏单位是 bps × 单位：1 个单位的名义本金记为 episode 开始时的中间价。
- 无前视：t 时刻的报价只用到 t 及以前的信息；成交只看 t 之后 1 秒内的真实成交。

所有价格在内部都换成整数个最小价位（tick）来比较，避免浮点误差导致"差一点没成交"。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TICK = 0.1                                   # BTCUSDT 永续的最小价位
FIT_DELTAS = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4])      # 拟合成交强度用的挂单距离（bps）
MARKOUT_HORIZONS = np.array([0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 45, 60], dtype=float)   # 秒
NO_BUY, NO_SELL = -(1 << 60), (1 << 60)      # 窗口里没有主动买 / 主动卖时的占位值


def to_ticks(px, tick: float = TICK) -> np.ndarray:
    return np.rint(np.asarray(px, dtype=np.float64) / tick).astype(np.int64)


@dataclass
class DayData:
    """回放一天需要的东西。n 个格点对应 n−1 个报价窗口，窗口 j = (grid[j], grid[j+1]]。"""
    grid: np.ndarray        # (n,) 格点时间，毫秒
    mid: np.ndarray         # (n,) 格点上的中间价
    bid_ticks: np.ndarray   # (n,) 格点上的买一（tick）
    ask_ticks: np.ndarray   # (n,) 格点上的卖一（tick）
    ok: np.ndarray          # (n,) 这个格点能不能报价
    hi: np.ndarray          # (n−1,) 窗口内主动买单的最高成交价（tick），没有则为 NO_BUY
    lo: np.ndarray          # (n−1,) 窗口内主动卖单的最低成交价（tick），没有则为 NO_SELL


def window_extremes(grid_ms, tr_ts, tr_px_ticks, tr_side) -> "tuple[np.ndarray, np.ndarray]":
    """每个窗口 (grid[j], grid[j+1]] 内，主动买的最高成交价和主动卖的最低成交价。"""
    n_win = len(grid_ms) - 1
    win = np.searchsorted(grid_ms, tr_ts, side="left") - 1          # grid[win] < ts ≤ grid[win+1]
    inside = (win >= 0) & (win < n_win)
    hi = np.full(n_win, NO_BUY, dtype=np.int64)
    lo = np.full(n_win, NO_SELL, dtype=np.int64)
    buy, sell = inside & (tr_side > 0), inside & (tr_side < 0)
    np.maximum.at(hi, win[buy], tr_px_ticks[buy])
    np.minimum.at(lo, win[sell], tr_px_ticks[sell])
    return hi, lo


def make_day(grid_ms, mid, bid_px, ask_px, ok, trades: dict, tick: float = TICK) -> DayData:
    hi, lo = window_extremes(grid_ms, trades["ts"], to_ticks(trades["px"], tick), trades["side"])
    usable = np.asarray(ok, dtype=bool) & np.isfinite(mid)
    return DayData(grid=np.asarray(grid_ms), mid=np.asarray(mid, dtype=np.float64),
                   bid_ticks=to_ticks(np.where(usable, bid_px, 0.0), tick),
                   ask_ticks=to_ticks(np.where(usable, ask_px, 0.0), tick), ok=usable, hi=hi, lo=lo)


# ------------------------------------------------------------ 校准 σ、A、k

def calibrate(day: DayData, deltas=FIT_DELTAS, tick: float = TICK, p_range=(0.005, 0.9)) -> dict:
    """从一天的数据估计 A-S 需要的参数。

    σ：1 秒中间价对数收益的标准差（bps/√秒）。
    成交强度 λ(δ) = A·e^{−kδ}：挂在中间价 ± δ 的单子在 1 秒内被打到的概率 p(δ)，按泊松假设
    换算成 λ = −ln(1−p)，再对 log λ 做线性回归。和 market-making-sim 的做法相同，只是参考价
    从"最近 5 笔成交的中位数"换成了真实的中间价。
    """
    ok = day.ok[:-1] & day.ok[1:]
    m = day.mid[:-1][ok]
    ret = np.log(day.mid[1:][ok] / m) * 1e4
    hi, lo = day.hi[ok].astype(np.float64) * tick, day.lo[ok].astype(np.float64) * tick
    up = np.where(day.hi[ok] == NO_BUY, -np.inf, (hi / m - 1) * 1e4)        # 主动买最高打到中间价上方多少 bps
    dn = np.where(day.lo[ok] == NO_SELL, -np.inf, (1 - lo / m) * 1e4)
    exc = np.concatenate([up, dn])
    p = np.array([(exc >= d).mean() for d in deltas])
    with np.errstate(divide="ignore"):
        lam = -np.log1p(-np.clip(p, 0, 1 - 1e-12))
    used = (p >= p_range[0]) & (p <= p_range[1]) & (lam > 0)
    slope, intercept = np.polyfit(np.asarray(deltas)[used], np.log(lam[used]), 1)
    return {"sigma": float(ret.std(ddof=1)), "A": float(np.exp(intercept)), "k": float(-slope),
            "p_fill_1bp": float(p[list(deltas).index(1)])}


def half_spread_bps(gamma, sigma: float, k: float, time_left) -> np.ndarray:
    return 0.5 * (gamma * sigma ** 2 * time_left + 2.0 / gamma * np.log1p(gamma / k))


# ------------------------------------------------------------ 回放

def run_day(day: DayData, pred: np.ndarray, alpha, gamma, sigma: float, k: float, *, T: int = 3600,
            q_max: int = 10, tick: float = TICK, fill_rule: str = "touch", record_fills: bool = False):
    """同时回放 C 个策略（它们只在 α、γ 和用哪个预测上不同）。

    pred : (C, n) 每个策略在每个格点上的预测 r̂（bps）；α = 0 的策略给全 0 即可。
    alpha, gamma : (C,)
    返回 (episodes, fills)。episodes 是 dict，每个值的形状是 (episode 数, C)，另有 "n_ok"（每个
    episode 里实际报价的秒数）；fills 是 dict（cfg, win, side, px_ticks），side = +1 表示我们买入。
    """
    if fill_rule not in ("touch", "through"):
        raise ValueError("fill_rule 只能是 touch 或 through")
    alpha = np.asarray(alpha, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    C, n = len(alpha), len(day.grid)
    n_win = n - 1
    pred = np.asarray(pred, dtype=np.float64)
    assert pred.shape == (C, n)
    ok = day.ok & np.isfinite(pred).all(axis=0)
    a_pred = (alpha[:, None] * np.where(np.isfinite(pred), pred, 0.0)).T.copy()     # (n, C)：α·r̂
    skew = gamma * sigma ** 2                         # 每单位库存、每剩 1 秒，保留价移动多少 bps
    spread_const = 2.0 / gamma * np.log1p(gamma / k)
    strict = fill_rule == "through"

    q = np.zeros(C)
    cash = np.zeros(C)              # 单位：tick
    notional = np.zeros(C)          # 成交额（tick），算手续费用
    n_fill = np.zeros(C)
    sum_q2 = np.zeros(C)
    sum_abs_q = np.zeros(C)
    max_abs_q = np.zeros(C)
    n_ok, m0 = 0, np.nan
    out = {key: [] for key in ("pnl_bps", "notional", "n_fills", "q_end", "mean_q2", "mean_abs_q", "max_abs_q",
                               "n_ok", "episode")}
    rec = {"cfg": [], "win": [], "side": [], "px_ticks": []}
    mid, bb, ba, hi, lo = day.mid, day.bid_ticks, day.ask_ticks, day.hi, day.lo
    cfg_idx = np.arange(C)

    for j in range(n_win):
        s = j % T
        if ok[j]:
            if n_ok == 0:
                m0 = mid[j]
            n_ok += 1
            tl = T - s
            half = 0.5 * (skew * tl + spread_const)
            res = a_pred[j] - q * skew * tl
            m = mid[j] / tick
            bid = np.minimum(np.floor(m * (1.0 + (res - half) * 1e-4) + 1e-9), bb[j])
            ask = np.maximum(np.ceil(m * (1.0 + (res + half) * 1e-4) - 1e-9), ba[j])
            sum_q2 += q * q
            sum_abs_q += np.abs(q)
            if strict:
                fb = (q < q_max) & (lo[j] < bid)
                fa = (q > -q_max) & (hi[j] > ask)
            else:
                fb = (q < q_max) & (lo[j] <= bid)
                fa = (q > -q_max) & (hi[j] >= ask)
            if fb.any() or fa.any():
                cash += ask * fa - bid * fb
                notional += ask * fa + bid * fb
                q += fb.astype(np.float64) - fa
                n_fill += fb.astype(np.float64) + fa
                np.maximum(max_abs_q, np.abs(q), out=max_abs_q)
                if record_fills:
                    for mask, side, px in ((fb, 1, bid), (fa, -1, ask)):
                        if mask.any():
                            rec["cfg"].append(cfg_idx[mask])
                            rec["win"].append(np.full(int(mask.sum()), j))
                            rec["side"].append(np.full(int(mask.sum()), side))
                            rec["px_ticks"].append(px[mask].astype(np.int64))
        if s == T - 1 or j == n_win - 1:              # episode 结束：按中间价平仓
            m_end = mid[j + 1] if np.isfinite(mid[j + 1]) else mid[j]
            denom = m0 / tick if n_ok else np.nan
            out["pnl_bps"].append((cash + q * m_end / tick) / denom * 1e4 if n_ok else np.full(C, np.nan))
            out["notional"].append(notional / denom if n_ok else np.zeros(C))
            out["n_fills"].append(n_fill.copy())
            out["q_end"].append(q.copy())
            out["mean_q2"].append(sum_q2 / max(n_ok, 1))
            out["mean_abs_q"].append(sum_abs_q / max(n_ok, 1))
            out["max_abs_q"].append(max_abs_q.copy())
            out["n_ok"].append(n_ok)
            out["episode"].append(j // T)
            q = np.zeros(C)
            cash = np.zeros(C)
            notional = np.zeros(C)
            n_fill = np.zeros(C)
            sum_q2 = np.zeros(C)
            sum_abs_q = np.zeros(C)
            max_abs_q = np.zeros(C)
            n_ok, m0 = 0, np.nan

    episodes = {key: np.array(v) for key, v in out.items()}
    fills = {key: (np.concatenate(v) if v else np.zeros(0, dtype=np.int64)) for key, v in rec.items()}
    return episodes, fills


# ------------------------------------------------------------ markout

def fill_times(fills: dict, grid_ms, tr_ts, tr_px_ticks, tr_side, fill_rule: str = "touch") -> np.ndarray:
    """每笔成交的准确时间：窗口内第一笔打到（或越过）我们报价的主动单的时间戳。"""
    lo_idx = np.searchsorted(tr_ts, grid_ms, side="right")       # 窗口 j 的成交是 [lo_idx[j], lo_idx[j+1])
    out = np.empty(len(fills["win"]), dtype=np.int64)
    strict = fill_rule == "through"
    for i, (j, side, p) in enumerate(zip(fills["win"], fills["side"], fills["px_ticks"])):
        a, b = lo_idx[j], lo_idx[j + 1]
        px, sd = tr_px_ticks[a:b], tr_side[a:b]
        if side > 0:        # 我们的买单：被主动卖单打到
            hit = (sd < 0) & ((px < p) if strict else (px <= p))
        else:
            hit = (sd > 0) & ((px > p) if strict else (px >= p))
        if not hit.any():
            raise RuntimeError("记录了成交，但窗口里找不到对应的主动单")
        out[i] = tr_ts[a + int(np.argmax(hit))]
    return out


def markouts(fill_ts, fill_px, fill_side, book_ts, book_mid, horizons_s=MARKOUT_HORIZONS) -> np.ndarray:
    """每笔成交在之后 h 秒的盈亏（bps）：side·(m_{τ+h} − 成交价)/成交价·10⁴。返回 (笔数, len(horizons))。

    m_{τ+h} 是时间戳 ≤ τ+h 的最后一条报价的中间价。超出当天数据范围的记为 NaN。
    正数 = 成交后价格朝对我们有利的方向走；负数 = 被逆向选择。
    """
    out = np.full((len(fill_ts), len(horizons_s)), np.nan)
    last = book_ts[-1]
    for c, h in enumerate(horizons_s):
        t = fill_ts + int(round(h * 1000))
        i = np.searchsorted(book_ts, t, side="right") - 1
        good = (i >= 0) & (t <= last)
        out[good, c] = fill_side[good] * (book_mid[i[good]] - fill_px[good]) / fill_px[good] * 1e4
    return out
