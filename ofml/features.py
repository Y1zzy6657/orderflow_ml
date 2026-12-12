"""特征。规则只有一条：格点 t 上的特征只能用时间戳 ≤ t 的数据（无前视）。

做法：先在逐条数据上算出各种累计和（前缀和只依赖它之前的行），再用 searchsorted 找到
"t 时刻为止的最后一行"，窗口 (t-w, t] 上的量就是两个前缀和之差。这样 t 之后的数据无论怎么改，
t 的特征都不变——tests/test_features.py 里有单元测试专门检查这一点。

输入的 book / trades 必须已经按时间排好序（见 ofml/io.py）。时间戳是 Unix 毫秒。
"""
from __future__ import annotations

import numpy as np

FEATURE_NOTES = {
    "ofi": "订单流不平衡（Cont, Kukanov & Stoikov 2014）：买一侧净增加的量 − 卖一侧净增加的量，单位 BTC",
    "tfi": "主动成交净量：主动买的量 − 主动卖的量，单位 BTC",
    "ntr": "成交笔数（aggTrades 行数）",
    "rv": "已实现波动率：窗口内中间价逐次对数变化的平方和再开方，单位 bps",
    "ret": "过去 w 秒的中间价收益，单位 bps（短期动量/反转）",
    "imb": "队列不平衡 (q_b − q_a)/(q_b + q_a)，在 [-1, 1] 内",
    "mpd": "microprice 相对中间价的偏离，单位 bps",
    "spread": "买卖价差，单位 bps",
}


def feature_names(windows=(1, 5, 30)) -> "list[str]":
    return [f"{k}_{w}" for k in ("ofi", "tfi", "ntr", "rv", "ret") for w in windows] + ["imb", "mpd", "spread"]


def ofi_events(bid_px, bid_qty, ask_px, ask_qty) -> np.ndarray:
    """每次一档报价更新对 OFI 的贡献 e_n（第一条没有上一条可比，记 0）。

        e_n = 1{P^b_n ≥ P^b_{n-1}} q^b_n − 1{P^b_n ≤ P^b_{n-1}} q^b_{n-1}
            − 1{P^a_n ≤ P^a_{n-1}} q^a_n + 1{P^a_n ≥ P^a_{n-1}} q^a_{n-1}

    直观含义：买一价上移或买一量增加记为正（买方变强），卖一价下移或卖一量增加记为负。
    """
    e = np.zeros(len(bid_px))
    pb, pb0, qb, qb0 = bid_px[1:], bid_px[:-1], bid_qty[1:], bid_qty[:-1]
    pa, pa0, qa, qa0 = ask_px[1:], ask_px[:-1], ask_qty[1:], ask_qty[:-1]
    e[1:] = (pb >= pb0) * qb - (pb <= pb0) * qb0 - (pa <= pa0) * qa + (pa >= pa0) * qa0
    return e


def _prefix(x: np.ndarray) -> np.ndarray:
    """前缀和，开头补一个 0：P[i] = x[0] + … + x[i-1]。"""
    return np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))


def build_features(book: dict, trades: dict, grid_ms: np.ndarray, windows=(1, 5, 30)) -> "dict[str, np.ndarray]":
    """在每个格点 t 上计算特征。

    book   : dict，含 ts, bid_px, bid_qty, ask_px, ask_qty（按时间排好序）
    trades : dict，含 ts, qty, side（按时间排好序）
    grid_ms: 格点时间（毫秒，升序）
    返回 dict：每个特征一个数组，另有 mid / bid_px / ask_px / quote_age_ms（格点上最新的报价及其年龄）。
    格点之前还没有任何报价、或者回看窗口伸到了第一条报价之前时，对应的值是 NaN。
    """
    ts = book["ts"]
    bid, ask, qb, qa = book["bid_px"], book["ask_px"], book["bid_qty"], book["ask_qty"]
    mid_tick = (bid + ask) / 2

    # 逐条的累计和
    P_ofi = _prefix(ofi_events(bid, qb, ask, qa))
    dlog = np.zeros(len(mid_tick))
    dlog[1:] = np.diff(np.log(mid_tick))
    P_rv = _prefix(dlog ** 2)
    P_tfi = _prefix(trades["side"] * trades["qty"])

    def n_book(t):      # 时间戳 ≤ t 的报价条数（= t 时刻最新一条的下标 + 1）
        return np.searchsorted(ts, t, side="right")

    def n_trades(t):
        return np.searchsorted(trades["ts"], t, side="right")

    nb = n_book(grid_ms)
    has = nb > 0
    last = np.where(has, nb - 1, 0)

    def state(x):       # 格点上"最新的一条报价"的某一列；还没有报价时为 NaN（前向填充，绝不后向填充）
        return np.where(has, x[last], np.nan)

    b, a, q_b, q_a = state(bid), state(ask), state(qb), state(qa)
    mid = (a + b) / 2
    out = {
        "mid": mid, "bid_px": b, "ask_px": a,
        "quote_age_ms": np.where(has, grid_ms - ts[last], np.nan),
        "imb": (q_b - q_a) / (q_b + q_a),
        "mpd": ((a * q_b + b * q_a) / (q_b + q_a) - mid) / mid * 1e4,
        "spread": (a - b) / mid * 1e4,
    }

    nt = n_trades(grid_ms)
    first_ts = ts[0] if len(ts) else np.inf
    for w in windows:
        t_lo = grid_ms - int(w * 1000)
        covered = has & (t_lo >= first_ts)           # 窗口起点不早于第一条报价，窗口才是完整的
        nb_lo, nt_lo = n_book(t_lo), n_trades(t_lo)
        mid_lo = np.where(nb_lo > 0, mid_tick[np.maximum(nb_lo - 1, 0)], np.nan)
        nan = np.where(covered, 0.0, np.nan)
        out[f"ofi_{w}"] = P_ofi[nb] - P_ofi[nb_lo] + nan
        out[f"rv_{w}"] = np.sqrt(np.maximum(P_rv[nb] - P_rv[nb_lo], 0.0)) * 1e4 + nan
        out[f"ret_{w}"] = (mid / mid_lo - 1) * 1e4 + nan
        out[f"tfi_{w}"] = P_tfi[nt] - P_tfi[nt_lo] + nan
        out[f"ntr_{w}"] = (nt - nt_lo).astype(np.float64) + nan
    return out
