"""预测目标：未来 h 秒的中间价收益（bps）。

    r_{t,h} = 10^4 · (m_{t+h} / m_t − 1)

m 是格点上前向填充的中间价。目标当然要用到 t 之后的数据，但只用到 t+h 为止；
一天最后 h 秒的格点没有目标（NaN），不跨日拼接。
"""
from __future__ import annotations

import numpy as np


def future_return_bps(mid: np.ndarray, steps: int) -> np.ndarray:
    """mid 是等间隔格点上的中间价，steps = h / Δ。返回 r[j] = 1e4·(mid[j+steps]/mid[j] − 1)。"""
    if steps < 1:
        raise ValueError("steps 必须 ≥ 1")
    r = np.full(len(mid), np.nan)
    if steps < len(mid):
        r[:-steps] = (mid[steps:] / mid[:-steps] - 1) * 1e4
    return r


def build_targets(mid: np.ndarray, dt_ms: int, horizons=(1, 10, 60)) -> "dict[str, np.ndarray]":
    out = {}
    for h in horizons:
        steps, rem = divmod(int(h * 1000), dt_ms)
        if rem:
            raise ValueError(f"h = {h}s 不是格点步长 {dt_ms}ms 的整数倍")
        out[f"r_{h}"] = future_return_bps(mid, steps)
    return out
