"""项目里固定不变的东西：路径、日期切分、预测步长。"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "parquet"
FEATURES = ROOT / "data" / "features"          # 每天一个特征 parquet（不进 git）
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SYMBOL = "BTCUSDT"


def _days(start: str, end: str) -> "list[dt.date]":
    a, b = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    return [a + dt.timedelta(i) for i in range((b - a).days + 1)]


# 训练/验证段：所有超参数只在这一段上选。测试段：只在最后评估，不参与任何选择。
TRAIN_DAYS = _days("2023-11-01", "2023-11-21")
TEST_DAYS = _days("2024-03-01", "2024-03-14")
ALL_DAYS = TRAIN_DAYS + TEST_DAYS

HORIZONS = (1, 10, 60)      # 预测步长 h（秒）
WINDOWS = (1, 5, 30)        # 特征回看窗口 w（秒）
DAY_MS = 86_400_000


def day_start_ms(day: dt.date) -> int:
    """这一天 UTC 00:00:00 的 Unix 毫秒。"""
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() * 1000)


def book_path(day: dt.date) -> Path:
    return PARQUET / "book" / f"{SYMBOL}-{day.isoformat()}.parquet"


def trades_path(day: dt.date) -> Path:
    return PARQUET / "trades" / f"{SYMBOL}-{day.isoformat()}.parquet"


def features_path(day: dt.date) -> Path:
    return FEATURES / f"{SYMBOL}-{day.isoformat()}.parquet"
