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

# Binance USDⓈ-M 合约普通用户的手续费率，单位 bps（1 bps = 0.01%）：maker 0.02%，taker 0.05%。
# 来源：Binance 官网帮助文档 "Binance Futures Fee Structure & Fee Calculations"
#   https://www.binance.com/en/support/faq/detail/360033544231
# 里 USDⓈ-M 一节的算例（"a Regular User's maker fee is 0.02% and ... taker fee is 0.05%"，2026-12-11 查阅）。
# 官网的费率表页面 https://www.binance.com/en/fee/futureFee 当天打开显示 "No records found"，没能直接核对表格。
# 用 BNB 付手续费再打九折；高等级做市商的 maker 费率更低，这里按最保守的普通用户算。
MAKER_FEE_BPS = 2.0
TAKER_FEE_BPS = 5.0


def day_start_ms(day: dt.date) -> int:
    """这一天 UTC 00:00:00 的 Unix 毫秒。"""
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() * 1000)


def book_path(day: dt.date) -> Path:
    return PARQUET / "book" / f"{SYMBOL}-{day.isoformat()}.parquet"


def trades_path(day: dt.date) -> Path:
    return PARQUET / "trades" / f"{SYMBOL}-{day.isoformat()}.parquet"


def features_path(day: dt.date) -> Path:
    return FEATURES / f"{SYMBOL}-{day.isoformat()}.parquet"
