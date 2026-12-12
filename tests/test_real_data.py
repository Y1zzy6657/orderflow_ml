"""在真实数据上的检查：读进来的报价 bid < ask 恒成立、时间戳单调。

没有下载/转换数据时自动跳过，所以刚克隆仓库的人直接跑 pytest 也能通过。
默认只查两天（最小的一天，和原始文件行序错乱的 2023-11-21）；全部 35 天用
    pytest -m fulldata
（约 2 分钟，每天要把几千万行读进内存）。
"""
import numpy as np
import pandas as pd
import pytest

from ofml.config import ALL_DAYS, RESULTS, book_path, trades_path
from ofml.io import load_book, load_trades

QUICK = {"2023-11-04", "2023-11-21"}
HAVE_DATA = all(book_path(d).exists() and trades_path(d).exists() for d in ALL_DAYS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="没有 parquet 数据（先运行 data/download.py 和 data/to_parquet.py）")


def check_day(day):
    b = load_book(day)
    assert len(b["ts"]) > 1_000_000
    assert (b["bid_px"] < b["ask_px"]).all()                    # bid < ask 恒成立
    assert (np.diff(b["ts"]) >= 0).all()                        # 时间戳单调不减
    assert (b["bid_px"] > 0).all() and (b["bid_qty"] > 0).all() and (b["ask_qty"] > 0).all()
    t = load_trades(day)
    assert (np.diff(t["ts"]) >= 0).all()
    assert set(np.unique(t["side"])) == {-1, 1}
    assert (t["px"] > 0).all() and (t["qty"] > 0).all()


@needs_data
@pytest.mark.parametrize("day", [d for d in ALL_DAYS if d.isoformat() in QUICK], ids=str)
def test_quick_days(day):
    check_day(day)


@needs_data
@pytest.mark.fulldata
@pytest.mark.parametrize("day", [d for d in ALL_DAYS if d.isoformat() not in QUICK], ids=str)
def test_all_other_days(day):
    check_day(day)


@pytest.mark.skipif(not (RESULTS / "data_quality.csv").exists(), reason="还没有生成质量报告")
def test_quality_report_is_complete_and_explains_known_issues():
    df = pd.read_csv(RESULTS / "data_quality.csv")
    assert len(df) == 70 and set(df.kind) == {"book", "trades"}
    assert df.groupby("kind").date.nunique().tolist() == [35, 35]
    assert (df.n_outside_day == 0).all() and (df.n_nonpositive == 0).all()
    book, trades = df[df.kind == "book"], df[df.kind == "trades"]
    assert (book.n_bid_ge_ask == 0).all()
    # 已知问题 1：只有 2023-11-21 的原始文件行序错乱（读取时按 update_id 排序解决）
    assert book.loc[~book.id_strictly_increasing, "date"].tolist() == ["2023-11-21"]
    # 已知问题 2：只有 2024-03-08 有超过 10 秒的报价中断（受影响的格点标为无效）
    assert book.loc[book.max_gap_ms > 10_000, "date"].tolist() == ["2024-03-08"]
    # 成交：每天的 agg_trade_id 都连续，没有丢成交
    assert trades.id_contiguous.all() and trades.ts_nondecreasing.all()
    # 两张表的时钟和主动方向对得上（中断那天除外）
    assert (trades.loc[trades.date != "2024-03-08", "side_consistent_frac"] > 0.99).all()
