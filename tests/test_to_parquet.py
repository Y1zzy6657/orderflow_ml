"""data/to_parquet.py 的单元测试：自己造小 zip，不依赖真实数据。"""
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data import to_parquet as tp

BOOK_HEADER = "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time"
BOOK_ROWS = [
    "3427877255838,34651.30000000,6.05100000,34651.40000000,1.19100000,1698796800003,1698796800008",
    "3427877255879,34651.30000000,6.05100000,34651.40000000,1.99100000,1698796800004,1698796800013",
    "3427877256142,34651.20000000,0.02000000,34651.40000000,1.99100000,1698796800009,1698796800016",
]
TRADE_HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"
TRADE_ROWS = [
    "1900987669,34651.4,0.258,4244484021,4244484028,1698796805027,false",
    "1900987670,34651.3,0.001,4244484029,4244484029,1698796805055,true",
    "1900987671,34651.4,0.007,4244484030,4244484031,1698796805056,false",
]


def make_zip(path, header, rows):
    lines = ([header] if header else []) + rows
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(path.stem + ".csv", "\n".join(lines) + "\n")
    return path


def test_book_schema_and_values(tmp_path):
    src = make_zip(tmp_path / "BTCUSDT-bookTicker-2023-11-01.zip", BOOK_HEADER, BOOK_ROWS)
    dst = tmp_path / "out" / "book.parquet"
    assert tp.convert(src, dst, "bookTicker") == 3
    t = pq.read_table(dst)
    assert t.schema.names == ["ts", "update_id", "bid_px", "bid_qty", "ask_px", "ask_qty"]
    assert [f.type for f in t.schema] == [pa.int64(), pa.int64()] + [pa.float64()] * 4
    d = t.to_pydict()
    assert d["ts"] == [1698796800003, 1698796800004, 1698796800009]        # transaction_time，不是 event_time
    assert d["update_id"] == [3427877255838, 3427877255879, 3427877256142]
    assert d["bid_px"] == [34651.3, 34651.3, 34651.2]
    assert d["bid_qty"] == [6.051, 6.051, 0.02]
    assert d["ask_px"] == [34651.4] * 3
    assert d["ask_qty"] == [1.191, 1.991, 1.991]
    assert not list(dst.parent.glob("*.tmp"))


def test_trades_schema_and_side(tmp_path):
    src = make_zip(tmp_path / "BTCUSDT-aggTrades-2023-11-01.zip", TRADE_HEADER, TRADE_ROWS)
    dst = tmp_path / "trades.parquet"
    assert tp.convert(src, dst, "aggTrades") == 3
    t = pq.read_table(dst)
    assert t.schema.names == ["ts", "agg_id", "px", "qty", "side"]
    assert t.schema.field("side").type == pa.int8()
    d = t.to_pydict()
    assert d["ts"] == [1698796805027, 1698796805055, 1698796805056]
    assert d["agg_id"] == [1900987669, 1900987670, 1900987671]
    assert d["px"] == [34651.4, 34651.3, 34651.4]
    assert d["qty"] == [0.258, 0.001, 0.007]
    assert d["side"] == [1, -1, 1]              # is_buyer_maker=false → 主动买 +1；true → 主动卖 -1


def test_file_without_header(tmp_path):
    src = make_zip(tmp_path / "BTCUSDT-aggTrades-2020-01-01.zip", None, TRADE_ROWS)
    dst = tmp_path / "trades.parquet"
    assert tp.convert(src, dst, "aggTrades") == 3
    assert pq.read_table(dst).to_pydict()["side"] == [1, -1, 1]


def test_row_order_is_preserved(tmp_path):
    rows = [BOOK_ROWS[2], BOOK_ROWS[0], BOOK_ROWS[1]]                       # 故意打乱
    src = make_zip(tmp_path / "BTCUSDT-bookTicker-2023-11-02.zip", BOOK_HEADER, rows)
    dst = tmp_path / "book.parquet"
    tp.convert(src, dst, "bookTicker")
    assert pq.read_table(dst).to_pydict()["update_id"] == [3427877256142, 3427877255838, 3427877255879]


def test_many_rows_across_blocks(tmp_path):
    """行数多到要分很多块读，检查没有丢行、没有重复。"""
    n = 50_000
    rows = [f"{i},{30000 + i * 0.1:.8f},1.00000000,{30000.1 + i * 0.1:.8f},2.00000000,{1698796800000 + i},{1698796800005 + i}"
            for i in range(n)]
    src = make_zip(tmp_path / "BTCUSDT-bookTicker-2023-11-03.zip", BOOK_HEADER, rows)
    dst = tmp_path / "book.parquet"
    assert tp.convert(src, dst, "bookTicker", block_size=64 << 10) == n
    t = pq.read_table(dst)
    assert t.num_rows == n
    assert np.array_equal(t["update_id"].to_numpy(), np.arange(n))
    assert np.array_equal(t["ts"].to_numpy(), 1698796800000 + np.arange(n))


def test_zip_with_two_members_is_rejected(tmp_path):
    p = tmp_path / "bad.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("a.csv", BOOK_HEADER + "\n")
        zf.writestr("b.csv", BOOK_HEADER + "\n")
    with pytest.raises(ValueError):
        tp.convert(p, tmp_path / "x.parquet", "bookTicker")


def test_parquet_path(tmp_path):
    import datetime as dt
    p = tp.parquet_path("bookTicker", "BTCUSDT", dt.date(2023, 11, 4), tmp_path)
    assert p == tmp_path / "book" / "BTCUSDT-2023-11-04.parquet"
    p = tp.parquet_path("aggTrades", "BTCUSDT", dt.date(2023, 11, 4), tmp_path)
    assert p == tmp_path / "trades" / "BTCUSDT-2023-11-04.parquet"
