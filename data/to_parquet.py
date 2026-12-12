"""把下载好的日 zip（里面是一个 CSV）转成每天一个 parquet。

用法：
    python data/to_parquet.py                 # 项目用到的两段日期，两种数据
    python data/to_parquet.py --start 2023-11-04 --end 2023-11-04 --type aggTrades
    python data/to_parquet.py --force         # 已有的也重新转

输出：data/parquet/book/BTCUSDT-YYYY-MM-DD.parquet 和 data/parquet/trades/…（不进 git）。

字段（两张表的 ts 都是撮合引擎时间，Unix 毫秒）：
    book   : ts, update_id, bid_px, bid_qty, ask_px, ask_qty
    trades : ts, agg_id, px, qty, side      side = +1 主动买（is_buyer_maker = false），-1 主动卖

约定：
- bookTicker 有 transaction_time 和 event_time 两个时间戳，这里只保留 transaction_time：
  aggTrades 只有 transact_time，这样两张表在同一个时钟上。event_time（推送时间）丢弃。
- 保持原始文件里的行顺序，不排序、不删行。顺序和质量问题由 experiments/f1_data_quality.py 如实
  记录，清洗放在读取时（ofml/io.py）。
- 流式转换：从 zip 里一块一块读 CSV、一批一批写 parquet，内存占用和文件大小无关。
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.download import CACHE, PROJECT_RANGES, cache_path, daterange  # noqa: E402

PARQUET = Path(__file__).resolve().parent / "parquet"
KIND_DIR = {"bookTicker": "book", "aggTrades": "trades"}

# 原始 CSV 的列（按文件里的顺序）和类型
CSV_COLUMNS = {
    "bookTicker": [("update_id", pa.int64()), ("best_bid_price", pa.float64()), ("best_bid_qty", pa.float64()),
                   ("best_ask_price", pa.float64()), ("best_ask_qty", pa.float64()),
                   ("transaction_time", pa.int64()), ("event_time", pa.int64())],
    "aggTrades": [("agg_trade_id", pa.int64()), ("price", pa.float64()), ("quantity", pa.float64()),
                  ("first_trade_id", pa.int64()), ("last_trade_id", pa.int64()),
                  ("transact_time", pa.int64()), ("is_buyer_maker", pa.bool_())],
}
SCHEMA = {
    "bookTicker": pa.schema([("ts", pa.int64()), ("update_id", pa.int64()), ("bid_px", pa.float64()),
                             ("bid_qty", pa.float64()), ("ask_px", pa.float64()), ("ask_qty", pa.float64())]),
    "aggTrades": pa.schema([("ts", pa.int64()), ("agg_id", pa.int64()), ("px", pa.float64()),
                            ("qty", pa.float64()), ("side", pa.int8())]),
}


def parquet_path(dtype: str, symbol: str, day: dt.date, root: Path = PARQUET) -> Path:
    return Path(root) / KIND_DIR[dtype] / f"{symbol}-{day.isoformat()}.parquet"


def _transform(batch: pa.RecordBatch, dtype: str) -> pa.RecordBatch:
    """把一批原始列改成统一的列名和类型。"""
    col = batch.column
    names = batch.schema.names
    get = lambda name: col(names.index(name))  # noqa: E731
    if dtype == "bookTicker":
        arrays = [get("transaction_time"), get("update_id"), get("best_bid_price"), get("best_bid_qty"),
                  get("best_ask_price"), get("best_ask_qty")]
    else:
        # is_buyer_maker = true：买方是挂单方，所以主动方是卖方，side = -1
        side = pc.if_else(get("is_buyer_maker"), pa.scalar(-1, pa.int8()), pa.scalar(1, pa.int8()))
        arrays = [get("transact_time"), get("agg_trade_id"), get("price"), get("quantity"), side]
    return pa.RecordBatch.from_arrays(arrays, schema=SCHEMA[dtype])


def convert(zip_path: Path, out_path: Path, dtype: str, block_size: int = 32 << 20) -> int:
    """把一个日 zip 转成 parquet，返回行数。先写 .tmp，成功后再改名。"""
    zip_path, out_path = Path(zip_path), Path(out_path)
    cols = CSV_COLUMNS[dtype]
    names = [n for n, _ in cols]
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        if len(members) != 1:
            raise ValueError(f"{zip_path.name} 里应该只有一个文件，实际是 {members}")
        with zf.open(members[0]) as f:
            has_header = not f.read(1).isdigit()      # 有的年份的文件不带表头
        read_opts = pacsv.ReadOptions(block_size=block_size, column_names=None if has_header else names)
        conv_opts = pacsv.ConvertOptions(column_types=dict(cols), include_columns=names)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        rows = 0
        with zf.open(members[0]) as f:
            reader = pacsv.open_csv(f, read_options=read_opts, convert_options=conv_opts)
            with pq.ParquetWriter(tmp, SCHEMA[dtype], compression="zstd") as writer:
                for batch in reader:
                    if batch.num_rows:
                        writer.write_batch(_transform(batch, dtype))
                        rows += batch.num_rows
    tmp.replace(out_path)
    return rows


def _job(args):
    dtype, symbol, day, force = args
    src = cache_path("futures", dtype, symbol, day)
    dst = parquet_path(dtype, symbol, day)
    if not src.exists():
        return dtype, day, "missing", 0, 0.0
    if dst.exists() and not force:
        return dtype, day, "skip", pq.ParquetFile(dst).metadata.num_rows, 0.0
    t0 = time.time()
    rows = convert(src, dst, dtype)
    return dtype, day, "ok", rows, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="日 zip → 日 parquet")
    ap.add_argument("--type", dest="dtypes", nargs="+", choices=sorted(KIND_DIR), default=["aggTrades", "bookTicker"])
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if (a.start is None) != (a.end is None):
        ap.error("--start 和 --end 要么都给，要么都不给")
    ranges = [(a.start, a.end)] if a.start else PROJECT_RANGES
    days = [d for s, e in ranges for d in daterange(s, e)]
    jobs = [(t, a.symbol, d, a.force) for t in a.dtypes for d in days]

    bad = 0
    total_rows = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for dtype, day, status, rows, sec in ex.map(_job, jobs):
            total_rows += rows
            if status == "missing":
                bad += 1
                print(f"MISS   {dtype} {day}  找不到 zip（先运行 data/download.py）", flush=True)
            else:
                size = parquet_path(dtype, a.symbol, day).stat().st_size / 1e6
                print(f"{status:6s} {dtype:10s} {day}  {rows:>11,} 行  {size:7.1f} MB  {sec:5.1f}s", flush=True)
    print(f"\n共 {len(jobs) - bad} 个 parquet，{total_rows:,} 行；缺 {bad} 个。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
