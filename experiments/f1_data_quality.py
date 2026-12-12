"""F1：数据质量报告。

对每一天的 book 和 trades parquet（保持原始文件顺序）统计：行数、update_id / agg_trade_id 是否
单调、时间戳是否不减、bid ≥ ask 的行数、最长断档等。另外用 side_consistency 检查两张表的时钟和
主动方向的定义能不能互相对上。

运行（约 1 分钟）：
    .venv/bin/python experiments/f1_data_quality.py
输出：results/data_quality.csv，以及终端里的汇总。
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.config import ALL_DAYS, RESULTS, book_path, trades_path  # noqa: E402
from ofml.quality import book_quality, side_consistency, trades_quality  # noqa: E402


def _cols(path, names):
    t = pq.read_table(path, columns=names)
    return [t[n].to_numpy() for n in names]


def one_day(day):
    b = _cols(book_path(day), ["ts", "update_id", "bid_px", "bid_qty", "ask_px", "ask_qty"])
    t = _cols(trades_path(day), ["ts", "agg_id", "px", "qty", "side"])
    rb = book_quality(day, *b)
    rt = trades_quality(day, *t)
    # 对时钟：先把报价按 (ts, update_id) 排好，再和成交对照
    order = np.lexsort((b[1], b[0]))
    rt["side_consistent_frac"] = side_consistency(b[0][order], b[2][order], b[4][order], t[0], t[2], t[4])
    return [rb, rt]


def main():
    missing = [d for d in ALL_DAYS if not (book_path(d).exists() and trades_path(d).exists())]
    if missing:
        sys.exit(f"缺 {len(missing)} 天的 parquet（例如 {missing[0]}）。先运行 data/to_parquet.py")
    with ProcessPoolExecutor(4) as ex:
        rows = [r for pair in ex.map(one_day, ALL_DAYS) for r in pair]
    df = pd.DataFrame(rows).sort_values(["kind", "date"]).reset_index(drop=True)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "data_quality.csv"
    df.to_csv(out, index=False, float_format="%.6g")

    for kind in ("book", "trades"):
        k = df[df.kind == kind]
        print(f"\n## {kind}：{len(k)} 天，共 {k.n_rows.sum():,} 行（单日 {k.n_rows.min():,} ~ {k.n_rows.max():,}）")
        print(f"id 严格递增的天数        {int(k.id_strictly_increasing.sum())}/{len(k)}"
              f"（不递增的行合计 {int(k.n_id_not_increasing.sum()):,}）")
        print(f"时间戳不减的天数          {int(k.ts_nondecreasing.sum())}/{len(k)}"
              f"（倒退的行合计 {int(k.n_ts_decreasing.sum()):,}）")
        print(f"时间戳落在当天之外的行    {int(k.n_outside_day.sum()):,}")
        print(f"价格或数量 ≤ 0 的行       {int(k.n_nonpositive.sum()):,}")
        if kind == "book":
            print(f"bid ≥ ask 的行            {int(k.n_bid_ge_ask.sum()):,}")
            print(f"价差中位数（bps）         {k.median_spread_bps.min():.4f} ~ {k.median_spread_bps.max():.4f}")
        else:
            print(f"agg_trade_id 连续的天数   {int(k.id_contiguous.sum())}/{len(k)}"
                  f"（缺失的 id 合计 {int(k.n_id_missing.sum()):,}）")
            print(f"主动方向与盘口一致的比例  {k.side_consistent_frac.min():.4f} ~ {k.side_consistent_frac.max():.4f}")
        worst = k.loc[k.max_gap_ms.idxmax()]
        print(f"最长断档                  {worst.max_gap_ms / 1000:.1f}s（{worst.max_gap_at} 起）；"
              f"超过 1s 的断档合计 {int(k.n_gaps_gt_1s.sum()):,} 次")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
