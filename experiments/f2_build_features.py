"""F2：对每一天生成格点表（特征 + 目标 + valid），存成 data/features/BTCUSDT-YYYY-MM-DD.parquet。

运行（约 5 分钟；大的那几天一天要占 5 GB 左右内存，所以只开 2 个进程）：
    .venv/bin/python experiments/f2_build_features.py
    .venv/bin/python experiments/f2_build_features.py --force     # 已有的也重算
输出：每天一个 parquet，以及 results/feature_build_summary.csv（每天的样本数、有效比例）。
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ofml.config import ALL_DAYS, RESULTS, features_path  # noqa: E402
from ofml.dataset import build_day_table  # noqa: E402
from ofml.io import load_book, load_trades  # noqa: E402


def one_day(args):
    day, force = args
    out = features_path(day)
    t0 = time.time()
    if out.exists() and not force:
        df = pd.read_parquet(out, columns=["valid", "quote_age_ms"])
        status = "skip"
    else:
        df = build_day_table(load_book(day), load_trades(day), day)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out)
        status = "ok"
    return {"date": day.isoformat(), "status": status, "n_grid": len(df), "n_valid": int(df.valid.sum()),
            "valid_frac": float(df.valid.mean()), "max_quote_age_s": float(df.quote_age_ms.max() / 1000),
            "seconds": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one_day, [(d, a.force) for d in ALL_DAYS]):
            rows.append(r)
            print(f"{r['status']:5s} {r['date']}  有效 {r['n_valid']:,}/{r['n_grid']:,} ({r['valid_frac']:.4%})  "
                  f"最大报价年龄 {r['max_quote_age_s']:.1f}s  {r['seconds']:.0f}s", flush=True)
    df = pd.DataFrame(rows).drop(columns=["status", "seconds"])
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "feature_build_summary.csv", index=False, float_format="%.6g")
    print(f"\n共 {len(df)} 天，{df.n_grid.sum():,} 个格点，其中有效 {df.n_valid.sum():,}"
          f"（{df.n_valid.sum() / df.n_grid.sum():.4%}）")


if __name__ == "__main__":
    main()
