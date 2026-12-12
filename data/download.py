"""下载 Binance 公开数据（按日打包的 zip），并用官方 .CHECKSUM 做 SHA-256 校验。

数据来源：https://data.binance.vision （官方公开、免费）。
文件放在 data/cache/ 下，不进 git。只依赖标准库。

用法：
    # 不带日期：下载本项目用到的两段（2023-11-01~21 训练/验证，2024-03-01~14 测试）
    python data/download.py

    # 指定范围
    python data/download.py --market futures --type bookTicker aggTrades \\
        --symbols BTCUSDT --start 2023-11-01 --end 2023-11-21

    # 不联网，只用本地保存的 .CHECKSUM 重新校验（回国后用这个）
    python data/download.py --verify-only

行为：
- 每个 zip 旁边保存一份 .CHECKSUM，之后可以离线校验。
- 本地 zip 和本地 .CHECKSUM 一致就跳过，不发任何请求，可以反复运行。
- 下载先写到 .part，校验通过才改名成 .zip；中断后重跑会从 .part 的末尾续传。
- 单个文件失败不影响其他文件；结束时列出失败项，有失败则退出码为 1。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOST = "https://data.binance.vision"
MARKET_PATH = {"futures": "data/futures/um/daily", "spot": "data/spot/daily"}
MARKET_DIR = {"futures": "futures_um", "spot": "spot"}
DTYPES = ("bookTicker", "aggTrades")
CACHE = Path(__file__).resolve().parent / "cache"
# 本项目选定的两段日期（见 README）
PROJECT_RANGES = (("2023-11-01", "2023-11-21"), ("2024-03-01", "2024-03-14"))

UA = "orderflow-ml-downloader"
CHUNK = 1 << 20  # 每次读写 1 MB


class ChecksumError(RuntimeError):
    """文件的 SHA-256 和官方 .CHECKSUM 不一致。"""


class IncompleteDownload(IOError):
    """连接提前断开，收到的字节数少于 Content-Length。"""


# ------------------------------------------------------------ 路径和日期

def daterange(start: str, end: str) -> list[dt.date]:
    """[start, end] 闭区间内的每一天。"""
    a, b = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    if b < a:
        raise ValueError(f"结束日期 {end} 早于开始日期 {start}")
    return [a + dt.timedelta(i) for i in range((b - a).days + 1)]


def file_name(dtype: str, symbol: str, day: dt.date) -> str:
    return f"{symbol}-{dtype}-{day.isoformat()}.zip"


def build_url(market: str, dtype: str, symbol: str, day: dt.date) -> str:
    return f"{HOST}/{MARKET_PATH[market]}/{dtype}/{symbol}/{file_name(dtype, symbol, day)}"


def cache_path(market: str, dtype: str, symbol: str, day: dt.date, root: Path = CACHE) -> Path:
    return Path(root) / MARKET_DIR[market] / dtype / symbol / file_name(dtype, symbol, day)


def checksum_path(zip_path: Path) -> Path:
    return zip_path.with_name(zip_path.name + ".CHECKSUM")


# ------------------------------------------------------------ 校验

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksum(text: str, name: str) -> str:
    """.CHECKSUM 的内容是一行 "<64 位十六进制>  <文件名>"，返回其中的哈希。"""
    parts = text.split()
    if len(parts) != 2 or parts[1] != name:
        raise ValueError(f"{name}.CHECKSUM 格式不对：{text!r}")
    digest = parts[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"{name}.CHECKSUM 里不是 SHA-256：{parts[0]!r}")
    return digest


def local_expected(zip_path: Path) -> "str | None":
    """本地保存的 .CHECKSUM 里的哈希；没有或者格式不对时返回 None。"""
    ck = checksum_path(zip_path)
    if not ck.exists():
        return None
    try:
        return parse_checksum(ck.read_text(), zip_path.name)
    except ValueError:
        return None


# ------------------------------------------------------------ 网络

def _open(req: urllib.request.Request, timeout: float):
    """单独包一层，测试时可以替换掉。"""
    return urllib.request.urlopen(req, timeout=timeout)


def _retryable(e: Exception) -> bool:
    if isinstance(e, urllib.error.HTTPError):
        return e.code in (408, 429) or e.code >= 500   # 404 之类重试也没用
    return isinstance(e, (urllib.error.URLError, http.client.HTTPException, OSError))


def _with_retries(fn, retries: int, what: str):
    """执行 fn()；遇到网络类错误时等 2^k 秒再试，最多重试 retries 次。"""
    for k in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            if k == retries or not _retryable(e):
                raise
            wait = 2 ** k
            print(f"retry  {what}：{type(e).__name__}: {e}（{wait}s 后第 {k + 1} 次重试）", flush=True)
            time.sleep(wait)


def fetch_bytes(url: str, retries: int = 5, timeout: float = 60) -> bytes:
    """小文件（.CHECKSUM）直接读进内存。"""
    def once():
        with _open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout) as r:
            return r.read()
    return _with_retries(once, retries, url.rsplit("/", 1)[-1])


def fetch_to_file(url: str, dest: Path, retries: int = 5, timeout: float = 60) -> int:
    """把 url 流式写到 dest，返回 dest 的最终大小（字节）。

    dest 已经有内容时用 Range 从末尾续传；服务器不支持续传（返回 200）就从头重写。
    连接中途断开会抛 IncompleteDownload，由重试逻辑接着续传。
    """
    dest = Path(dest)

    def once():
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": UA}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            resp = _open(urllib.request.Request(url, headers=headers), timeout)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:          # .part 比服务器上的文件还长：作废重下
                dest.unlink()
                return once()
            raise
        with resp as r:
            resume = have > 0 and r.status == 206
            length = r.headers.get("Content-Length")
            got = 0
            with open(dest, "ab" if resume else "wb") as f:
                while True:
                    chunk = r.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
            # read(n) 在连接提前断开时不会报错，只会少给数据，所以要自己对一下长度
            if length is not None and got != int(length):
                raise IncompleteDownload(f"收到 {got} 字节，应为 {length} 字节")
        return dest.stat().st_size

    return _with_retries(once, retries, dest.name)


# ------------------------------------------------------------ 下载一天

def download_day(market: str, dtype: str, symbol: str, day: dt.date, root: Path = CACHE,
                 retries: int = 5, timeout: float = 60, verify_only: bool = False) -> "tuple[Path, str]":
    """下载并校验一个日文件。返回 (zip 路径, 状态)，状态是 "skip" 或 "ok"。

    verify_only=True 时不联网：本地 zip 和本地 .CHECKSUM 一致返回 "skip"，否则抛错。
    """
    out = cache_path(market, dtype, symbol, day, root)
    ck = checksum_path(out)
    url = build_url(market, dtype, symbol, day)

    expected = local_expected(out)
    if out.exists() and expected is not None and sha256(out) == expected:
        return out, "skip"
    if verify_only:
        if not out.exists():
            raise FileNotFoundError(f"{out.name} 不存在")
        if expected is None:
            raise FileNotFoundError(f"{ck.name} 不存在或格式不对")
        raise ChecksumError(f"{out.name} 和本地 .CHECKSUM 不一致")

    out.parent.mkdir(parents=True, exist_ok=True)
    text = fetch_bytes(url + ".CHECKSUM", retries, timeout).decode()
    expected = parse_checksum(text, out.name)
    ck.write_text(text)
    if out.exists() and sha256(out) == expected:      # zip 在、但之前没存 .CHECKSUM
        return out, "skip"

    part = out.with_name(out.name + ".part")
    fetch_to_file(url, part, retries, timeout)
    got = sha256(part)
    if got != expected:
        part.unlink()
        raise ChecksumError(f"{out.name} 校验失败：期望 {expected}，得到 {got}")
    part.replace(out)
    return out, "ok"


# ------------------------------------------------------------ 命令行

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="下载 Binance 公开日数据并校验")
    ap.add_argument("--market", choices=sorted(MARKET_PATH), default="futures")
    ap.add_argument("--type", dest="dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    ap.add_argument("--start", help="YYYY-MM-DD；和 --end 一起给，都不给则下载项目用的两段")
    ap.add_argument("--end", help="YYYY-MM-DD（含）")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=60, help="单次连接/读取的超时（秒）")
    ap.add_argument("--verify-only", action="store_true", help="不联网，只用本地 .CHECKSUM 校验")
    a = ap.parse_args(argv)

    if (a.start is None) != (a.end is None):
        ap.error("--start 和 --end 要么都给，要么都不给")
    ranges = [(a.start, a.end)] if a.start else PROJECT_RANGES
    days = [d for s, e in ranges for d in daterange(s, e)]

    done = {"skip": 0, "ok": 0}
    total_bytes = 0
    failed = []
    for dtype in a.dtypes:
        for sym in a.symbols:
            for day in days:
                name = file_name(dtype, sym, day)
                t0 = time.time()
                try:
                    path, status = download_day(a.market, dtype, sym, day, retries=a.retries,
                                                timeout=a.timeout, verify_only=a.verify_only)
                except KeyboardInterrupt:
                    print(f"\n中断于 {name}。已写入的 .part 会保留，重跑时续传。")
                    return 130
                except Exception as e:
                    failed.append(name)
                    print(f"FAIL   {name}  {type(e).__name__}: {e}", flush=True)
                    continue
                size = path.stat().st_size
                done[status] += 1
                total_bytes += size
                if status == "skip":
                    print(f"skip   {name}  {size / 1e6:7.1f} MB（校验通过）", flush=True)
                else:
                    sec = max(time.time() - t0, 1e-9)
                    print(f"ok     {name}  {size / 1e6:7.1f} MB  {sec:5.0f}s  {size / 1e6 / sec:5.1f} MB/s",
                          flush=True)

    print(f"\n合计 {done['skip'] + done['ok']} 个文件校验通过（新下载 {done['ok']}，已有 {done['skip']}），"
          f"共 {total_bytes / 1e9:.2f} GB；失败 {len(failed)} 个。")
    for name in failed:
        print(f"  失败：{name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
