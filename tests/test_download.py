"""data/download.py 的单元测试。全部离线：网络层用假的响应替换。"""
import datetime as dt
import hashlib
import urllib.error

import pytest

from data import download as dl

DAY = dt.date(2023, 11, 4)
NAME = "BTCUSDT-bookTicker-2023-11-04.zip"
PAYLOAD = bytes(range(256)) * 5000          # 1.28 MB，跨过一个 1 MB 的读写块
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


# ------------------------------------------------------------ 假的网络层

class FakeResponse:
    """模仿 urlopen 的返回值：有 status、headers、read(n)，可以当上下文管理器用。

    cut 不为 None 时只给出前 cut 个字节就"断线"，但 Content-Length 仍然报完整长度。
    """

    def __init__(self, body: bytes, status: int = 200, cut=None):
        self.status = status
        self.headers = {"Content-Length": str(len(body))}
        self._body = body if cut is None else body[:cut]
        self._pos = 0

    def read(self, n=-1):
        if n is None or n < 0:
            n = len(self._body) - self._pos
        chunk = self._body[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeServer:
    """按顺序执行一串"剧本"，并记下每次请求带的 Range 头。"""

    def __init__(self, script):
        self.script = list(script)
        self.ranges = []

    def __call__(self, req, timeout):
        rng = req.get_header("Range")
        self.ranges.append(rng)
        start = int(rng[len("bytes="):-1]) if rng else 0
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(start)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)


def http_error(code):
    return urllib.error.HTTPError("http://x", code, "err", {}, None)


# ------------------------------------------------------------ 路径、日期、校验

@pytest.mark.parametrize("market,dtype,expected", [
    ("futures", "bookTicker",
     "https://data.binance.vision/data/futures/um/daily/bookTicker/BTCUSDT/BTCUSDT-bookTicker-2023-11-04.zip"),
    ("futures", "aggTrades",
     "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2023-11-04.zip"),
    ("spot", "bookTicker",
     "https://data.binance.vision/data/spot/daily/bookTicker/BTCUSDT/BTCUSDT-bookTicker-2023-11-04.zip"),
    ("spot", "aggTrades",
     "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2023-11-04.zip"),
])
def test_build_url(market, dtype, expected):
    assert dl.build_url(market, dtype, "BTCUSDT", DAY) == expected


def test_cache_path(tmp_path):
    p = dl.cache_path("futures", "bookTicker", "BTCUSDT", DAY, tmp_path)
    assert p == tmp_path / "futures_um" / "bookTicker" / "BTCUSDT" / NAME
    assert dl.checksum_path(p).name == NAME + ".CHECKSUM"


def test_project_ranges_are_21_and_14_days():
    n = [len(dl.daterange(s, e)) for s, e in dl.PROJECT_RANGES]
    assert n == [21, 14]
    days = dl.daterange("2023-11-01", "2023-11-21")
    assert days[0] == dt.date(2023, 11, 1) and days[-1] == dt.date(2023, 11, 21)


def test_daterange_single_day_and_reversed():
    assert dl.daterange("2024-03-01", "2024-03-01") == [dt.date(2024, 3, 1)]
    with pytest.raises(ValueError):
        dl.daterange("2024-03-02", "2024-03-01")


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(PAYLOAD)
    assert dl.sha256(f) == DIGEST
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert dl.sha256(empty) == hashlib.sha256(b"").hexdigest()


def test_parse_checksum():
    assert dl.parse_checksum(f"{DIGEST}  {NAME}\n", NAME) == DIGEST
    with pytest.raises(ValueError):
        dl.parse_checksum(f"{DIGEST}  other.zip\n", NAME)       # 文件名对不上
    with pytest.raises(ValueError):
        dl.parse_checksum(f"abc123  {NAME}\n", NAME)            # 不是 64 位哈希
    with pytest.raises(ValueError):
        dl.parse_checksum("<html>404</html>", NAME)


# ------------------------------------------------------------ fetch_to_file

def test_fetch_to_file_streams_whole_body(tmp_path, monkeypatch):
    server = FakeServer([lambda start: FakeResponse(PAYLOAD)])
    monkeypatch.setattr(dl, "_open", server)
    dest = tmp_path / "a.part"
    assert dl.fetch_to_file("http://x/a", dest) == len(PAYLOAD)
    assert dest.read_bytes() == PAYLOAD
    assert server.ranges == [None]


def test_fetch_to_file_resumes_after_dropped_connection(tmp_path, monkeypatch):
    cut = 300_000
    server = FakeServer([
        lambda start: FakeResponse(PAYLOAD, cut=cut),                    # 第一次只来了 300 KB
        lambda start: FakeResponse(PAYLOAD[start:], status=206),         # 第二次从断点续传
    ])
    monkeypatch.setattr(dl, "_open", server)
    dest = tmp_path / "a.part"
    dl.fetch_to_file("http://x/a", dest)
    assert dest.read_bytes() == PAYLOAD
    assert server.ranges == [None, f"bytes={cut}-"]


def test_fetch_to_file_restarts_when_server_ignores_range(tmp_path, monkeypatch):
    dest = tmp_path / "a.part"
    dest.write_bytes(b"stale-partial-data")
    server = FakeServer([lambda start: FakeResponse(PAYLOAD, status=200)])   # 不支持 Range，整份重发
    monkeypatch.setattr(dl, "_open", server)
    dl.fetch_to_file("http://x/a", dest)
    assert dest.read_bytes() == PAYLOAD


def test_fetch_to_file_416_discards_part_and_restarts(tmp_path, monkeypatch):
    dest = tmp_path / "a.part"
    dest.write_bytes(PAYLOAD + b"extra")
    server = FakeServer([http_error(416), lambda start: FakeResponse(PAYLOAD)])
    monkeypatch.setattr(dl, "_open", server)
    dl.fetch_to_file("http://x/a", dest)
    assert dest.read_bytes() == PAYLOAD
    assert server.ranges[1] is None


def test_fetch_retries_on_5xx_but_not_on_404(tmp_path, monkeypatch):
    server = FakeServer([http_error(503), lambda start: FakeResponse(PAYLOAD)])
    monkeypatch.setattr(dl, "_open", server)
    dl.fetch_to_file("http://x/a", tmp_path / "a.part")
    assert len(server.ranges) == 2

    server = FakeServer([http_error(404), lambda start: FakeResponse(PAYLOAD)])
    monkeypatch.setattr(dl, "_open", server)
    with pytest.raises(urllib.error.HTTPError):
        dl.fetch_to_file("http://x/b", tmp_path / "b.part")
    assert len(server.ranges) == 1                                  # 404 不重试


def test_fetch_gives_up_after_retries(tmp_path, monkeypatch):
    server = FakeServer([lambda start: FakeResponse(PAYLOAD, cut=0)] * 3)
    monkeypatch.setattr(dl, "_open", server)
    with pytest.raises(dl.IncompleteDownload):
        dl.fetch_to_file("http://x/a", tmp_path / "a.part", retries=2)
    assert len(server.ranges) == 3                                  # 1 次 + 2 次重试


# ------------------------------------------------------------ download_day

def install_remote(monkeypatch, body=PAYLOAD, digest=DIGEST):
    """把 CHECKSUM 和 zip 的获取都换成假的，返回调用记录。"""
    calls = {"checksum": 0, "zip": 0}

    def fake_bytes(url, retries=5, timeout=60):
        assert url.endswith(NAME + ".CHECKSUM")
        calls["checksum"] += 1
        return f"{digest}  {NAME}\n".encode()

    def fake_file(url, dest, retries=5, timeout=60):
        assert url.endswith(NAME)
        calls["zip"] += 1
        dest.write_bytes(body)
        return len(body)

    monkeypatch.setattr(dl, "fetch_bytes", fake_bytes)
    monkeypatch.setattr(dl, "fetch_to_file", fake_file)
    return calls


def test_download_day_ok_then_skip_without_network(tmp_path, monkeypatch):
    calls = install_remote(monkeypatch)
    out, status = dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path)
    assert status == "ok" and out.read_bytes() == PAYLOAD
    assert dl.checksum_path(out).read_text() == f"{DIGEST}  {NAME}\n"      # .CHECKSUM 存在 zip 旁边
    assert not list(out.parent.glob("*.part"))

    out2, status2 = dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path)
    assert (out2, status2) == (out, "skip")
    assert calls == {"checksum": 1, "zip": 1}                              # 第二次没有发任何请求


def test_download_day_checksum_mismatch_raises_and_removes_part(tmp_path, monkeypatch):
    install_remote(monkeypatch, body=PAYLOAD[:-1] + b"\x00")
    with pytest.raises(dl.ChecksumError):
        dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path)
    folder = dl.cache_path("futures", "bookTicker", "BTCUSDT", DAY, tmp_path).parent
    assert not list(folder.glob("*.part"))
    assert not list(folder.glob("*.zip"))                                  # 坏文件不会被当成成品


def test_download_day_redownloads_corrupted_zip(tmp_path, monkeypatch):
    calls = install_remote(monkeypatch)
    out, _ = dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path)
    out.write_bytes(PAYLOAD[:1000])                                        # 本地文件被截断
    _, status = dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path)
    assert status == "ok" and out.read_bytes() == PAYLOAD
    assert calls["zip"] == 2


def test_download_day_existing_zip_without_checksum_file(tmp_path, monkeypatch):
    calls = install_remote(monkeypatch)
    out = dl.cache_path("futures", "bookTicker", "BTCUSDT", DAY, tmp_path)
    out.parent.mkdir(parents=True)
    out.write_bytes(PAYLOAD)
    _, status = dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path)
    assert status == "skip" and calls == {"checksum": 1, "zip": 0}
    assert dl.checksum_path(out).exists()


def test_verify_only_never_touches_network(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("verify_only 不应该联网")

    out = dl.cache_path("futures", "bookTicker", "BTCUSDT", DAY, tmp_path)
    monkeypatch.setattr(dl, "fetch_bytes", boom)
    monkeypatch.setattr(dl, "fetch_to_file", boom)

    with pytest.raises(FileNotFoundError):                                 # 文件不存在
        dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path, verify_only=True)

    out.parent.mkdir(parents=True)
    out.write_bytes(PAYLOAD)
    with pytest.raises(FileNotFoundError):                                 # 没有 .CHECKSUM
        dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path, verify_only=True)

    dl.checksum_path(out).write_text(f"{DIGEST}  {NAME}\n")
    assert dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path,
                           verify_only=True)[1] == "skip"

    out.write_bytes(PAYLOAD[:-1])                                          # 文件坏了
    with pytest.raises(dl.ChecksumError):
        dl.download_day("futures", "bookTicker", "BTCUSDT", DAY, root=tmp_path, verify_only=True)


# ------------------------------------------------------------ main

def test_main_continues_after_failure_and_returns_1(monkeypatch, capsys):
    seen = []

    def fake_day(market, dtype, symbol, day, **kw):
        seen.append((dtype, day.isoformat()))
        if day.day == 2:
            raise dl.ChecksumError("坏了")

        class P:                                    # main 只用到 stat().st_size
            @staticmethod
            def stat():
                class S:
                    st_size = 1_000_000
                return S
        return P, "ok"

    monkeypatch.setattr(dl, "download_day", fake_day)
    rc = dl.main(["--type", "aggTrades", "--start", "2023-11-01", "--end", "2023-11-03"])
    assert rc == 1
    assert [d for _, d in seen] == ["2023-11-01", "2023-11-02", "2023-11-03"]   # 失败后继续下一个
    text = capsys.readouterr().out
    assert "FAIL   BTCUSDT-aggTrades-2023-11-02.zip" in text and "失败 1 个" in text


def test_main_defaults_cover_both_project_ranges(monkeypatch):
    seen = []

    def fake_day(market, dtype, symbol, day, **kw):
        seen.append((market, dtype, symbol, day))
        raise RuntimeError("不真的下载")

    monkeypatch.setattr(dl, "download_day", fake_day)
    assert dl.main([]) == 1
    assert len(seen) == 70
    assert {m for m, *_ in seen} == {"futures"}
    assert sum(t == "bookTicker" for _, t, *_ in seen) == 35


def test_main_requires_start_and_end_together():
    with pytest.raises(SystemExit):
        dl.main(["--start", "2023-11-01"])
