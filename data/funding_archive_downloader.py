"""
Real funding rate downloader via Binance Vision public archive.
从 Binance Vision 公开归档下载真实资金费率。

Bypasses the fapi.binance.com HTTP 451 geo-block (US/some regions) by using
data.binance.vision static CSV archives — typically not region-blocked.

绕过 fapi.binance.com 的 HTTP 451 地理封锁（美国等地区），使用
data.binance.vision 的静态 CSV 归档 —— 通常不被区域封锁。

URL: https://data.binance.vision/data/futures/um/monthly/fundingRate/{SYM}/{SYM}-fundingRate-{YYYY}-{MM}.zip
CSV cols: calc_time, funding_interval_hours, last_funding_rate
Cadence: every 8h (3 records per day per symbol).

Stores to funding_rates.db (same schema as data/funding_fetcher.py) so
load_funding() in that module keeps working.
"""
from __future__ import annotations

import io
import sqlite3
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

DB_PATH: str = str(Path(__file__).resolve().parent.parent / "funding_rates.db")
BASE_URL: str = "https://data.binance.vision/data/futures/um/monthly/fundingRate"

SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
    "UNIUSDT", "ATOMUSDT", "LTCUSDT", "NEARUSDT", "APTUSDT",
    "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT", "AAVEUSDT",
]


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS funding (
            symbol TEXT, ts_ms INTEGER, rate REAL,
            PRIMARY KEY (symbol, ts_ms))
    """)
    conn.commit()
    return conn


def report_gaps(outcomes: dict, *, funding: bool = False) -> bool:
    """Print what is missing. True means a month that should exist failed to download.
    打印缺了什么；该有的月份没下到时返回 True。"""
    months = sorted({ym for records in outcomes.values() for ym in records})
    if not months:
        return False
    # Funding also asks for the current month, which has no monthly file until it ends.
    # 资金费率还会请求当月，当月没过完就没有月度文件。
    current = months.pop() if funding else None
    last = months[-1] if months else None
    unpublished = last is not None and all(
        records[last][1] == "HTTP 404" for records in outcomes.values())
    late_starts = []
    gaps = []
    for symbol, records in outcomes.items():
        errors = {ym: records[ym][1] for ym in months if records[ym][1]}
        if unpublished:
            del errors[last]
        first = min((ym for ym in months if records[ym][0]), default=None)
        if first is None:
            if errors:
                gaps.append(f"{symbol}: no data for any month ({', '.join(sorted(set(errors.values())))})")
            continue
        early = {ym for ym, reason in errors.items() if ym < first and reason == "HTTP 404"}
        if early:
            late_starts.append(f"{symbol} from {first[0]}-{first[1]:02d}")
        gaps += [f"{symbol} {ym[0]}-{ym[1]:02d}: {reason}"
                 for ym, reason in errors.items() if ym not in early]

    print("\n[Archive] Gap summary")
    if late_starts:
        print("  No earlier files, probably not listed yet: " + ", ".join(late_starts))
    if unpublished:
        print(f"  {last[0]}-{last[1]:02d}: 404 for every symbol, probably not published yet.")
    if current:
        print(f"  {current[0]}-{current[1]:02d}: not over yet, so it has no monthly file.")
    if not gaps:
        print("  No unexpected gaps.")
        return False
    print("  Missing data:")
    for gap in gaps:
        print(f"    {gap}")
    print("  Rerun the same command to fill the gaps. "
          + ("Existing records are kept." if funding else "Only missing files will be downloaded."))
    print("  Do not train until the gaps are filled.")
    return True


def fetch_month(symbol: str, year: int, month: int, *, outcomes=None) -> List[Tuple[int, float]]:
    """Returns [(ts_ms, rate), ...] for one (symbol, year, month). Empty on 404 or parse fail."""
    def finish(rows, reason=None):
        if outcomes is not None:
            outcomes[year, month] = len(rows), reason
        elif reason and reason != "HTTP 404":
            print(f"    {symbol} {year}-{month:02d}: {reason}")
        return rows

    url = f"{BASE_URL}/{symbol}/{symbol}-fundingRate-{year}-{month:02d}.zip"
    try:
        data = urllib.request.urlopen(url, timeout=30).read()
    except urllib.error.HTTPError as e:
        return finish([], f"HTTP {e.code}")
    except TimeoutError:
        return finish([], "download timeout")
    except Exception as e:
        if isinstance(getattr(e, "reason", None), TimeoutError):
            return finish([], "download timeout")
        return finish([], f"download failed ({type(e).__name__}: {e})")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            if not names:
                return finish([], "empty ZIP")
            raw = zf.read(names[0])
    except Exception as e:
        return finish([], f"bad ZIP ({e})")
    try:
        csv = raw.decode("utf-8")
        lines = csv.strip().split("\n")
        if len(lines) < 2:
            return finish([], "parse failed: no data rows")
        out: List[Tuple[int, float]] = []
        # header may be "calc_time,funding_interval_hours,last_funding_rate"
        # or older variant; parse by position (ts in col 0, rate in col 2)
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 3:
                continue
            try:
                out.append((int(parts[0]), float(parts[2])))
            except ValueError:
                continue
        if len(out) != len(lines) - 1:
            return finish(out, "parse failed for one or more rows")
        return finish(out)
    except Exception as e:
        return finish([], f"parse failed ({e})")


def generate_year_months(months_back: int) -> List[Tuple[int, int]]:
    now = datetime.now(timezone.utc)
    year_months: List[Tuple[int, int]] = []
    for offset in range(months_back):
        month = now.month - offset
        year = now.year
        while month <= 0:
            month += 12
            year -= 1
        year_months.append((year, month))
    return year_months


def fetch_all(months_back: int = 24, *, fail_on_gaps: bool = False) -> Dict[str, int]:
    conn = init_db()
    year_months = generate_year_months(months_back)
    tasks = [(s, y, m) for s in SYMBOLS for y, m in year_months]
    print(f"[Archive] {len(SYMBOLS)} symbols x {len(year_months)} months = {len(tasks)} files")

    results: Dict[str, int] = {s: 0 for s in SYMBOLS}
    outcomes = {s: {} for s in SYMBOLS}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(fetch_month, s, y, m, outcomes=outcomes[s]): (s, y, m)
                for s, y, m in tasks}
        done = 0
        for f in as_completed(futs):
            sym, _, _ = futs[f]
            pairs = f.result()
            if pairs:
                conn.executemany(
                    "INSERT OR IGNORE INTO funding VALUES (?, ?, ?)",
                    [(sym, ts, r) for ts, r in pairs],
                )
                conn.commit()
                results[sym] += len(pairs)
            done += 1
            if done % 40 == 0 or done == len(tasks):
                total = sum(results.values())
                print(f"  [{done}/{len(tasks)}] {total:,} records")
    conn.close()
    if report_gaps(outcomes, funding=True) and fail_on_gaps:
        raise SystemExit(1)
    return results


if __name__ == "__main__":
    print("Fetching real funding rates from data.binance.vision archive ...")
    t0 = time.time()
    results = fetch_all(months_back=24, fail_on_gaps=True)
    total = sum(results.values())
    n_ok = len([s for s, n in results.items() if n > 0])
    print(f"\n[Done] {time.time()-t0:.1f}s, {total:,} records across {n_ok}/{len(results)} symbols")
    for sym in sorted(results.keys()):
        marker = "OK " if results[sym] > 0 else "---"
        print(f"  [{marker}] {sym:12s} {results[sym]:>6} records")
