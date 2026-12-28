"""
Task 1: Binance Public Data Archive Downloader.

Downloads historical AggTrades and Klines from data.binance.vision
(Binance's official S3-hosted public data archive).

URL pattern:
  https://data.binance.vision/data/spot/monthly/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{YYYY}-{MM}.zip
  https://data.binance.vision/data/spot/monthly/klines/{SYMBOL}/{interval}/{SYMBOL}-{interval}-{YYYY}-{MM}.zip

Features:
  - asyncio + aiohttp high-concurrency downloads
  - Semaphore-based rate limiting
  - Auto-extract ZIP → CSV → Polars → Parquet
  - Partitioned storage: data_lake/{asset}/{year}/{month}/

WHY monthly-partition parquet + skip-if-exists: the lake is grown
incrementally (6-month initial pull, then backfill_2021.py extended it to
2021+). One parquet per (symbol, month) makes the unit of work idempotent —
reruns skip everything already on disk, so a crashed or interrupted
download resumes for free, and extending the date range never re-downloads
existing months. Only pre-listing and archive-wide latest-month 404s are expected.
为什么用月度分区 parquet + 已存在即跳过：数据湖是增量生长的（先拉 6 个月，
再由 backfill_2021.py 扩到 2021+）。以 (symbol, 月) 为工作单元天然幂等——
重跑自动跳过磁盘上已有的部分，下载中断可零成本续传，扩窗也绝不重复下载。
只有上市前或最新月份所有币都返回 404 才属于预期情况。

NOTE on timestamps: this module stores archive CSVs AS-IS (no unit fix).
Binance Vision switched kline timestamps to microseconds in 2025-01
archives; the ms/µs normalization deliberately lives downstream in
lake_loader.load_klines (C-1 fix) so raw files stay bit-faithful.
时间戳说明：本模块按原样落盘（不修单位）。Binance Vision 2025-01 起归档
时间戳切微秒；ms/µs 归一化刻意放在下游 lake_loader.load_klines（C-1 修复），
保持原始文件与源逐位一致。

任务1：Binance公开数据归档下载器。

从 data.binance.vision（Binance官方S3托管的公开数据归档）下载历史
AggTrades和Klines数据。

功能特性：
  - asyncio + aiohttp 高并发下载
  - 基于信号量的速率限制
  - 自动解压 ZIP → CSV → Polars → Parquet
  - 分区存储：data_lake/{asset}/{year}/{month}/
"""
from __future__ import annotations

import asyncio
import io
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import aiohttp
import polars as pl

if __package__:
    from .funding_archive_downloader import report_gaps
else:
    from funding_archive_downloader import report_gaps

# ---------------------------------------------------------------------------
# Configuration / 配置
# ---------------------------------------------------------------------------

BASE_URL: str = "https://data.binance.vision/data/spot/monthly"
DATA_LAKE: str = str(Path(__file__).resolve().parent.parent / "data_lake")

TOP_20_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
    "UNIUSDT", "ATOMUSDT", "LTCUSDT", "NEARUSDT", "APTUSDT",
    "ARBUSDT", "OPUSDT", "SUIUSDT", "INJUSDT", "AAVEUSDT",
]

# AggTrade CSV columns (per Binance documentation) / AggTrade CSV列定义（按Binance文档）
AGGTRADE_COLS: List[str] = [
    "agg_trade_id", "price", "quantity", "first_trade_id",
    "last_trade_id", "timestamp", "is_buyer_maker", "is_best_match",
]
AGGTRADE_DTYPES: dict = {
    "agg_trade_id": pl.Int64,
    "price": pl.Float64,
    "quantity": pl.Float64,
    "first_trade_id": pl.Int64,
    "last_trade_id": pl.Int64,
    "timestamp": pl.Int64,
    "is_buyer_maker": pl.Boolean,
    "is_best_match": pl.Boolean,
}

KLINE_COLS: List[str] = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "count", "taker_buy_volume",
    "taker_buy_quote_volume", "ignore",
]

SEMAPHORE_LIMIT: int = 5
CHUNK_ROWS: int = 500_000  # process CSV in chunks to avoid OOM / 分块处理CSV以避免内存溢出


# ---------------------------------------------------------------------------
# Download + extract + convert single archive / 下载+解压+转换单个归档文件
# ---------------------------------------------------------------------------

async def download_and_convert(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    url: str,
    symbol: str,
    year: int,
    month: int,
    data_type: str,  # "aggTrades" or "klines"
    interval: str = "5m",
    *,
    outcomes=None,
) -> Tuple[str, int]:
    """
    Download one ZIP from Binance archive, extract CSV, convert to Parquet.
    Returns (parquet_path, n_rows).

    从Binance归档下载一个ZIP文件，解压CSV，转换为Parquet。
    返回 (parquet路径, 行数)。
    """
    def finish(rows, reason=None):
        if outcomes is not None:
            outcomes[year, month] = rows, reason
        elif reason and reason != "HTTP 404":
            print(f"    {url}: {reason}")
        return (parquet_path if rows else ""), rows

    # output path / 输出路径
    part_dir: str = os.path.join(DATA_LAKE, symbol, str(year), f"{month:02d}")
    os.makedirs(part_dir, exist_ok=True)
    out_name: str = f"{data_type}_{interval}.parquet" if data_type == "klines" else f"{data_type}.parquet"
    parquet_path: str = os.path.join(part_dir, out_name)

    # skip if already exists — the idempotence that makes reruns/backfills
    # resumable; readability of the parquet is the "exists" test, so a
    # half-written file from a crash falls through to re-download
    # 已存在即跳过——重跑/回填可续传的幂等性来源；以"parquet 可读"为存在判据，
    # 崩溃留下的半截文件会落入重新下载
    if os.path.exists(parquet_path):
        try:
            existing: pl.DataFrame = pl.read_parquet(parquet_path)
            if existing.height:
                return finish(existing.height)
        except Exception:
            pass  # corrupted, re-download / 文件损坏，重新下载

    async with sem:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                if resp.status != 200:
                    return finish(0, f"HTTP {resp.status}")
                data: bytes = await resp.read()
        except asyncio.TimeoutError:
            return finish(0, "download timeout")
        except Exception as e:
            return finish(0, f"download failed ({type(e).__name__}: {e})")

    # extract CSV from ZIP / 从ZIP中解压CSV
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            csv_names: List[str] = zf.namelist()
            if not csv_names:
                return finish(0, "empty ZIP")
            csv_data: bytes = zf.read(csv_names[0])
    except Exception as e:
        return finish(0, f"bad ZIP ({e})")

    # parse CSV with Polars (streaming for large files) / 用Polars解析CSV（大文件流式处理）
    try:
        if data_type == "aggTrades":
            df: pl.DataFrame = pl.read_csv(
                io.BytesIO(csv_data),
                has_header=False,
                new_columns=AGGTRADE_COLS,
                schema_overrides=AGGTRADE_DTYPES,
                n_threads=2,
            )
            # add derived columns / 添加衍生列
            df = df.with_columns([
                (pl.col("timestamp") * 1000).cast(pl.Datetime("us")).alias("datetime"),
                (pl.col("price") * pl.col("quantity")).alias("notional"),
            ])
        elif data_type == "klines":
            df = pl.read_csv(
                io.BytesIO(csv_data),
                has_header=False,
                new_columns=KLINE_COLS,
                n_threads=2,
            )
            # cast types / 类型转换
            for col in ["open", "high", "low", "close", "volume",
                        "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]:
                df = df.with_columns(pl.col(col).cast(pl.Float64))
            df = df.with_columns([
                pl.col("open_time").cast(pl.Int64),
                pl.col("close_time").cast(pl.Int64),
                pl.col("count").cast(pl.Int64),
            ])
        else:
            return finish(0, f"unknown data type: {data_type}")

        if not df.height:
            return finish(0, "parse failed: no data rows")
    except Exception as e:
        return finish(0, f"parse failed ({e})")

    try:
        # write Parquet with snappy compression / 使用snappy压缩写入Parquet
        df.write_parquet(parquet_path, compression="snappy")
        return finish(df.height)

    except Exception as e:
        return finish(0, f"could not write Parquet ({e})")


# ---------------------------------------------------------------------------
# Orchestrator: download all symbols × months / 调度器：下载所有交易对×月份
# ---------------------------------------------------------------------------

async def download_archive(
    symbols: Optional[List[str]] = None,
    data_type: str = "klines",
    interval: str = "5m",
    months_back: int = 6,
    *,
    fail_on_gaps: bool = False,
) -> dict:
    """
    Download historical data for all symbols × months.
    Returns {symbol: total_rows}.

    下载所有交易对×月份的历史数据。
    返回 {交易对: 总行数}。
    """
    if symbols is None:
        symbols = TOP_20_SYMBOLS

    # generate (year, month) list going back N months / 生成往前推N个月的(年, 月)列表
    now: datetime = datetime.now()
    year_months: List[Tuple[int, int]] = []
    for m_offset in range(1, months_back + 1):
        month: int = now.month - m_offset
        year: int = now.year
        while month <= 0:
            month += 12
            year -= 1
        year_months.append((year, month))

    print(f"[Archive] {len(symbols)} symbols × {len(year_months)} months "
          f"= {len(symbols) * len(year_months)} archives")
    print(f"[Archive] Type: {data_type}, Interval: {interval}")
    print(f"[Archive] Target: {DATA_LAKE}")

    sem: asyncio.Semaphore = asyncio.Semaphore(SEMAPHORE_LIMIT)
    results: dict = {s: 0 for s in symbols}
    outcomes = {s: {} for s in symbols}

    async with aiohttp.ClientSession() as session:
        tasks = []
        for sym in symbols:
            for year, month in year_months:
                if data_type == "klines":
                    url = (f"{BASE_URL}/{data_type}/{sym}/{interval}/"
                           f"{sym}-{interval}-{year}-{month:02d}.zip")
                else:
                    url = (f"{BASE_URL}/{data_type}/{sym}/"
                           f"{sym}-{data_type}-{year}-{month:02d}.zip")
                tasks.append((sym, year, month, url))

        # process in batches to control memory / 分批处理以控制内存
        batch_size: int = 20
        for i in range(0, len(tasks), batch_size):
            batch = tasks[i:i + batch_size]
            coros = [
                download_and_convert(
                    session, sem, url, sym, yr, mo, data_type, interval,
                    outcomes=outcomes[sym],
                )
                for sym, yr, mo, url in batch
            ]
            batch_results = await asyncio.gather(*coros, return_exceptions=True)

            for (sym, yr, mo, url), result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    outcomes[sym][yr, mo] = 0, f"{type(result).__name__}: {result}"
                    continue
                path, n_rows = result
                if n_rows > 0:
                    results[sym] += n_rows

            # progress / 进度
            done: int = min(i + batch_size, len(tasks))
            total_rows: int = sum(results.values())
            print(f"  [{done}/{len(tasks)}] {total_rows:,} rows total")

    # summary / 汇总
    print(f"\n[Archive] Download complete:")
    for sym in sorted(results.keys()):
        if results[sym] > 0:
            print(f"  {sym}: {results[sym]:,} rows")

    if report_gaps(outcomes) and fail_on_gaps:
        raise SystemExit(1)
    return results


# ---------------------------------------------------------------------------
# CLI / 命令行入口
# ---------------------------------------------------------------------------

async def main() -> None:
    print("=" * 65)
    print("  Binance Archive Downloader → Parquet Data Lake")
    print("=" * 65)
    import time
    t0 = time.time()

    # Download 5m klines for 6 months / 下载6个月的5分钟K线数据
    kline_results = await download_archive(
        data_type="klines", interval="5m", months_back=6, fail_on_gaps=True
    )
    total_klines = sum(kline_results.values())
    print(f"\n  Total kline rows: {total_klines:,}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    # Verify data lake structure / 验证数据湖结构
    lake = Path(DATA_LAKE)
    parquet_files = list(lake.rglob("*.parquet"))
    total_size = sum(f.stat().st_size for f in parquet_files)
    print(f"\n  Parquet files: {len(parquet_files)}")
    print(f"  Total size: {total_size / 1e6:.1f} MB")


if __name__ == "__main__":
    asyncio.run(main())
