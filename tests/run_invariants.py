"""
Invariant regression tests (ROADMAP 2026-07-13, cross-cutting).
不变量回归测试。Run BEFORE changing any shared module:

    python tests/run_invariants.py

WHY invariants rather than coverage: both historical result-invalidating
bugs (v11.1 random weights, C-1 us-timestamp corruption) were SILENT
failures that ordinary unit coverage would have blessed — the code ran fine,
the numbers were garbage. Each test therefore pins one FAILURE MODE to a
loud assertion; the ledger tests (T4-T6) assert against hand-derived
ANALYTIC values, never snapshots of current output, so the suite survives
refactors and only breaks when semantics break:

  T1  timestamp-unit golden test (us CSV -> exact hourly bar count)
      -> the C-1 class: ms/us mixing turned 97% of "1h bars" into 5m bars
  T2  no-lookahead (noise after t must not change factors at <= t)
      -> the lookahead class; also the invariant that legitimizes causal
         missed-day backfill (slice [:i+1] == truncated recompute)
  T3  checkpoint fingerprint (skip if absent / 无权重时跳过)
      factor-list resolution + tamper detection
      -> the v11.1 class: plausible inference on wrong weights / scrambled
         factor channels (M-2)
  T4  ledger conservation: basket/carry/combo bookkeeping vs analytic values
  T5  ledger conservation: ContinuousBook (O2) vs analytic GP values
  T6  upsert idempotence / gap handling / cumulative-chain telescoping
      -> integrity of the pre-registered September evidence ledgers
  T7  power admission (2026-09-24): a new trial whose declared effect
      cannot reach t >= 2 in its declared window cannot enter the registry
      -> the September class: 60/90-day gates judged on SR < 1 strategies
         and could never have confirmed anything (FALSIFICATION §5)
  T8  monthly gaps, CLI exit and cached rerun / 行情缺月、退出码与续传
  T9  funding gaps and stored rows / 资金费率缺月与入库
  T10 dry run reads an old ledger without migration / 试跑读取旧账本但不迁移
  T11 dry run creates no ledger / 试跑不建库
  T12 all exchanges offline / 交易所全部连接失败
  T13 no usable bars after connecting / 已连接但没有可用行情

All DB tests run on throwaway temp files — the live paper_daily.db is never
touched. No pytest dependency; plain asserts; exit code 1 on any failure.
中文：每条不变量对应一类历史致命故障（共性=静默失败）；账本断言用解析值
而非输出快照，重构不误报、语义坏才报；全部用临时库，绝不碰线上账本。
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import sqlite3
import sys
import tempfile
import traceback
import zipfile
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import SkipTest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import polars as pl
import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
os.chdir(BASE)

import factors as _  # noqa: F401
from factors.base import FactorRegistry
from data.lake_loader import load_klines


def t1_timestamp_golden():
    """ms + us mixed archives -> normalized ms, exact 1h bucket count.

    Golden reconstruction of the C-1 incident: one ms day (2024/12) plus one
    us day (2025/01), exactly mirroring Binance Vision's 2025-01 unit switch.
    Before the fix, `// 3_600_000` bucketed us rows into 3.6-second bins and
    every 5m bar became its own "1h bar" — silently, with plausible output.
    Asserts the loader normalizes units AND the aggregation yields exactly
    48 hourly buckets of 12 bars each (counts, not distributions: a unit bug
    cannot hide in an exact-count golden).
    复刻 C-1 事故的最小黄金样本：ms/µs 各一天，断言归一化后恰好 48 个
    1h 桶、每桶 12 根——精确计数让单位 bug 无处遁形。"""
    with tempfile.TemporaryDirectory() as tmp:
        base_ms = 1_700_000_000_000 - (1_700_000_000_000 % 3_600_000)  # hour-aligned
        day = 24 * 12  # 288 five-minute bars / 一天288根5m
        for sub, unit, day_off in (("2024/12", 1, 0), ("2025/01", 1000, 1)):
            rows = []
            for i in range(day):
                ts_ms = base_ms + day_off * 86_400_000 + i * 300_000
                rows.append({"open_time": ts_ms * unit, "open": 1.0, "high": 2.0,
                             "low": 0.5, "close": 1.5, "volume": 10.0})
            d = Path(tmp) / "TESTUSDT" / sub
            d.mkdir(parents=True)
            pl.DataFrame(rows).write_parquet(d / "klines_5m.parquet")

        df = load_klines("TESTUSDT", data_lake=tmp)
        assert df.height == 2 * day, f"row count {df.height} != {2*day}"
        assert int(df["open_time"].max()) < 10 ** 14, "us timestamps not normalized"
        assert df["open_time"].is_sorted(), "not sorted after normalization"
        agg = df.with_columns((pl.col("open_time") // 3_600_000).alias("h")) \
                .group_by("h").len()
        assert agg.height == 48, f"1h buckets {agg.height} != 48 (golden)"
        assert (agg["len"] == 12).all(), "each hour must contain exactly 12 bars"


def t2_no_lookahead():
    """Replacing data AFTER t with noise must not change factors at <= t.

    Sweeps the ENTIRE registered factor stack (incl. the funding extra) in
    one shot instead of auditing factors one by one: any future-dependent
    primitive anywhere in the pipeline moves some value at <= t0. This is
    also the invariant that makes missed-day backfill honest — backfilled
    scores are computed by slicing rows [:i+1], which equals a true
    historical run ONLY if every factor is causal.
    一次性扫全因子栈的自动化前视检测：t 之后换噪声、t 之前必须逐位不变。
    补课打分的合法性（切片=截断重算）正建立在这条不变量上。"""
    g = torch.Generator().manual_seed(7)
    n, t0 = 400, 300
    c = (torch.randn(n, generator=g) * 0.01 + 1).cumprod(0) * 100
    o = c * (1 + torch.randn(n, generator=g) * 0.001)
    h = torch.maximum(o, c) * 1.001
    l = torch.minimum(o, c) * 0.999
    v = torch.rand(n, generator=g) * 1000 + 1
    fu = torch.randn(n, generator=g) * 1e-4
    names = FactorRegistry.list_factors()

    f1 = FactorRegistry.build_tensor(names, o, h, l, c, v,
                                     zscore_window=48, extras={"funding": fu})

    g2 = torch.Generator().manual_seed(999)
    def scramble(x):
        y = x.clone()
        y[t0 + 1:] = torch.rand(n - t0 - 1, generator=g2) * 500 + 1
        return y
    f2 = FactorRegistry.build_tensor(
        names, scramble(o), scramble(h), scramble(l), scramble(c), scramble(v),
        zscore_window=48, extras={"funding": scramble(fu)})

    diff = (f1[:t0 + 1] - f2[:t0 + 1]).abs().max().item()
    assert diff < 1e-5, (
        f"LOOKAHEAD DETECTED: factors at <= t changed by {diff:.2e} "
        f"when only future data was modified")


def t3_checkpoint_fingerprint():
    """Factor-list resolution must match the ckpt and fail loudly on tamper.

    Guards the v11.1 failure class: paper trading ran 12 days on RANDOM
    weights because initialization silently proceeded — and its cousin M-2,
    where a plausible-but-wrong factor list silently scrambles every input
    channel (v11 ckpts once stored 21 names for a 17-factor model). Asserts
    the production ckpt resolves cleanly against the registry AND that a
    tampered ckpt (count matching neither saved names nor fallback) raises
    instead of guessing.
    锁定 v11.1 类故障：因子清单必须与 ckpt 精确对账，对不上要炸而不是猜——
    静默错位会污染全部输入通道却照常出“像样”的信号。"""
    from run_paper_daily import _resolve_factor_names, load_checkpoint
    ckpt_path = BASE / "checkpoints" / "v13_production.pt"
    if not ckpt_path.exists():
        raise SkipTest("checkpoints/v13_production.pt is missing")
    ckpt = load_checkpoint(ckpt_path, torch.device("cpu"))
    names = _resolve_factor_names(ckpt)
    assert len(names) == int(ckpt["n_factors"]), "factor count mismatch"
    assert names == ckpt["factor_names"], "resolved names differ from ckpt"
    registered = set(FactorRegistry.list_factors())
    assert set(names) <= registered, "ckpt references unregistered factors"

    tampered = dict(ckpt)
    tampered["n_factors"] = 18  # matches neither saved list nor fallback / 两边都对不上
    tampered["factor_names"] = None
    try:
        _resolve_factor_names(tampered)
        raise AssertionError("tampered ckpt did NOT raise")
    except RuntimeError:
        pass


def t4_ledger_conservation():
    """Bookkeeping must reproduce analytic values exactly (1e-9).

    The scenario is engineered so every number is derivable by hand (flat
    100.0 closes, +2%/-1% legs, constant funding rate -> accrual = 3*rate):
    asserting analytic values rather than snapshots is what lets this test
    survive refactors — it pinned the Phase 1 extraction of basket_step/
    carry_step into sleeves.PortfolioBook as bit-for-bit equivalent. Covers
    first-day init, a no-change mark, frozen-day compounding, and a band
    exit with its 2-slot cost.
    场景全部可手算（解析值而非快照），因此重构不误报——Phase 1 把记账抽入
    共享 PortfolioBook 时靠本测试锁定逐位一致；覆盖建仓/无变动/冻结复利/
    出带换槽四种记账日。"""
    from run_paper_daily import (init_db, basket_step, carry_step, combo_step,
                                 EST_COST_BPS)
    syms = [f"A{i:02d}" for i in range(1, 21)]
    ckpt = {"basket_k": 3, "enter_band": 3, "exit_band": 6}
    HOUR = 3_600_000
    t0 = 1_700_000_000_000 - (1_700_000_000_000 % HOUR)
    n_bars = 200
    ts = np.array([t0 + i * HOUR for i in range(n_bars)], dtype=np.int64)
    feats = {s: {"ts": ts} for s in syms}
    rate = 8e-4  # constant funding on every asset / 恒定费率便于解析
    funding = {s: torch.full((n_bars,), rate) for s in syms}

    scores = {s: float(20 - i) for i, s in enumerate(syms)}  # A01 best .. A20 worst
    close1 = {s: 100.0 for s in syms}

    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "t4.db")
        conn = init_db(db)

        # day1: init / 首日建仓
        b1 = basket_step(conn, "2026-01-01", scores, close1, ckpt, "test", frozen=False)
        assert sorted(b1["long"]) == ["A01", "A02", "A03"]
        assert sorted(b1["short"]) == ["A18", "A19", "A20"]
        c1 = carry_step(conn, "2026-01-01", scores, close1, int(ts[100]),
                        funding, feats, frozen=False)
        assert c1.get("first")

        # day2: longs +2%, shorts -1%, no rank change / 多头+2%空头-1%排名不变
        close2 = dict(close1)
        for s in ("A01", "A02", "A03"):
            close2[s] = 102.0
        for s in ("A18", "A19", "A20"):
            close2[s] = 99.0
        b2 = basket_step(conn, "2026-01-02", scores, close2, ckpt, "test", frozen=False)
        assert abs(b2["long_ret"] - 0.02) < 1e-9
        assert abs(b2["short_ret"] - 0.01) < 1e-9
        assert abs(b2["port_ret"] - 0.015) < 1e-9
        assert b2["slot_changes"] == 0 and b2["cost_est"] == 0.0
        assert abs(b2["cumulative_ret"] - 0.015) < 1e-9

        # carry day2: 24 bars between marks -> accrual = 24*rate/8 = 3*rate
        # 两mark间24根bar，计提=3*rate；多头付、空头收
        acc = 24 * rate / 8.0
        c2 = carry_step(conn, "2026-01-02", scores, close2, int(ts[124]),
                        funding, feats, frozen=False)
        assert abs(c2["long_ret"] - (0.02 - acc)) < 1e-9
        assert abs(c2["short_ret"] - (0.01 + acc)) < 1e-9
        assert abs(c2["funding_pnl"] - (0.5 * (-acc) + 0.5 * acc)) < 1e-9

        # combo day2 = mean of the two nets / 组合=两净值均值
        co2 = combo_step(conn, "2026-01-02")
        expect = 0.5 * b2["port_ret"] + 0.5 * c2["port_ret"]
        assert abs(co2["combo_ret"] - expect) < 1e-9
        assert abs(co2["cumulative_ret"] - expect) < 1e-9

        # day3 frozen (backfill): longs +1%, cumulative compounds / 冻结日复利
        close3 = dict(close2)
        for s in ("A01", "A02", "A03"):
            close3[s] = close2[s] * 1.01
        b3 = basket_step(conn, "2026-01-03", scores, close3, ckpt, "test", frozen=True)
        assert b3["slot_changes"] == 0
        assert abs(b3["port_ret"] - 0.005) < 1e-9
        assert abs(b3["cumulative_ret"] - ((1.015) * (1.005) - 1)) < 1e-9

        # day4: A03 falls to rank 7 -> exits, A04 enters; cost = 2 slots
        # A03跌出exit band被A04替换，2个槽位成本
        scores4 = dict(scores)
        scores4["A03"] = 13.5  # between A07(14) and A08(13) -> rank 7 / 排名第7
        close4 = dict(close3)
        b4 = basket_step(conn, "2026-01-04", scores4, close4, ckpt, "test", frozen=False)
        assert sorted(b4["long"]) == ["A01", "A02", "A04"], b4["long"]
        assert b4["slot_changes"] == 2
        expect_cost = 2 * (0.5 / 3) * (EST_COST_BPS / 10000.0)
        assert abs(b4["cost_est"] - expect_cost) < 1e-12
        conn.close()


def t5_continuous_book_conservation():
    """ContinuousBook (O2 sleeve ledger) must match analytic GP values.

    Same analytic-values philosophy as T4, for the v14 continuous-weight
    ledger: the GP recursion w' = (1-tau)w + tau*target has closed-form
    turnover (tau on the ramp day, tau*(1-tau) the next flat day), so the
    ledger's turnover/cost/cum chain is asserted against those exact
    numbers. Guards the ramp-from-zero start that matches the gated
    backtest, frozen-day zero-turnover, and cost = |dw| x 8bps.
    GP 递推有闭式换手（首日 tau、次日 tau(1-tau)），账本必须精确复现；
    锁定从零爬坡、冻结日零换手与 |Δw|×8bps 成本口径。"""
    from run_paper_daily import init_db
    from sleeves import ContinuousBook
    syms = [f"A{i:02d}" for i in range(1, 17)]
    scores = {s: float(16 - i) for i, s in enumerate(syms)}
    close1 = {s: 100.0 for s in syms}
    tau, bps = 0.2, 8.0

    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(os.path.join(tmp, "t5.db"))
        book = ContinuousBook("o2_state", "o2_pnl", cost_bps=bps, tau=tau)

        # day1: GP ramp from zero -> w = tau*target, turnover = tau (gross 1)
        # 首日从零起步：w=tau*target，换手=tau
        r1 = book.step(conn, "2026-01-01", scores, close1, 1000, frozen=False)
        assert r1.get("first")
        assert abs(r1["turnover"] - tau) < 1e-9
        assert abs(sum(abs(x) for x in r1["weights"].values()) - tau) < 1e-9

        # day2: flat prices, same scores -> port 0, turnover = tau*(1-tau)
        # 次日价格持平同打分：收益0，换手=tau(1-tau)
        r2 = book.step(conn, "2026-01-02", scores, close1, 2000, frozen=False)
        assert abs(r2["port_ret"]) < 1e-12
        assert abs(r2["turnover"] - tau * (1 - tau)) < 1e-9
        expect_cost = tau * (1 - tau) * bps / 10000.0
        assert abs(r2["cost_est"] - expect_cost) < 1e-12
        assert abs(r2["cumulative_ret"] - (-expect_cost)) < 1e-12

        # day3 frozen: +1% on every positive-weight asset -> port = sum(w+)*1%
        # 冻结日：正权重资产+1%
        w2 = r2["weights"]
        close3 = {s: (101.0 if w2[s] > 0 else 100.0) for s in syms}
        r3 = book.step(conn, "2026-01-03", scores, close3, 3000, frozen=True)
        pos_gross = sum(x for x in w2.values() if x > 0)
        assert abs(r3["port_ret"] - pos_gross * 0.01) < 1e-12
        assert r3["turnover"] == 0.0
        conn.close()


def t6_orchestration_upsert_and_chain():
    """Same-day rerun idempotence, multi-day gaps, and cumulative-chain
    telescoping — the evidence-integrity semantics the September gate
    depends on: a rerun must UPSERT one row recomputed from yesterday (not
    duplicate or compound on itself), a gap must record its true n_days and
    compound once, and every stored cum must equal the running product of
    stored nets — so the ledger can be audited end-to-end at gate time.
    同日重跑幂等（单行、从昨日重算）、跨日 gap 记真实天数且单次复利、
    存储的 cum 恒等于净收益连乘——九月裁决时账本可全程复核。"""
    from run_paper_daily import init_db, basket_step
    syms = [f"A{i:02d}" for i in range(1, 21)]
    ckpt = {"basket_k": 3, "enter_band": 3, "exit_band": 6}
    scores = {s: float(20 - i) for i, s in enumerate(syms)}

    def closes(mult_long):
        c = {s: 100.0 for s in syms}
        for s in ("A01", "A02", "A03"):
            c[s] = 100.0 * mult_long
        return c

    with tempfile.TemporaryDirectory() as tmp:
        conn = init_db(os.path.join(tmp, "t6.db"))
        basket_step(conn, "2026-01-01", scores, closes(1.00), ckpt, "t", False)

        # late run writes day2 with +1%, then same-day rerun revises to +3%:
        # must UPSERT (single row), recomputed from day1 closes / 同日重跑幂等
        basket_step(conn, "2026-01-02", scores, closes(1.01), ckpt, "t", False)
        r2 = basket_step(conn, "2026-01-02", scores, closes(1.03), ckpt, "t", False)
        n_rows = conn.execute(
            "SELECT COUNT(*) FROM basket_pnl WHERE date='2026-01-02'").fetchone()[0]
        assert n_rows == 1, "same-day rerun duplicated the pnl row"
        assert abs(r2["long_ret"] - 0.03) < 1e-9, "rerun did not recompute from day1"

        # 3-day gap: n_days recorded, chain compounds once / 跨日gap单次复利
        r5 = basket_step(conn, "2026-01-05", scores, closes(1.03 * 1.02),
                         ckpt, "t", False)
        assert r5["n_days"] == 3
        assert abs(r5["long_ret"] - 0.02) < 1e-9

        # telescoping: stored cum == product of stored nets / 复利链守恒
        rows = conn.execute(
            "SELECT port_ret, cost_est, cumulative_ret FROM basket_pnl "
            "ORDER BY date").fetchall()
        acc = 1.0
        for port, cost, cum in rows:
            acc *= (1 + port - cost)
            assert abs(cum - (acc - 1)) < 1e-9, "cumulative chain broken"
        conn.close()


def t7_power_admission():
    """T7: register_trial refuses underpowered NEW trials; legacy names
    stay idempotent. Runs on a throwaway registry — trials.json untouched.
    T7：新试验须过功效准入；已登记的名字保持幂等。临时登记表，不碰 trials.json。"""
    from tools import validation_stats as vs
    orig = vs.TRIALS_PATH
    with tempfile.TemporaryDirectory() as d:
        vs.TRIALS_PATH = Path(d) / "trials.json"
        try:
            vs.TRIALS_PATH.write_text(json.dumps(
                {"historical_base": 56, "trials": [{"name": "legacy", "ts": "x",
                                                    "meta": {}}]}),
                encoding="utf-8")
            # legacy name without power params: idempotent no-op, no error
            vs.register_trial("legacy")
            assert vs.dsr_n_trials() == 57
            # new name, no declaration -> refused
            try:
                vs.register_trial("new_undeclared")
                raise AssertionError("undeclared new trial was admitted")
            except ValueError:
                pass
            # v13's own numbers (SR 0.806 over 1.50y, t = 0.99) -> refused
            try:
                vs.register_trial("v13_like", effect_sr_ann=0.806,
                                  window_years=1.5)
                raise AssertionError("underpowered trial was admitted")
            except ValueError as e:
                assert "underpowered" in str(e)
            # ... unless explicitly marked exploratory; then COUNTED
            vs.register_trial("v13_like", effect_sr_ann=0.806, window_years=1.5,
                              underpowered_reason="exploratory, never deployed")
            # adequately powered: SR 1.5 over 2y -> t = 2.12, admitted
            vs.register_trial("powered", effect_sr_ann=1.5, window_years=2.0)
            assert vs.dsr_n_trials() == 59
            reg = json.loads(vs.TRIALS_PATH.read_text(encoding="utf-8"))
            by = {t["name"]: t for t in reg["trials"]}
            assert abs(by["v13_like"]["power"]["expected_t"]
                       - 0.806 * 1.5 ** 0.5) < 1e-12
            assert by["v13_like"]["power"]["underpowered_reason"]
            assert by["powered"]["power"]["underpowered_reason"] is None
        finally:
            vs.TRIALS_PATH = orig


def _archive_bytes(csv):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data.csv", csv)
    return buf.getvalue()


def t8_archive_gaps():
    from data import archive_downloader as ad
    good = _archive_bytes("1000,1,2,1,2,10,2000,20,3,4,5,0\n")
    errors = {("AAA", "03"): 503, ("BBB", "03"): TimeoutError(),
              ("AAA", "04"): b"bad zip", ("BBB", "04"): _archive_bytes("bad\n"),
              ("AAA", "05"): 404}
    requests = []

    def get(url, timeout):
        sym, month = url.split("/")[-3], url[-6:-4]
        requests.append((sym, month))
        value = errors.get((sym, month), 404 if month in ("01", "06") else good)
        if isinstance(value, Exception):
            raise value
        response = MagicMock()
        response.__aenter__.return_value = response
        response.status = value if isinstance(value, int) else 200
        response.read = AsyncMock(return_value=value)
        return response

    def run():
        with redirect_stdout(io.StringIO()) as out:
            try:
                asyncio.run(ad.main())
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue().lower()

    with tempfile.TemporaryDirectory() as tmp, patch.object(ad, "DATA_LAKE", tmp), \
            patch.object(ad, "TOP_20_SYMBOLS", ["AAA", "BBB"]), \
            patch.object(ad, "datetime") as clock, \
            patch.object(ad.aiohttp.ClientSession, "get", side_effect=get):
        clock.now.return_value = datetime(2026, 7, 1)
        code, log = run()
        assert code == 1, log
        for sym, month, reason in (("aaa", "03", "503"), ("bbb", "03", "timeout"),
                                   ("aaa", "04", "zip"), ("bbb", "04", "parse"),
                                   ("aaa", "05", "404")):
            assert any(sym in line and f"2026-{month}" in line and reason in line
                       for line in log.splitlines()), log
        assert "rerun" in log and "train" in log
        requests.clear()
        errors.clear()
        code, log = run()
        assert code == 0 and "not listed yet: aaa from 2026-02, bbb from 2026-02" in log, log
        assert "2026-06: 404 for every symbol" in log, log
        assert ("AAA", "02") not in requests and ("AAA", "03") in requests
        errors["AAA", "06"] = good
        code, log = run()
        assert code == 1 and "bbb" in log and "2026-06" in log, log
        with redirect_stdout(io.StringIO()):
            assert asyncio.run(ad.download_archive()) == {"AAA": 5, "BBB": 4}


def t9_funding_gaps():
    from data import funding_archive_downloader as fd
    from urllib.error import HTTPError
    months = [(2026, i) for i in range(6, 0, -1)]
    good = _archive_bytes("calc_time,hours,rate\n1000,8,0.001\n")
    errors = {"02": 503, "04": 404, "05": _archive_bytes("header\nbad\n2000,8,0.002\n")}

    def open_url(url, timeout):
        sym, month = url.split("/")[-2], url[-6:-4]
        value = 404 if month in ("01", "06") or sym == "EMPTY" else errors.get(month, good)
        if isinstance(value, int):
            raise HTTPError(url, value, "test", {}, None)
        return io.BytesIO(value)

    with tempfile.TemporaryDirectory() as tmp, patch.object(fd, "DB_PATH", str(Path(tmp) / "f.db")), \
            patch.object(fd, "SYMBOLS", ["AAA", "EMPTY"]), \
            patch.object(fd, "generate_year_months", return_value=months), \
            patch.object(fd.urllib.request, "urlopen", side_effect=open_url):
        with redirect_stdout(io.StringIO()) as out:
            result = fd.fetch_all()
        assert result == {"AAA": 2, "EMPTY": 0}
        log = out.getvalue().lower()
        for sym, month, reason in (("aaa", "02", "503"), ("aaa", "04", "404"),
                                   ("aaa", "05", "parse")):
            assert any(sym in line and f"2026-{month}" in line and reason in line
                       for line in log.splitlines()), log
        assert "empty: no data for any month (http 404)" in log, log
        try:
            with redirect_stdout(io.StringIO()):
                fd.fetch_all(fail_on_gaps=True)
            raise AssertionError("gaps did not fail the run")
        except SystemExit as exc:
            assert exc.code == 1
        assert "rerun" in log and "train" in log
        errors.clear()
        with patch.object(fd, "SYMBOLS", ["AAA"]), redirect_stdout(io.StringIO()) as out:
            assert fd.fetch_all() == {"AAA": 4}
        log = out.getvalue().lower()
        assert "not listed yet: aaa from 2026-02" in log and "rerun" not in log, log
        # Early in a month, last month's files are not out yet either.
        # 月初几天，上个月的文件也还没发布。
        errors["05"] = 404
        with patch.object(fd, "SYMBOLS", ["AAA", "BBB"]), redirect_stdout(io.StringIO()) as out:
            assert fd.fetch_all() == {"AAA": 3, "BBB": 3}
        log = out.getvalue().lower()
        assert "2026-05" in log and "rerun" not in log, log
        with patch.object(fd, "generate_year_months", return_value=months[:1]), \
                redirect_stdout(io.StringIO()) as out:
            assert fd.fetch_all(1) == {"AAA": 0, "EMPTY": 0}
        assert "rerun" not in out.getvalue().lower()
        conn = sqlite3.connect(fd.DB_PATH)
        rows = conn.execute("SELECT * FROM funding ORDER BY ts_ms").fetchall()
        conn.close()
        assert rows == [("AAA", 1000, 0.001), ("BBB", 1000, 0.001), ("AAA", 2000, 0.002)]


def _dry_run(db):
    import run_paper_daily as paper
    bars = {s.replace("/", ""): [(i * 3600000, 1, 2, 1, 2, i + 1) for i in range(100)]
            for s in paper.SYMBOLS}
    funding = {s: torch.full((100,), 0.001) for s in bars}
    ckpt = dict(seq_len=10, n_factors=1, factor_names=["volume_zscore"],
                label_horizon=24, val_corr=0.0)
    with patch.object(sys, "argv", ["paper", "--dry-run", "--db", str(db)]), \
            patch.object(paper, "utc_today", return_value="2026-01-02"), \
            patch.object(paper, "fetch_bars", return_value=bars), \
            patch.object(paper, "fetch_funding", return_value=funding), \
            patch.object(paper, "load_checkpoint", return_value=ckpt), \
            patch.object(paper, "build_model", return_value=lambda x: torch.arange(len(bars))[None]), \
            patch.object(paper, "load_o2_sleeve", return_value=None), \
            patch.object(torch.cuda, "is_available", return_value=False), \
            redirect_stdout(io.StringIO()) as out:
        paper.main()
    assert "[DONE]" in out.getvalue() and "[model] LONG" in out.getvalue()
    return out.getvalue()


def t10_dry_run_existing():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "old #1.db"
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE daily_signals (date TEXT)")
        conn.execute("INSERT INTO daily_signals VALUES ('2026-01-01')")
        conn.commit()
        conn.close()
        before = db.read_bytes()
        assert "last record is 2026-01-01" in _dry_run(db)
        assert db.read_bytes() == before, "dry run changed the ledger"
        assert list(db.parent.iterdir()) == [db], "dry run left extra files"


def t11_dry_run_missing():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "new.db"
        assert "absent (first run)" in _dry_run(db)
        assert not list(db.parent.iterdir()), "dry run created files"


def t12_exchanges_offline():
    from data import crypto_feed as feed
    ex = MagicMock(markets=None)
    ex.load_markets.side_effect = TimeoutError()
    with patch.multiple(feed.ccxt, create=True, okx=lambda _: ex, bybit=lambda _: ex,
                        gate=lambda _: ex, mexc=lambda _: ex), redirect_stdout(io.StringIO()):
        try:
            feed.fetch_multi_asset(["BTC/USDT"])
            raise AssertionError("all connections failed silently")
        except RuntimeError as e:
            assert "exchange" in str(e).lower() and ex.load_markets.call_count == 4


def t13_no_bars():
    from data import crypto_feed as feed
    ex = MagicMock(markets={"BTC/USDT": {}})
    ex.fetch_ohlcv.side_effect = TimeoutError()
    with patch.object(feed.ccxt, "okx", return_value=ex), redirect_stdout(io.StringIO()):
        try:
            feed.fetch_multi_asset(["BTC/USDT", "ETH/USDT"])
            raise AssertionError("returned an empty feed")
        except RuntimeError as e:
            assert "data" in str(e).lower() and ex.fetch_ohlcv.called


def main():
    """Run every invariant even after a failure (one broken invariant must
    not mask another), print the x/N tally, exit nonzero on any failure.
    全部跑完不早退（故障不互相遮蔽），任一失败以非零码退出。"""
    tests = [t1_timestamp_golden, t2_no_lookahead,
             t3_checkpoint_fingerprint, t4_ledger_conservation,
             t5_continuous_book_conservation, t6_orchestration_upsert_and_chain,
             t7_power_admission, t8_archive_gaps, t9_funding_gaps,
             t10_dry_run_existing, t11_dry_run_missing, t12_exchanges_offline,
             t13_no_bars]
    failed = skipped = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except SkipTest as e:
            skipped += 1
            print(f"  SKIP  {fn.__name__}: {e}")
        except Exception:
            failed += 1
            print(f"  FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} invariants hold, "
          f"{skipped} skipped, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
