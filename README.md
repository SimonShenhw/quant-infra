# Quant Infra

Quantitative backtesting and paper-trading pipeline with deep learning signal generation. Built from scratch in Python + PyTorch.

量化回测和模拟盘管线，集成深度学习信号生成。基于 Python + PyTorch 从零构建。

> **Status: stopped on 2026-09-20. The strategy failed in paper trading.**
>
> The v13 backtest made +32.6% (Sharpe 0.81). Over 96 days of paper trading, from 2026-06-12 to 2026-09-15, it lost 16.2%, while an equal-weight buy-and-hold of the same 20 coins gained 30.3%. Beating that benchmark was one of the two pass criteria written down in July; v13 missed it and was stopped. The backtest results below are kept for the record. Full post-mortem, in Chinese: [FALSIFICATION_2026-09-19.md](FALSIFICATION_2026-09-19.md).
>
> **现状：2026-09-20 已停，策略没过模拟盘这一关。** v13 的回测赚 32.6%（夏普 0.81）。96 天的模拟盘（2026-06-12 到 2026-09-15）亏了 16.2%，同样 20 个币等权拿着不动涨了 30.3%。跑赢等权持有是七月写定的两条及格线之一，v13 没过，就停了。下面的回测结果留作记录。完整复盘见上面的链接。

---

## What This Is | 项目简介

A complete quantitative trading infrastructure covering the full pipeline: **data ingestion -> feature engineering -> model training -> signal generation -> order execution -> portfolio management -> performance analysis**. The demo engine (`main.py`) runs on a central EventBus with pluggable components; the v13 backtest uses its own, simpler loop that splits equity 50/50 between longs and shorts.

完整的量化交易基础设施，覆盖全链路：**数据采集 → 因子工程 → 模型训练 → 信号生成 → 订单执行 → 组合管理 → 绩效分析**。演示引擎（`main.py`）以中央事件总线（EventBus）为核心，组件可插拔替换；v13 回测走自己的一套更简单的循环，多空各占一半权益。

The project was developed iteratively across 13 versions (v1–v13), each addressing critical flaws discovered in the previous version — from data leakage bugs to unrealistic execution assumptions to cross-validation methodology, including two self-discovered result-invalidating bugs documented below (paper trading on random weights; a ms→µs timestamp switch that silently corrupted bar aggregation). The final version, v13, trained on true 1h bars with a 24h horizon-aligned label, validated via 15-split CPCV (all 15 folds positive, OOS rank IC 0.064), and traded the weak signal through a banded top-K portfolio (Novy-Marx–Velikov buy/hold bands). The backtest made +32.6% (Sharpe 0.81) under the TWAP adverse-selection cost model, and +18.2% (Sharpe 0.53) under a flat 8bps/side cost in an independent second engine. Its Deflated Sharpe Ratio was only 0.11, so the result could not be separated from multiple-testing luck. Paper trading was the deciding test, and v13 did not pass it.

项目经历了 13 个大版本的迭代（v1–v13），每个版本都在解决上一版暴露出的致命缺陷——从数据泄露、不切实际的撮合假设到交叉验证方法论漏洞，包括两个自查发现、推翻全部已发布结果的 bug（模拟盘跑随机权重；Binance 时间戳 ms→µs 切换导致聚合静默损坏）。最后一版 v13 在真实 1h bar 上以 24h 持有期对齐标签训练，15 折 CPCV 全部为正（OOS rank IC 0.064），用双阈值 banded top-K 组合（Novy-Marx–Velikov buy/hold bands）把较弱的信号变成持仓。回测在 TWAP 逆向选择成本模型下赚 32.6%（夏普 0.81），独立第二引擎按固定 8bps/边算是 18.2%（夏普 0.53）。DSR 只有 0.11，说明这个收益跟多试几次撞上的运气分不开。最后看模拟盘，v13 没过。

---

## Architecture | 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│              Data Layer 数据层 (data/)                        │
│  Binance Archive Downloader ──→ Parquet Data Lake            │
│  CCXT Multi-Exchange Feed   ──→ SQLite Cache                 │
│  WebSocket Daemon           ──→ Parquet files               │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              Factor Layer 因子层 (factors/)                   │
│  13 plugin files register 21 factors. v13 uses 19.          │
│  FactorRegistry: auto-discover + @register_factor            │
│  Causal rolling z-score normalization (no look-ahead)        │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              Model Layer 模型层 (model/)                      │
│  CrossAssetGRUAttention (GRU temporal + cross-asset attn)    │
│  QuantTransformer (Encoder-Decoder, 3 presets)               │
│  CrossSectionalTransformer (4D [B,A,T,F] + ListMLE)         │
│  Dual Loss: ListMLE + Focal + Uncertainty Weighting          │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              Engine Layer 引擎层 (engine/)                    │
│  CPCV: Combinatorial Purged Cross-Validation (15 splits)     │
│  Demo: EventBus (6 event types) + Kelly sizing              │
│        (drawdown breaker not wired in yet)                  │
│  v13: 50/50 long/short, TWAP + adverse selection            │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│         Paper Trading 模拟盘 (paper_trading/)                │
│  Daily: CCXT → Model Inference → Simulated Execution        │
│  SQLite Logger (signals / fills / equity snapshots)           │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Components | 核心组件

### Engine 回测引擎 (`engine/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `cpcv.py` | Combinatorial Purged Cross-Validation with purge + embargo / 组合净化交叉验证，含净化+隔离 |
| `events.py` | Typed EventBus with 6 event types / 类型化事件总线，6 种事件类型 |
| `order_book.py` | LOB matching, adaptive cost model (A-share / Crypto) / 限价指令簿撮合，自适应成本模型 |
| `adverse_selection.py` | Micro-execution: 80% favorable reject, 100% adverse fill / 逆向选择模拟器 |
| `twap_executor.py` | TWAP split-order execution / TWAP 拆单执行器 |
| `execution.py` | Kelly sizing in the demo / 演示引擎的 Kelly 仓位管理 |
| `portfolio.py` | Position tracking, equity curve, Sharpe/MaxDD / 持仓跟踪、权益曲线、夏普和最大回撤 |
| `risk.py` | Max drawdown circuit breaker, not wired into the demo's order flow yet / 最大回撤熔断器，还没接进演示引擎的下单流程 |

### Factors 因子库 (`factors/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `base.py` | `BaseFactor` ABC + `@register_factor` decorator + `FactorRegistry` / 基类+装饰器+注册表 |
| `log_return.py` | Log returns / 对数收益率 |
| `sma_ratio.py` | SMA5 and SMA20 price ratios / SMA5/SMA20 价格比率 |
| `ema_ratio.py` | EMA10 price ratio / EMA10 价格比率 |
| `rsi.py` | Relative Strength Index / 相对强弱指标 |
| `macd.py` | MACD histogram / MACD 柱状图 |
| `bollinger.py` | Bollinger Band position / 布林带位置 |
| `volume_zscore.py` | Volume z-score / 成交量 z-score |
| `trade_imbalance.py` | Trade-based order imbalance (OBI) / 基于成交的订单不平衡度 |
| `price_impact.py` | Amihud illiquidity ratio / Amihud 非流动性比率 |
| `funding_rate.py` | Funding rate with an optional OHLCV proxy. v13 uses real rates or zeros. / 资金费率，可用量价代理。v13 用真实费率，缺失补零 |
| `btc_dominance.py` | Relative strength vs own mean / 相对自身均值的强弱 |
| `volume_momentum.py` | Short/long volume acceleration / 短期/长期成交量加速度 |
| `qlib_pack.py` | **8 Qlib-inspired factors**: kmid, klen, kup, klow, roc10, corr_pv, std20, max20_ratio |
| `multi_timeframe.py` | Multi-TF wrapper: factors at 1h+4h+24h scales / 多时间尺度因子封装 |

### Models 模型 (`model/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `cross_asset_attention.py` | GRU temporal + cross-asset self-attention / GRU 时序 + 跨资产自注意力 |
| `transformer.py` | Encoder-Decoder Transformer (3 presets, CUDA) / 编解码 Transformer |
| `cross_sectional.py` | 4D `[B, A, T, F]` + ListMLE ranking loss / 4D 横截面 + 排序损失 |
| `features.py` | `build_factor_tensor` uses 10 fixed features. v13 calls `FactorRegistry` directly. / `build_factor_tensor` 固定用 10 列，v13 直接调用 `FactorRegistry` |
| `obi_features.py` | Order Book Imbalance features / 订单簿不平衡度因子 |

### Data 数据 (`data/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `archive_downloader.py` | Bulk download `data.binance.vision` → Parquet / Binance 归档批量下载 |
| `async_feed.py` | CCXT concurrent feed → SQLite / CCXT 并发拉取 |
| `ws_daemon.py` | WebSocket daemon + heartbeat + exp backoff / WebSocket 守护进程 |
| `avro_writer.py` | Standalone Avro writer. The WebSocket daemon writes Parquet. / 独立的 Avro 写入器，WebSocket 守护进程只写 Parquet |
| `lake_loader.py` | Parquet data lake reader / 数据湖加载器 |

### Config 配置 (`config/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `schema.py` | 8 typed dataclasses: Data, Feature, Model, CV, Train, Execution, Portfolio / 8个类型化配置类 |
| `__init__.py` | `load_config(yaml_path)` + `default_config()` / YAML加载 + 默认配置 |

### Paper Trading 模拟盘 (`paper_trading/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `engine.py` | Live bar ingestion → inference → simulated execution / 实时K线 → 推理 → 模拟执行 |
| `logger.py` | SQLite logger: signals, fills, equity snapshots / SQLite 日志 |
| `realtime_feed.py` | Legacy Binance WebSocket feed. Both paper trading scripts fetch bars via CCXT. / 旧版币安 WebSocket 行情，两个模拟盘脚本都用 CCXT 拉取 K 线 |

### Tools 分析工具 (`tools/`)

| Module 模块 | Description 描述 |
|--------|-------------|
| `factor_analyzer.py` | **Alphalens-style** IC analysis across 1h/6h/24h/48h horizons / 因子IC分析 |

### v11.2 New Modules | v11.2 新增模块

| Module 模块 | Description 描述 |
|--------|-------------|
| `data/funding_fetcher.py` | Binance Futures **real funding rate** historical API / 真实资金费率 |
| `data/onchain_fetcher.py` | Coinmetrics community on-chain metrics (free) / 链上指标（免费） |
| `engine/numba_backtest.py` | **Numba JIT** backtest loop (~50x faster) / Numba加速回测 |
| `engine/adaptive_sizing.py` | RL-inspired Kelly with drawdown awareness / 自适应Kelly仓位 |
| `model/patch_tst.py` | **PatchTST** alternative (ICLR 2023) cross-asset variant / PatchTST模型 |

### v13 New Modules | v13 新增模块

| Module 模块 | Description 描述 |
|--------|-------------|
| `run_v13_final.py` | 24h label + banded top-K backtest comparison + production ckpt / 24h标签+banding对照回测 |
| `tools/validation_stats.py` | **PSR + Deflated Sharpe Ratio** (Bailey & López de Prado) / 概率夏普+紧缩夏普 |
| `tools/paper_live_ic.py` | Live cross-sectional rank IC from paper-trading logs / 模拟盘实时rank IC |
| `tools/crosscheck_v13_engines.py` | Independent second backtest engine for cost cross-validation / 独立第二引擎交叉验证 |
| `REVIEW_2026-06-10.md` | Full code review + literature survey + v13 implementation log / 全项目审查+文献调研+实施记录 |
| `ENGINE_CROSSCHECK_2026-06-10.md` | Engine divergence + cost-model sensitivity report / 引擎分歧与成本敏感性报告 |

---

## Version History | 版本迭代史

| Version 版本 | What Changed 改动 | Why 原因 |
|---------|-------------|-----|
| **v1** | Single-asset Transformer + MSE / 单资产 Transformer + MSE | Starting point / 起点 |
| **v2** | Fixed data leakage (global → rolling z-score) / 修复数据泄露 | v1 MSE = 10⁻⁶ was fake / v1 的 MSE 是假的 |
| **v3** | Directional Focal Loss + OBI features / 方向性 Focal 损失 | MSE can't predict direction / MSE 无法预测方向 |
| **v4** | Multi-asset 4D tensors + ListMLE ranking / 多资产 ListMLE | Ranking > absolute return prediction / 排序优于绝对收益预测 |
| **v5** | Adverse selection execution / 逆向选择撮合 | v4 Sharpe 1.38 was "fill illusion" / v4 高夏普是"成交幻觉" |
| **v6** | 1h + TWAP + 6h minimum hold + 5% filter / 1h+TWAP+至少持仓 6 小时+5% 筛选 | v5 lost 48% to friction / v5 被摩擦吃掉 48% |
| **v7** | Walk-Forward + GRU cross-asset attention / WFO+GRU跨资产注意力 | Static split leaks info / 静态划分泄露信息 |
| **v8** | 1M+ bars, 60-fold WFO / 百万数据60折WFO | 720 bars not significant / 720条无统计意义 |
| **v9** | Reversal diagnosis / 反转诊断 | Proved model > pure factors / 证明模型优于纯因子 |
| **v10** | **CPCV + config + factor plugins + paper trading + avro** | WFO has boundary leakage; need industrial infra / WFO有边界泄露；需工业级基建 |
| **v11** | **13 factors + d128 + 18-month data + daily paper trading** | More data + alternative factors + production readiness / 更多数据+另类因子+生产就绪 |
| **v11.1** | **Checkpoint save/load + paper trading bug fix** | Discovered paper trading was running on RANDOM weights for 12 days (41.7% win rate ≈ random) / 发现 paper trading 跑了12天随机权重模型 |
| **v11.2** | **10-feature optimization sweep** | Major upgrade: 21 factors, fold ensemble, Numba backtest, PatchTST, multi-TF, real funding rate, on-chain data, WS feed, adaptive Kelly, factor IC analyzer / 21因子+折集成+Numba回测+PatchTST等 |
| **v12** | **Cost-aware training: turnover penalty in loss + vol filter + min_hold 96** | v11.1 paid $632K in fees — train the model itself to output temporally smooth scores / v11.1 手续费 63 万：让模型原生输出低换手信号 |
| **v13** | **Timestamp bug fix (ALL v11/v12 results invalidated and rerun) + 24h label + banded top-K portfolio + PSR/DSR + gap-healing paper trading** | Binance Vision switched kline timestamps to microseconds in 2025-01 — 97% of "1h bars" were raw 5m bars; horizon mismatch (1h label vs multi-day hold) + per-bar full rebalance were killing net PnL / Binance 时间戳切微秒导致 97% 假聚合；标签与持有期错配 + 全量换仓吃掉净收益 |

---

## Results | 回测结果

### v13 Backtest (final version) — fixed true-1h data, 24h label, banded top-K portfolio | 最后一版的回测

```
Source / 数据源:       Binance 5m klines, 2024-09 to 2026-01, plus 30 days to
                       2026-03-30 from the CCXT fallback feed → TRUE 1h bars
                       after the ms/µs timestamp fix / 时间戳修复后的真实1h bar
Assets / 资产:         20 crypto pairs, timestamp-intersection aligned / 20个交易对，时间戳对齐
Bars / 样本:           13,153 hourly bars → 13,105 samples
Factors / 因子:        19 (re-ranked by IC on TRUE 1h data; dropped macd + volume_zscore)
Model / 模型:          CrossAssetGRUAttention d_model=128 + turnover-penalty loss
Label / 标签:          24h forward return — matched to the daily decision cadence
Validation / 验证:     CPCV (N=6, k=2) → 15 splits, purge=48, embargo=48,
                       purged train/val gap inside folds
Execution / 执行:       TWAP 4-slice + adverse selection, per-leg cost on each
                       asset's own path, positions effective NEXT bar (no
                       decision-bar lookahead PnL)

CPCV val rank corr / 折内验证:  0.0874 avg (range 0.044–0.138, 15/15 positive)
OOS ensemble rank IC / 样本外:  0.064 (24h label)

Portfolio construction comparison (same OOS predictions, same cost model):
组合构建对照（同一OOS预测、同一成本模型）:
  top1/bottom1, hourly, min_hold 96   ->  -44.5%  (Sharpe -0.76)
  top1/bottom1, daily full rebalance  ->  -10.7%  (Sharpe  0.02)
  banded top3/bottom3 (enter<3/exit>=6) -> +32.6%  (Sharpe  0.81, maxDD 23.4%)

Cost-model sensitivity (independent second-engine cross-check):
成本口径敏感性（独立第二引擎交叉验证，见 ENGINE_CROSSCHECK_2026-06-10.md）:
  TWAP adverse-selection model (~5bps/side realized) -> +32.6% / Sharpe 0.81
  Flat 8bps/side, conservative lower bound           -> +18.2% / Sharpe 0.53
  Engine-mechanics divergence at identical costs:    -0.8 ~ +1.3pp

Honest statistics / 诚实统计:
  PSR (vs SR*=0)                  0.84
  Deflated Sharpe Ratio (N=50)    0.11  <- not separable from
  Deflated Sharpe Ratio (N=77)    0.09     multiple-testing luck;
                                          77 = every trial counted
```

### v13 in Paper Trading: Failed | 模拟盘：没过

| | Backtest 回测 | Paper trading 模拟盘 |
|---|---|---|
| Period 时段 | 2024-09 to 2026-03 | 2026-06-12 to 2026-09-15 (96 days) |
| Return 收益 | +32.6% | -16.2% |
| Sharpe 夏普 | 0.81 | -2.88 |
| Rank IC | 0.064 | 0.020 (t = 0.75) |
| Equal-weight buy-and-hold, same 20 coins 同样 20 个币等权持有 | not computed 没算过 | +30.3% |

- **The backtest result was fragile.** Retrained without four late-listed coins (APT, ARB, OP, SUI) and the funding factor, the same pipeline lost 13.6% over the same period, and 64.3% from 2021-01 to 2026-03
  回测的结果很脆：去掉四个上市晚的币（APT、ARB、OP、SUI）和资金费率因子重新训练，同一段时间亏 13.6%，从 2021 年 1 月到 2026 年 3 月亏 64.3%
- **The backtest data has a gap.** Almost all of February 2026 is missing, so 27 days were treated as a single hour. Equity jumped 3.8% on that step; leaving it out, the compounded return is +27.8%. The backtest was never rerun with the month filled in
  回测的数据有个缺口：2026 年 2 月几乎整月没有，27 天被当成了一根小时线。光这一根净值就涨了 3.8%，去掉它，按复利算是 27.8%。没有补齐数据重跑过
- **16 of the 96 daily marks were backfilled** after missed runs. Positions stayed frozen on those days
  96 天里有 16 天是漏跑之后补记的，那些天持仓不动，只记涨跌
- **96 days is too short to prove there is no signal.** It only shows that v13 missed the bar set in July
  96 天证明不了信号不存在，只说明 v13 没过七月写定的及格线

### Key Findings | 核心发现

- **In the backtest the signal was weak, and the money was in not trading**: identical predictions span -44.5% to +32.6% depending purely on portfolio construction. Buy/hold banding (Novy-Marx & Velikov, RFS 2016) cuts effective turnover while keeping signal exposure
  回测里信号很弱，钱省在"不交易"上：同一预测矩阵仅因组合构建不同就横跨 -44.5% 到 +32.6%。双阈值 banding 在保留信号暴露的同时大幅降低有效换手
- **Label horizon must match the holding period**: v11/v12 trained on 1-bar labels but held for days — the predicted bar was never tradable. v13's 24h label aligns training, backtest, and paper trading into the SAME strategy
  标签必须对齐持有期：v11/v12 用 1-bar 标签却持仓数日，被预测的那根 bar 根本不可交易；v13 的 24h 标签让训练、回测、模拟盘成为同一个策略
- **Always re-derive factor rankings after a data fix**: on true 1h bars the IC ranking inverted — vol factors (std20, klen) lead at the 24h horizon, and a previously-dropped factor (klow) was #5. The old drop list was an artifact of corrupted aggregation
  数据修复后必须重排因子：真 1h 数据上 IC 排名彻底洗牌，波动率类因子领跑 24h 周期，旧剔除名单是污染数据的伪影
- **Report DSR next to Sharpe**: a +32.6% backtest with DSR 0.11 is a hypothesis, not an edge, and this one failed in paper trading. CPCV alone cannot control researcher degrees of freedom across 13 versions of iteration
  Sharpe 旁边必须放 DSR：DSR 0.11 的 +32.6% 是一个待验证假设而非已证实的 edge，它后来没过模拟盘这一关；CPCV 无法控制 13 个版本迭代积累的研究者自由度

### Two Self-Discovered Result-Invalidating Bugs | 两个自查发现的"推翻结果"级 bug

**Case 2 — v13: 97% of "1h bars" were raw 5m bars | 时间戳静默损坏**

Binance Vision switched kline CSV timestamps from milliseconds to **microseconds** in 2025-01 archives. The 1h aggregation (`open_time // 3_600_000`) silently bucketed µs rows into 3.6-second bins — every 5m bar became its own "1h bar". 97% of v11/v12's "117K hourly bars" were raw 5m bars: labels were 5m returns, "48h holds" were ~4h, and the funding factor was both look-ahead and constant-zero after normalization. Fixed by unit normalization in the lake loader; every v11/v12 headline number was discarded and rerun as v13.

Binance Vision 自 2025-01 起将 K 线时间戳改为**微秒**，按毫秒分桶的 1h 聚合把每根 5m bar 静默地变成独立"1h bar"——v11/v12 的"117K 小时样本"中 97% 是原始 5m bar：标签实为 5m 收益、"48h 持仓"实为 4 小时、funding 因子既前视又恒为零。在数据湖加载层做单位归一化修复后，v11/v12 全部结果作废并以 v13 重跑。

**Case 1 — v11.1: Paper Trading Was Running Random Weights | 模拟盘跑的是随机权重**

Reviewing the 12 daily returns logged between Mar 30 and Apr 24 showed:
- Win rate: **41.7%** (5W / 7L) — close to random baseline
- Cumulative return: -0.74%
- Sharpe: -0.15 as first reported (annualization not stated), -0.10 annualized in the later `REVIEW_2026-06-10.md`
- Day-to-day volatility: 2.84% (way too high for market-neutral)

Root cause: `run_paper_daily.py` initialized the model with **random weights** at every run instead of loading the trained checkpoint. The model was effectively a random number generator — explaining why results matched random chance.

3 月 30 日至 4 月 24 日共 12 条模拟盘收益记录，胜率 41.7% 接近随机基准，累计 -0.74%。原报夏普 -0.15（未注明是否年化），`REVIEW_2026-06-10.md` 报同一样本的年化夏普 -0.10。
根因：`run_paper_daily.py` 每次初始化随机权重而非加载训练好的checkpoint，模型实质上是随机数生成器，所以结果等同于随机选择。

**Fix in v11.1 / 修复方案**:
- `run_v11_final.py` now trains a final production model on all data and saves checkpoint to `checkpoints/v11_production.pt`
- `run_paper_daily.py` loaded that checkpoint in v11.1 / v11.1 当时加载这份权重
- Old `paper_daily.db` archived as `paper_daily_random_weights_backup.db`
- v11.1 required one training run with `run_v11_final.py` before paper trading could resume / v11.1 当时需先跑一次 `run_v11_final.py` 重训

---

## Quick Start | 快速开始

### Requirements | 依赖

```
torch>=2.0.0
numpy
ccxt
polars<2
pyarrow
websockets
aiohttp
pyyaml
dacite
fastavro
```

Create and activate a virtual environment, then install: / 先建好并激活虚拟环境，再安装：

- macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`
- Windows (PowerShell): `python -m venv .venv; .venv\Scripts\Activate.ps1`
  - If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first; it only affects that window. / 提示禁止运行脚本时，先运行这一句；只影响当前窗口。

```bash
pip install -r requirements.txt
```

### 1. Download Data | 下载数据

```bash
# Bulk download 6 months of 5m klines from Binance archive (886K rows, ~11s)
# 从 Binance 归档批量下载6个月K线（88.6万行，约11秒）
python data/archive_downloader.py

# Real funding rates, also from the Binance archive. Without them v13 trains with that factor at zero.
# 真实资金费率，也来自 Binance 归档；不下的话，v13 训练时这个因子全是零
python data/funding_archive_downloader.py

# v5: fetch 5m bars via CCXT (requires access to OKX)
# v5：通过 CCXT 拉取 5m K 线（需能访问 OKX）
python data/async_feed.py

# v6/v7: fetch at least 500 hourly bars per symbol via OKX
# v6/v7：从 OKX 拉取 1h K 线，每币至少 500 根
python -c "from data.async_feed import fetch_all_symbols as fetch; fetch(timeframe='1h', days_back=30)"
```

### 2. Run v13 Pipeline (Recommended) | 运行 v13 管线（推荐）

Your numbers will differ from the backtest above: it used data up to March 2026, and step 1 downloads the most recent 6 months.
你跑出来的数会跟上面的回测不一样：那次用的数据到 2026 年 3 月为止，而第 1 步下载的是最近 6 个月。

```bash
# v13: 19 factors + 24h label + CPCV + banded-portfolio backtest comparison
#      + PSR/DSR (~8 min on RTX 5090)
# v13：19因子 + 24h标签 + CPCV + banding组合对照回测 + PSR/DSR（5090约8分钟）
python run_v13_final.py
```

### 3. Daily Paper Trading | 每日模拟盘

```bash
# Run once per day (~1 min): fetch CLOSED bars (multi-exchange, all-20-or-die)
# → funding → inference → banded basket update → reconcile → SQLite.
# Missing rates trigger a warning and default to zero. If all are missing,
# the run can save some ledgers and exit with code 1.
# The script tries to backfill the 28 most recent missed days. It skips a day
# if any symbol lacks enough history for the 23:00 UTC mark.
# It recomputes signals with positions frozen. Same-day reruns update existing records.
# 每日一次（约1分钟）：已收盘K线（跨所补抓，20币强制全齐）→ 资金费率 →
# 推理 → banding 篮子更新 → 对账入库。费率缺失会告警并补零，全缺时可能只写入部分账本，退出码为 1。
# 最多尝试补最近 28 个漏跑日，任一币在 23:00 UTC 记账点历史不足就跳过当天。
# 补记时回算信号、冻结持仓，同日重跑 upsert 不重复记账。
# Defaults to v13 if present, otherwise v12. Use --ckpt v11 for v11.
# 默认先找 v13 权重，找不到就找 v12。用 v11 需加 --ckpt v11。
python run_paper_daily.py
# Test without writing / 测试不写库
python run_paper_daily.py --dry-run

# Live signal quality once data accumulates / 数据积累后查看 live rank IC:
python tools/paper_live_ic.py
```

### 4. Legacy Pipelines | 旧版管线

```bash
python run_v8_bigdata.py       # WFO with bug fixes / 修复后的WFO
python run_v6_lowfreq.py       # TWAP, 6h minimum hold / TWAP，至少持仓 6 小时
python hyperparam_search.py    # Grid search / 网格搜索
python main.py                 # Single-asset synthetic / 单资产合成数据
```

---

## Project Structure | 项目结构

```
quant-infra/
├── config/                        # Config system / 配置系统
│   ├── schema.py                  # 8 typed dataclasses / 8个类型化配置类
│   └── __init__.py                # YAML loader / YAML加载器
├── configs/
│   └── v10_cpcv.yaml              # Example CPCV config / CPCV 示例配置
├── engine/                        # Backtest core / 回测核心
│   ├── cpcv.py                    # Combinatorial Purged CV / 组合净化交叉验证
│   ├── events.py                  # EventBus + 6 event types / 事件总线，6 种事件
│   ├── order_book.py              # LOB matching / 撮合引擎
│   ├── adverse_selection.py       # Adverse selection / 逆向选择
│   ├── twap_executor.py           # TWAP execution / TWAP执行
│   ├── execution.py               # Kelly sizing / Kelly仓位
│   ├── portfolio.py               # Portfolio / 组合管理
│   ├── risk.py                    # Risk manager / 风控
│   └── backtest.py                # Event loop / 事件循环
├── factors/                       # Plugin factor library / 插件化因子库
│   ├── base.py                    # BaseFactor + FactorRegistry / 基类+注册表
│   ├── log_return.py              # Log returns
│   ├── sma_ratio.py               # SMA5/SMA20 ratios
│   ├── ema_ratio.py               # EMA10 ratio
│   ├── rsi.py                     # RSI
│   ├── macd.py                    # MACD
│   ├── bollinger.py               # Bollinger position
│   ├── volume_zscore.py           # Volume z-score
│   ├── trade_imbalance.py         # Trade imbalance (OBI)
│   ├── price_impact.py            # Amihud illiquidity
│   ├── funding_rate.py            # Funding rate or OHLCV proxy / 资金费率或量价代理
│   ├── btc_dominance.py           # Relative strength / 相对强弱
│   ├── volume_momentum.py         # Volume acceleration / 量能加速
│   ├── qlib_pack.py               # 8 Qlib-inspired factors / 8 个 Qlib 风格因子
│   └── multi_timeframe.py         # Multi-timeframe wrapper / 多周期封装
├── model/                         # PyTorch models / 模型
│   ├── cross_asset_attention.py   # GRU + cross-asset attention
│   ├── transformer.py             # Encoder-Decoder Transformer
│   ├── cross_sectional.py         # 4D CrossSectional + ListMLE
│   ├── features.py                # Feature helpers and legacy 10-feature pipeline / 因子函数和旧版 10 列管线
│   ├── obi_features.py            # OBI features
│   └── strategy.py                # Signal generation / 信号生成
├── paper_trading/                 # Paper trading / 模拟盘
│   ├── engine.py                  # Live inference engine / 实时推理引擎
│   └── logger.py                  # SQLite logger / SQLite日志
├── data/                          # Data ingestion / 数据采集
│   ├── archive_downloader.py      # Binance archive → Parquet
│   ├── async_feed.py              # CCXT → SQLite
│   ├── avro_writer.py             # Avro streaming / Avro流式写入
│   ├── ws_daemon.py               # WebSocket daemon
│   ├── lake_loader.py             # Parquet loader / 数据湖加载
│   └── synthetic_lob.py           # Synthetic data / 合成数据
├── tools/                         # Analysis & validation / 分析与验证
│   ├── factor_analyzer.py         # Alphalens-style IC (true 1h) / 因子IC分析
│   ├── validation_stats.py        # PSR + Deflated Sharpe / 统计验证
│   ├── paper_live_ic.py           # Live rank IC from paper logs / 实时IC
│   ├── crosscheck_v13_engines.py  # v13 backtest cross-check / v13 双引擎交叉核算
│   └── recompute_backtest.py      # Recompute from fold ckpts (v12 inputs only) / 从分折权重复算，只适用 v12
├── run_v13_final.py               # v13: 24h label + banded portfolio / v13主管线
├── run_v12_final.py               # v12 cost-aware training / v12管线
├── run_v11_final.py               # v11.1 CPCV: 17 factors, d128, local data / v11.1 用 17 个因子，窗口随本地数据而定
├── run_v10_cpcv.py                # v10 CPCV pipeline / v10管线
├── run_paper.py                   # Legacy demo: random weights, 5 rounds / 旧演示：随机权重，只跑 5 轮
├── run_paper_daily.py             # Daily paper trading, up to 28 days of backfill / 每日模拟盘，最多补 28 天
├── run_v8_bigdata.py              # v8 WFO (bug-fixed) / v8 WFO（已修复）
├── run_v6_lowfreq.py              # v6 low-freq / v6低频
├── run_v7_wfo.py                  # v7 WFO
├── hyperparam_search.py           # Grid search / 网格搜索
├── main.py                        # Single-asset / 单资产
└── requirements.txt
```

---

## Hardware | 硬件环境

Developed and tested on / 开发和测试环境：
- **CPU**: AMD Ryzen 9 9950X3D
- **GPU**: NVIDIA GeForce RTX 5090 (32GB VRAM)
- **RAM**: 64GB DDR5

---

## References | 参考论文

Portfolio construction & transaction costs / 组合构建与交易成本:
- *Dynamic Trading with Predictable Returns and Transaction Costs* — Gârleanu & Pedersen, JF 2013 (aim in front of the target, partial rebalancing)
- *A Taxonomy of Anomalies and Their Trading Costs* — Novy-Marx & Velikov, RFS 2016 (buy/hold banding — basis of v13 portfolio construction)
- *Multi-Period Trading via Convex Optimization* — Boyd et al. (arXiv 1705.00109)
- *Finance-Grounded Optimization For Algorithmic Trading* (arXiv 2509.04541, band turnover regularization)

Validation / 统计验证:
- *Advances in Financial Machine Learning* — Marcos López de Prado (CPCV methodology)
- *The Deflated Sharpe Ratio* — Bailey & López de Prado, JPM 2014 (v13 reports DSR)
- *Implementation Risk in Portfolio Backtesting* (arXiv 2603.20319 — motivated the v13 second-engine cross-check)

Models & signals / 模型与信号:
- *Building Cross-Sectional Systematic Strategies By Learning to Rank* — Poh, Lim, Zohren, Roberts (arXiv 2012.07149, ListMLE for cross-sections)
- *Sentiment-Aware Stock Price Prediction with Transformer and LLM-Generated Formulaic Alpha* (arXiv 2508.04975)
- *From Attention to Profit: Quantitative Trading Strategy Based on Transformer* (arXiv 2404.00424)
- *Machine Learning Enhanced Multi-Factor Quantitative Trading* (arXiv 2507.07107)
- *A Controlled Comparison of Deep Learning for Multi-Horizon Financial Forecasting* (arXiv 2603.16886)
- *Exploring Microstructural Dynamics in Cryptocurrency LOBs* (arXiv 2506.05764)
- *TLOB: Transformer with Dual Attention for LOB Price Prediction* (arXiv 2502.15757)
- *Crypto Carry* — Schmeling, Schrimpf & Todorov, BIS WP 1087

---

## License | 许可证

MIT
