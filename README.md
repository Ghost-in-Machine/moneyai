# ict_bot — research & paper-trading framework for a configurable ICT "2022 model" interpretation

> **This is research software, not investment advice.** The ICT 2022 model is *not* objectively
> defined; this project implements **one explicit, parameterised interpretation** so it can be
> tested, falsified and compared against baselines. Nothing here claims or implies profitability.
> Results on synthetic data (`--demo`) are meaningless by construction.

**Defaults / placeholders chosen** (none were specified): Python 3.10+, EURUSD, CSV 1-minute
data, backtest mode, simulated (non-executing) broker. Change them in `config/*.yaml`.

## Safety model (read first)

* Default mode is **historical backtest / paper trading with a simulated broker**. No live order
  is possible unless **all** of these hold: `execution.mode: mt5`, `execution.enable_live_orders: true`,
  CLI flag `--enable-execution`, env `ICT_BOT_ENABLE_EXECUTION=YES`, and the three credential
  environment variables are set. `MT5Broker` re-checks this in its constructor. Real (non-demo)
  accounts additionally need `execution.mt5.allow_real_account: true`. `backtest` refuses any config that
  asks for execution.
* **Credentials never go in YAML or code.** The config only names environment variables
  (`credentials_env`); the loader rejects `password`/`token`/`api_key`/`login`/`server` keys. Logs are
  JSON-lines and redacted (secret values registered at connect time and `key=value` patterns are scrubbed).
* The MT5 adapter is a reference implementation that is **not exercised against a real terminal** by
  the tests (they cover the safety gates). Use a demo account first.
* Risk limits cannot be disabled (config validation rejects zero/missing limits, risk > 5 % per trade,
  `intrabar_priority` other than `stop_first`, and martingale-like keys).

## Setup

```bash
cd ict_bot
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # add ".[mt5]" only if you use MT5 market data (Windows)
pytest                             # unit tests
ict-bot backtest --config config/backtest.yaml --demo     # smoke test on SYNTHETIC data
```

Real data: put a 1-minute CSV at `data/raw/EURUSD_M1.csv` (columns `timestamp,open,high,low,close`
plus optional `volume`, `spread`; naive timestamps are read in `data.timezone`, default UTC), then
`ict-bot backtest --config config/backtest.yaml`. Reports land in `reports/<run>/`
(`summary.md/json`, `trades.csv`, `equity.csv`, `decisions.csv`, `rejections.csv`, `config_snapshot.yaml`).
Regenerate with `ict-bot report --run-dir reports/<run>`.

Paper trading: `ict-bot paper --config config/paper_mt5.yaml` polls **closed** 1m candles from a running
MT5 terminal (read-only) and trades a simulated account; with `data.source: csv` it replays history through
the same code path. Create the file named in `risk.kill_switch.file` to halt it. Paper state is not persisted
across restarts.

> With the default (strict) settings, full 4h+1h+setup+trigger confluence is rare — on random-walk
> demo data it yields **zero trades**, which is the expected, honest outcome. The test-suite's `LOOSE`
> config (tests/helpers.py) shows which parameters to relax to exercise the pipeline.

## Time alignment and look-ahead

* Every candle is labelled by its **open** time in UTC and is *available* only at `open + timeframe`.
* 4h/1h/15m/5m candles are **always resampled from the 1-minute base series** (`label=left, closed=left`,
  optional `data.htf_offset` anchor), so all timeframes are aligned by construction. A consumer at time
  `now` sees only candles with `available_at <= now` (`Frame.count_visible`); forming HTF candles are invisible.
* Swings are *confirmed* pivots: a pivot at bar *i* is only usable from bar *i + right*.
* One decision per closed 1m candle at its close time `T+1m`; the order fills at the **next** candle's open.
* The test `test_no_lookahead_...` runs the backtest on truncated data and asserts that every earlier
  trade/decision is unchanged.

### Resampling and missing data
`data.missing_data_policy`: `drop` (default; gaps stay gaps, nothing invented), `ffill` (fill intra-session gaps of
≤ `max_ffill_bars` with flat synthetic candles, volume 0; longer or market-closed gaps never filled), `fail`.
Gaps ≥ `market_closed_gap_minutes` (default 120) are treated as market closures. Resampled bars built from
< `min_bar_coverage` (80 %) of their 1m candles are **dropped**, never patched. Duplicate timestamps, unsorted rows,
unaligned timestamps, NaN/≤0 prices and inconsistent OHLC are rejected (or dropped if `invalid_row_policy: drop`).

## Exact rule definitions (long; shorts are the exact price-mirror)

| Concept | Condition used | Key parameters |
|---|---|---|
| **Confirmed swing high** | `high[i]` strictly greater than the `left` bars before and `right` bars after; known from bar `i+right`. Ties are not swings. | `setup.swing_left/right`, `bias.swing_left/right` |
| **HTF bias** (4h, 1h) | Per timeframe: bullish = last confirmed swing high > previous **and** last swing low > previous (HH+HL); bearish = LH+LL; else neutral. Direction needs `agreement: all` timeframes equal & non-neutral (or `any`: ≥1 non-neutral, no conflict). Optional premium/discount filter on the last HTF range. | `bias.*` |
| **Session window** | Signal time (close of the 1m trigger candle) in local `sessions.timezone` lies in `[start, end)` of an allowed window, on an allowed weekday. DST handled via IANA zones; windows may cross midnight. Published killzone times differ between sources — these are **placeholders**. | `sessions.*` |
| **Liquidity sweep** (sell-side) | Bar *j* (within `sweep.max_age_bars`) with `low[j] <= L - min_sweep_pips`, where *L* is one of the last `lookback_swings` confirmed swing lows (pivot and confirmation before *j*, not traded through since), and (if required) `close[j] > L`. | `setup.sweep.*` |
| **MSS** | First bar *k* after the sweep that **closes** above the most recent confirmed swing high formed before the sweep (confirmed before *k*, unbroken). The break candle must be a displacement candle: body/range ≥ `min_body_ratio`; otherwise no MSS. | `setup.mss.*` |
| **FVG** | Third candle *i*: `low[i] > high[i-2]`, gap ≥ `min_gap_pips`; zone `[high[i-2], low[i]]`; middle candle not before the sweep; *i* ≤ MSS bar + `max_bars_after_mss`; unmitigated (`full`: no later low ≤ zone bottom; `touch`: no later low ≤ zone top). | `setup.fvg.*` |
| **Dealing range / premium-discount** | Range = *sweep-leg low … highest high since the sweep*. The FVG midpoint must sit at ratio ≤ `max_discount_ratio` (0.5 = equilibrium) for longs (≥ 1 − ratio, i.e. premium, for shorts). | `setup.dealing_range.*` |
| **Setup validity** | FVG age ≤ `max_age_bars`; no setup-timeframe close below the leg low after the MSS. Setups are detected on each of `timeframes.setup` (15m, 5m); `require_all_timeframes` demands both. | `setup.*` |
| **1m trigger** (only use of 1m) | After the setup armed: `reject_close` = current 1m candle trades into the FVG, closes bullish and ≥ FVG midpoint; or `micro_mss` = after a retest, 1m close breaks the last lower 1m high. Invalidated by a 1m close beyond the leg extreme or through the FVG. | `trigger.*` |
| **Confluence** | Signal only if session ∧ bias ∧ setup ∧ unused-setup ∧ trigger. Every layer's pass/fail/skip is written to `decisions.csv`. One attempt per setup. | |
| **Exits** | Stop = leg extreme (or FVG far edge) ∓ buffer; target = `take_profit_rr` × stop distance; time stop `max_hold_minutes`. | `risk.*` |

Concepts with `enabled` flags (sessions, sweep, MSS, dealing range) can be switched off to test them in isolation;
a skipped layer is logged as `skip`. Ambiguous choices exposed as parameters: swing size, sweep depth/close rule,
displacement body ratio, FVG size and mitigation, session windows, discount ratio, trigger mode, stop reference, RR.

## Costs, rejections, sizing, risk

* Data are treated as **bid** candles. Longs enter at ask (`open + spread + slippage`), shorts at bid − slippage;
  shorts exit/stop at ask. Stops fill with adverse slippage and gap through to the open; if stop and target are
  reachable in one candle the **stop is assumed first**. Commission per lot per side; swaps ignored.
* Orders can be **rejected** (random broker rejection, spread too wide, stop too close/wrong side at fill,
  insufficient margin, below min lot, stop too wide). All rejections are logged to `rejections.csv`.
* Size = `risk_per_trade` × balance ÷ (stop distance × contract size), floored to `lot_step`; below `min_lot` is
  rejected (never rounded up). **After a losing trade lots can never exceed the previous trade's lots.**
* Limits: `max_daily_loss` (equity vs day start; blocks and optionally flattens), `max_open_positions`,
  **latched kill switch** (manual file, max drawdown from peak, consecutive losses).
* Simplifications: fixed quote→account rate (`quote_to_account`), fixed spread unless `use_data_spread`.

## Reporting
Trade count, win/loss and R-multiple distribution, expectancy (cash and R), profit factor, payoff, drawdown
(% / abs / duration), costs, breakdown by instrument, session, setup timeframe, direction and exit reason,
bootstrap CI of expectancy, and baselines: **buy & hold** and a **random-entry** baseline (same costs, RR, sizing,
stop-distance distribution and risk limits, multiple seeds). Warnings fire for small samples, CIs spanning zero,
short periods, low-sample groups, no edge over the random baseline, and absence of out-of-sample testing.

## Layout
`src/ict_bot/`: `config` (validation) · `market_data` · `candles` (validate/resample/align) · `indicators` (swings) ·
`signals` (sweep/MSS/FVG/range/sessions/confluence) · `risk` · `portfolio` · `execution/{base,paper,mt5}` ·
`backtest` (shared runner, baselines, paper loop) · `reporting` · `logging_setup` · `cli`.

## Limitations
* One possible reading of a discretionary method; different readings can give different results.
* Single-instrument runs; no portfolio-level correlation, no walk-forward tooling, no parameter optimiser
  (deliberately — optimising on one sample invites over-fitting).
* Simplified execution model (no latency, partial fills, swaps, spread widening around news/rollover).
* Broker/server time zones and DST for MT5 data must be configured correctly (`server_utc_offset_hours`).
* Live paper loop does not persist state; MT5 adapter untested against a live terminal.
* Past or simulated performance is not indicative of future results.
