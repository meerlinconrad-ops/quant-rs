//! # `quant-rs`
//!
//! Zero-dependency, `#![forbid(unsafe_code)]` Rust backtesting & risk engine
//! modeled on the institutional `Strategy -> Trigger -> Action` architecture.
//!
//! - **Deterministic Execution**: Models realistic Binance taker fees, slippage,
//!   and intrabar hard stop-losses (no look-ahead bias).
//! - **Hybrid Local-AI Ready**: Supports an optional macro `Regime` filter
//!   (`Bullish`, `Neutral`, `RiskOff`) from a local LLM (`Qwen3.6-35B-A3B` / `AREX-2`)
//!   while keeping all sizing & stop-loss guardrails strictly deterministic in Rust.
//! - **GRPO / LoRA Trajectory Export**: Emits `(market_state, action, fee_adjusted_reward)`
//!   JSONL pairs for post-training on Apple Silicon MLX or TRL.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// Single OHLCV candlestick bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candle {
    /// Open timestamp in milliseconds (Unix epoch).
    pub open_time_ms: u64,
    /// Open price.
    pub open: f64,
    /// High price.
    pub high: f64,
    /// Low price.
    pub low: f64,
    /// Close price.
    pub close: f64,
    /// Base asset volume.
    pub volume: f64,
}

/// Optional macro regime filter supplied by a local LLM strategist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    /// Allow full long entries.
    Bullish,
    /// Allow half-size entries.
    Neutral,
    /// Block new entries; flatten open positions.
    RiskOff,
}

/// Action emitted when a [`Trigger`] fires.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    /// Allocate `fraction` (0.0..=1.0) of available cash into a long position.
    Buy {
        /// Fraction of free cash to deploy.
        fraction: f64,
    },
    /// Close the entire open position at market.
    SellAll,
    /// Take no action on this bar.
    Hold,
}

/// Strategy risk & cost parameters.
#[derive(Debug, Clone, Copy)]
pub struct RiskConfig {
    /// Starting capital in quote currency (e.g. USDT).
    pub initial_cash: f64,
    /// Exchange fee in basis points (e.g. `10.0` = 0.10% Binance spot taker).
    pub fee_bps: f64,
    /// Simulated execution slippage in basis points (e.g. `5.0` = 0.05%).
    pub slippage_bps: f64,
    /// Hard stop-loss distance below entry price (e.g. `0.03` = 3%).
    pub stop_loss_pct: f64,
    /// Maximum fraction of cash deployable per trade (e.g. `0.95`).
    pub max_position_pct: f64,
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            initial_cash: 10_000.0,
            fee_bps: 10.0,
            slippage_bps: 5.0,
            stop_loss_pct: 0.03,
            max_position_pct: 0.95,
        }
    }
}

/// Summary statistics produced by a backtest run.
#[derive(Debug, Clone, Copy)]
pub struct BacktestReport {
    /// Starting equity.
    pub initial_equity: f64,
    /// Ending equity after closing any remaining position.
    pub final_equity: f64,
    /// Total return in percent.
    pub total_return_pct: f64,
    /// Maximum peak-to-trough equity drawdown in percent.
    pub max_drawdown_pct: f64,
    /// Annualized Sharpe ratio (assuming 1h bars = 8760/yr).
    pub sharpe_ratio: f64,
    /// Number of completed round-trip trades.
    pub total_trades: usize,
    /// Percentage of profitable closed trades.
    pub win_rate_pct: f64,
    /// Total exchange fees paid in quote currency.
    pub total_fees_paid: f64,
    /// Number of trades closed by the deterministic hard stop-loss.
    pub stop_loss_exits: usize,
}

/// A single closed-trade trajectory record suitable for GRPO / LoRA post-training.
#[derive(Debug, Clone)]
pub struct TrajectoryRecord {
    /// Bar timestamp at entry.
    pub timestamp_ms: u64,
    /// Human-readable market state context (RSI, EMA spread, return).
    pub state_prompt: String,
    /// Action taken (`BUY` or `HOLD`).
    pub action: &'static str,
    /// Fee- and slippage-adjusted return of this decision.
    pub reward_pct: f64,
}

/// Stateful market trigger defining *when* to act.
pub trait Trigger {
    /// Human-readable strategy name.
    fn name(&self) -> &'static str;

    /// Evaluates the current candle and returns an [`Action`].
    fn on_candle(&mut self, candle: &Candle, in_position: bool, regime: Regime) -> Action;

    /// Formats current indicator state for trajectory logging.
    fn state_summary(&self, candle: &Candle) -> String;
}

/// EMA Crossover + RSI Momentum Trigger (zero look-ahead bias).
pub struct EmaRsiTrigger {
    fast_period: usize,
    slow_period: usize,
    fast_ema: Option<f64>,
    slow_ema: Option<f64>,
    prev_close: Option<f64>,
    avg_gain: f64,
    avg_loss: f64,
    bars_seen: usize,
}

impl EmaRsiTrigger {
    /// Creates a new EMA crossover + RSI filter trigger.
    pub fn new(fast_period: usize, slow_period: usize) -> Self {
        Self {
            fast_period: fast_period.max(2),
            slow_period: slow_period.max(fast_period + 1),
            fast_ema: None,
            slow_ema: None,
            prev_close: None,
            avg_gain: 0.0,
            avg_loss: 0.0,
            bars_seen: 0,
        }
    }

    fn update_ema(prev: Option<f64>, price: f64, period: usize) -> f64 {
        let k = 2.0 / (period as f64 + 1.0);
        match prev {
            Some(p) => price * k + p * (1.0 - k),
            None => price,
        }
    }

    /// Current Wilder-smoothed RSI (0..=100).
    pub fn rsi(&self) -> f64 {
        if self.avg_loss == 0.0 {
            return if self.avg_gain > 0.0 { 100.0 } else { 50.0 };
        }
        let rs = self.avg_gain / self.avg_loss;
        100.0 - (100.0 / (1.0 + rs))
    }
}

impl Trigger for EmaRsiTrigger {
    fn name(&self) -> &'static str {
        "EMA-Crossover + RSI Filter"
    }

    fn on_candle(&mut self, candle: &Candle, in_position: bool, regime: Regime) -> Action {
        self.bars_seen += 1;
        let fast = Self::update_ema(self.fast_ema, candle.close, self.fast_period);
        let slow = Self::update_ema(self.slow_ema, candle.close, self.slow_period);
        self.fast_ema = Some(fast);
        self.slow_ema = Some(slow);

        if let Some(prev) = self.prev_close {
            let delta = candle.close - prev;
            let gain = delta.max(0.0);
            let loss = (-delta).max(0.0);
            self.avg_gain = (self.avg_gain * 13.0 + gain) / 14.0;
            self.avg_loss = (self.avg_loss * 13.0 + loss) / 14.0;
        }
        self.prev_close = Some(candle.close);

        if self.bars_seen < self.slow_period {
            return Action::Hold;
        }

        if regime == Regime::RiskOff {
            return if in_position {
                Action::SellAll
            } else {
                Action::Hold
            };
        }

        let rsi = self.rsi();
        if !in_position && fast > slow && (45.0..=72.0).contains(&rsi) {
            let fraction = match regime {
                Regime::Bullish => 0.95,
                Regime::Neutral => 0.50,
                Regime::RiskOff => 0.0,
            };
            Action::Buy { fraction }
        } else if in_position && (fast < slow || rsi > 78.0) {
            Action::SellAll
        } else {
            Action::Hold
        }
    }

    fn state_summary(&self, candle: &Candle) -> String {
        let fast = self.fast_ema.unwrap_or(candle.close);
        let slow = self.slow_ema.unwrap_or(candle.close);
        let spread_pct = if slow > 0.0 {
            ((fast - slow) / slow) * 100.0
        } else {
            0.0
        };
        format!(
            "close={:.2}, ema_spread={:+.3}%, rsi14={:.1}, vol={:.2}",
            candle.close,
            spread_pct,
            self.rsi(),
            candle.volume
        )
    }
}

/// Trend-filtered EMA Crossover + RSI Trigger (uses slow macro EMA200 regime filter
/// to stay in cash during bear/downtrend regimes, eliminating chop losses).
pub struct TrendFilteredTrigger {
    fast_period: usize,
    slow_period: usize,
    macro_period: usize,
    fast_ema: Option<f64>,
    slow_ema: Option<f64>,
    macro_ema: Option<f64>,
    prev_close: Option<f64>,
    avg_gain: f64,
    avg_loss: f64,
    bars_seen: usize,
}

impl TrendFilteredTrigger {
    /// Creates a trend-filtered trigger with macro regime EMA (e.g. 100 or 200 bars).
    pub fn new(fast_period: usize, slow_period: usize, macro_period: usize) -> Self {
        Self {
            fast_period: fast_period.max(2),
            slow_period: slow_period.max(fast_period + 1),
            macro_period: macro_period.max(slow_period + 1),
            fast_ema: None,
            slow_ema: None,
            macro_ema: None,
            prev_close: None,
            avg_gain: 0.0,
            avg_loss: 0.0,
            bars_seen: 0,
        }
    }

    fn update_ema(prev: Option<f64>, price: f64, period: usize) -> f64 {
        let k = 2.0 / (period as f64 + 1.0);
        match prev {
            Some(p) => price * k + p * (1.0 - k),
            None => price,
        }
    }

    fn rsi(&self) -> f64 {
        if self.avg_loss == 0.0 {
            return if self.avg_gain > 0.0 { 100.0 } else { 50.0 };
        }
        let rs = self.avg_gain / self.avg_loss;
        100.0 - (100.0 / (1.0 + rs))
    }
}

impl Trigger for TrendFilteredTrigger {
    fn name(&self) -> &'static str {
        "Macro-Trend Filtered EMA + RSI"
    }

    fn on_candle(&mut self, candle: &Candle, in_position: bool, regime: Regime) -> Action {
        self.bars_seen += 1;
        let fast = Self::update_ema(self.fast_ema, candle.close, self.fast_period);
        let slow = Self::update_ema(self.slow_ema, candle.close, self.slow_period);
        let macro_e = Self::update_ema(self.macro_ema, candle.close, self.macro_period);
        self.fast_ema = Some(fast);
        self.slow_ema = Some(slow);
        self.macro_ema = Some(macro_e);

        if let Some(prev) = self.prev_close {
            let delta = candle.close - prev;
            let gain = delta.max(0.0);
            let loss = (-delta).max(0.0);
            self.avg_gain = (self.avg_gain * 13.0 + gain) / 14.0;
            self.avg_loss = (self.avg_loss * 13.0 + loss) / 14.0;
        }
        self.prev_close = Some(candle.close);

        if self.bars_seen < self.macro_period {
            return Action::Hold;
        }
        if regime == Regime::RiskOff {
            return if in_position { Action::SellAll } else { Action::Hold };
        }

        let bull_macro = candle.close > macro_e;
        let rsi = self.rsi();

        if !in_position && bull_macro && fast > slow && (45.0..=70.0).contains(&rsi) {
            let fraction = match regime {
                Regime::Bullish => 0.95,
                Regime::Neutral => 0.50,
                Regime::RiskOff => 0.0,
            };
            Action::Buy { fraction }
        } else if in_position && (fast < slow || !bull_macro) {
            Action::SellAll
        } else {
            Action::Hold
        }
    }

    fn state_summary(&self, candle: &Candle) -> String {
        let fast = self.fast_ema.unwrap_or(candle.close);
        let slow = self.slow_ema.unwrap_or(candle.close);
        let macro_e = self.macro_ema.unwrap_or(candle.close);
        let macro_dist = if macro_e > 0.0 {
            ((candle.close - macro_e) / macro_e) * 100.0
        } else {
            0.0
        };
        format!(
            "close={:.2}, ema_fast={:.2}, ema_slow={:.2}, macro_dist={:+.2}%, rsi14={:.1}",
            candle.close,
            fast,
            slow,
            macro_dist,
            self.rsi()
        )
    }
}

/// Walk-Forward optimization result (strictly time-split: 70% train, 30% unseen test).
#[derive(Debug, Clone, Copy)]
pub struct WalkForwardResult {
    /// Best fast EMA period selected on train split.
    pub best_fast: usize,
    /// Best slow EMA period selected on train split.
    pub best_slow: usize,
    /// Best macro trend EMA period selected on train split.
    pub best_macro: usize,
    /// Best hard stop-loss selected on train split.
    pub best_stop_loss: f64,
    /// In-sample (70%) backtest report.
    pub train_report: BacktestReport,
    /// Out-of-sample (unseen 30%) backtest report.
    pub test_report: BacktestReport,
    /// Buy-and-Hold return % over the same unseen 30% test window.
    pub buy_and_hold_test_pct: f64,
}

/// Runs a strict time-split Walk-Forward parameter sweep (70% train / 30% unseen OOS test).
pub fn run_walk_forward(candles: &[Candle], base_cfg: RiskConfig) -> Option<WalkForwardResult> {
    if candles.len() < 250 {
        return None;
    }
    let split = (candles.len() * 70) / 100;
    let train = &candles[..split];
    let test = &candles[split..];

    let fast_grid = [8usize, 12, 20];
    let slow_grid = [21usize, 34, 50];
    let macro_grid = [80usize, 120, 200];
    let sl_grid = [0.03f64, 0.05, 0.08];

    let mut best: Option<(usize, usize, usize, f64, BacktestReport)> = None;

    for &fast in &fast_grid {
        for &slow in &slow_grid {
            if fast >= slow {
                continue;
            }
            for &macro_p in &macro_grid {
                if slow >= macro_p {
                    continue;
                }
                for &sl in &sl_grid {
                    let mut trig = TrendFilteredTrigger::new(fast, slow, macro_p);
                    let cfg = RiskConfig {
                        stop_loss_pct: sl,
                        ..base_cfg
                    };
                    let (rep, _) = run_backtest(train, &mut trig, cfg, Regime::Bullish);
                    let score = rep.sharpe_ratio;
                    let is_better = match best {
                        None => true,
                        Some((_, _, _, _, prev)) => score > prev.sharpe_ratio,
                    };
                    if is_better {
                        best = Some((fast, slow, macro_p, sl, rep));
                    }
                }
            }
        }
    }

    let (best_fast, best_slow, best_macro, best_stop_loss, train_report) = best?;
    let mut oos_trig = TrendFilteredTrigger::new(best_fast, best_slow, best_macro);
    let oos_cfg = RiskConfig {
        stop_loss_pct: best_stop_loss,
        ..base_cfg
    };
    let (test_report, _) = run_backtest(test, &mut oos_trig, oos_cfg, Regime::Bullish);

    let bh_start = test.first()?.close;
    let bh_end = test.last()?.close;
    let buy_and_hold_test_pct = ((bh_end - bh_start) / bh_start) * 100.0;

    Some(WalkForwardResult {
        best_fast,
        best_slow,
        best_macro,
        best_stop_loss,
        train_report,
        test_report,
        buy_and_hold_test_pct,
    })
}

/// Runs a deterministic backtest over `candles` with `trigger`, `cfg`, and `regime`.
pub fn run_backtest<T: Trigger>(
    candles: &[Candle],
    trigger: &mut T,
    cfg: RiskConfig,
    regime: Regime,
) -> (BacktestReport, Vec<TrajectoryRecord>) {
    let (report, trajectories, _curve) = run_backtest_with_curve(candles, trigger, cfg, regime);
    (report, trajectories)
}

/// Runs a deterministic backtest and also returns the per-bar mark-to-market equity curve.
pub fn run_backtest_with_curve<T: Trigger>(
    candles: &[Candle],
    trigger: &mut T,
    cfg: RiskConfig,
    regime: Regime,
) -> (BacktestReport, Vec<TrajectoryRecord>, Vec<f64>) {
    let fee_rate = cfg.fee_bps / 10_000.0;
    let slip_rate = cfg.slippage_bps / 10_000.0;

    let mut cash = cfg.initial_cash;
    let mut qty: f64 = 0.0;
    let mut entry_price: f64 = 0.0;
    let mut entry_state = String::new();
    let mut entry_ts: u64 = 0;

    let mut peak_equity = cfg.initial_cash;
    let mut max_dd: f64 = 0.0;
    let mut prev_equity = cfg.initial_cash;
    let mut bar_returns: Vec<f64> = Vec::with_capacity(candles.len());
    let mut equity_curve: Vec<f64> = Vec::with_capacity(candles.len());

    let mut total_trades = 0usize;
    let mut winning_trades = 0usize;
    let mut total_fees = 0.0;
    let mut stop_loss_exits = 0usize;
    let mut trajectories: Vec<TrajectoryRecord> = Vec::new();

    for c in candles {
        // 1. Intrabar hard stop-loss check (deterministic risk guardrail)
        if qty > 0.0 {
            let stop_price = entry_price * (1.0 - cfg.stop_loss_pct);
            if c.low <= stop_price {
                let exec_price = stop_price * (1.0 - slip_rate);
                let gross = qty * exec_price;
                let fee = gross * fee_rate;
                cash += gross - fee;
                total_fees += fee;
                let trade_ret_pct = ((exec_price - entry_price) / entry_price) * 100.0
                    - (cfg.fee_bps * 2.0 / 100.0);
                total_trades += 1;
                stop_loss_exits += 1;
                if trade_ret_pct > 0.0 {
                    winning_trades += 1;
                }
                trajectories.push(TrajectoryRecord {
                    timestamp_ms: entry_ts,
                    state_prompt: entry_state.clone(),
                    action: "BUY",
                    reward_pct: trade_ret_pct,
                });
                qty = 0.0;
            }
        }

        // 2. Evaluate trigger at bar close
        let action = trigger.on_candle(c, qty > 0.0, regime);
        match action {
            Action::Buy { fraction } if qty == 0.0 => {
                let alloc = (fraction.clamp(0.0, cfg.max_position_pct)) * cash;
                if alloc > 10.0 {
                    let exec_price = c.close * (1.0 + slip_rate);
                    let fee = alloc * fee_rate;
                    let net_spend = alloc - fee;
                    qty = net_spend / exec_price;
                    cash -= alloc;
                    total_fees += fee;
                    entry_price = exec_price;
                    entry_ts = c.open_time_ms;
                    entry_state = trigger.state_summary(c);
                }
            }
            Action::SellAll if qty > 0.0 => {
                let exec_price = c.close * (1.0 - slip_rate);
                let gross = qty * exec_price;
                let fee = gross * fee_rate;
                cash += gross - fee;
                total_fees += fee;
                let trade_ret_pct = ((exec_price - entry_price) / entry_price) * 100.0
                    - (cfg.fee_bps * 2.0 / 100.0);
                total_trades += 1;
                if trade_ret_pct > 0.0 {
                    winning_trades += 1;
                }
                trajectories.push(TrajectoryRecord {
                    timestamp_ms: entry_ts,
                    state_prompt: entry_state.clone(),
                    action: "BUY",
                    reward_pct: trade_ret_pct,
                });
                qty = 0.0;
            }
            _ => {}
        }

        // 3. Mark-to-market equity & drawdown
        let equity = cash + qty * c.close;
        equity_curve.push(equity);
        if equity > peak_equity {
            peak_equity = equity;
        }
        let dd = if peak_equity > 0.0 {
            ((peak_equity - equity) / peak_equity) * 100.0
        } else {
            0.0
        };
        if dd > max_dd {
            max_dd = dd;
        }
        if prev_equity > 0.0 {
            bar_returns.push((equity - prev_equity) / prev_equity);
        }
        prev_equity = equity;
    }

    // Close any open position on the final bar for clean accounting
    if let Some(last) = candles.last() {
        if qty > 0.0 {
            let exec_price = last.close * (1.0 - slip_rate);
            let gross = qty * exec_price;
            let fee = gross * fee_rate;
            cash += gross - fee;
            total_fees += fee;
            let trade_ret_pct =
                ((exec_price - entry_price) / entry_price) * 100.0 - (cfg.fee_bps * 2.0 / 100.0);
            total_trades += 1;
            if trade_ret_pct > 0.0 {
                winning_trades += 1;
            }
            trajectories.push(TrajectoryRecord {
                timestamp_ms: entry_ts,
                state_prompt: entry_state,
                action: "BUY",
                reward_pct: trade_ret_pct,
            });
        }
    }

    let final_equity = cash;
    let total_return_pct = ((final_equity - cfg.initial_cash) / cfg.initial_cash) * 100.0;
    let win_rate_pct = if total_trades > 0 {
        (winning_trades as f64 / total_trades as f64) * 100.0
    } else {
        0.0
    };
    let sharpe_ratio = compute_sharpe(&bar_returns, 8760.0);

    (
        BacktestReport {
            initial_equity: cfg.initial_cash,
            final_equity,
            total_return_pct,
            max_drawdown_pct: max_dd,
            sharpe_ratio,
            total_trades,
            win_rate_pct,
            total_fees_paid: total_fees,
            stop_loss_exits,
        },
        trajectories,
        equity_curve,
    )
}

fn compute_sharpe(returns: &[f64], periods_per_year: f64) -> f64 {
    if returns.len() < 2 {
        return 0.0;
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let std = var.sqrt();
    if std <= 1e-12 {
        0.0
    } else {
        (mean / std) * periods_per_year.sqrt()
    }
}

fn parse_candle_line(line: &str, line_num: usize) -> Result<Option<Candle>, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("open_time") || trimmed.starts_with('#') {
        return Ok(None);
    }
    let cols: Vec<&str> = trimmed.split(',').collect();
    if cols.len() < 6 {
        return Err(format!("Line {line_num}: expected 6 CSV columns"));
    }
    let parse_f = |s: &str, name: &str| {
        s.trim()
            .parse::<f64>()
            .map_err(|_| format!("Line {line_num}: invalid {name}"))
    };
    let open_time_ms = cols[0]
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("Line {line_num}: invalid timestamp"))?;
    Ok(Some(Candle {
        open_time_ms,
        open: parse_f(cols[1], "open")?,
        high: parse_f(cols[2], "high")?,
        low: parse_f(cols[3], "low")?,
        close: parse_f(cols[4], "close")?,
        volume: parse_f(cols[5], "volume")?,
    }))
}

/// Parses OHLCV candles from an in-memory CSV string (`open_time_ms,open,high,low,close,volume`).
pub fn parse_candles_csv_str(content: &str) -> Result<Vec<Candle>, String> {
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        if let Some(c) = parse_candle_line(line, idx + 1)? {
            out.push(c);
        }
    }
    Ok(out)
}

/// Loads OHLCV candles from a CSV file (`open_time_ms,open,high,low,close,volume`).
pub fn load_candles_csv(path: &Path) -> Result<Vec<Candle>, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("Read error at line {}: {e}", idx + 1))?;
        if let Some(c) = parse_candle_line(&line, idx + 1)? {
            out.push(c);
        }
    }
    Ok(out)
}

/// Writes GRPO / LoRA training trajectories as JSONL.
pub fn write_trajectories_jsonl(path: &Path, records: &[TrajectoryRecord]) -> Result<(), String> {
    let mut file =
        File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    for r in records {
        let label = if r.reward_pct > 0.0 { "BUY" } else { "HOLD" };
        let line = format!(
            "{{\"timestamp_ms\":{},\"prompt\":\"Market state: {}. Decide BUY or HOLD considering 0.10% Binance fees and 3% stop-loss.\",\"chosen_action\":\"{}\",\"optimal_action\":\"{}\",\"reward_pct\":{:.4}}}\n",
            r.timestamp_ms, r.state_prompt, r.action, label, r.reward_pct
        );
        file.write_all(line.as_bytes())
            .map_err(|e| format!("Write error: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_uptrend() -> Vec<Candle> {
        let mut p = 50_000.0;
        (0..120)
            .map(|i| {
                // Realistic choppy uptrend (+300 on even bars, -120 on odd bars -> RSI ~65)
                p += if i % 2 == 0 { 300.0 } else { -120.0 };
                Candle {
                    open_time_ms: i * 3_600_000,
                    open: p - 50.0,
                    high: p + 100.0,
                    low: p - 80.0,
                    close: p,
                    volume: 100.0,
                }
            })
            .collect()
    }

    #[test]
    fn uptrend_is_profitable_after_fees() {
        let candles = synthetic_uptrend();
        let mut trig = EmaRsiTrigger::new(9, 21);
        let (rep, trajs) = run_backtest(&candles, &mut trig, RiskConfig::default(), Regime::Bullish);
        assert!(rep.total_trades >= 1);
        assert!(rep.final_equity > rep.initial_equity);
        assert!(rep.total_fees_paid > 0.0);
        assert_eq!(trajs.len(), rep.total_trades);
    }

    #[test]
    fn risk_off_regime_blocks_entries() {
        let candles = synthetic_uptrend();
        let mut trig = EmaRsiTrigger::new(9, 21);
        let (rep, _) = run_backtest(&candles, &mut trig, RiskConfig::default(), Regime::RiskOff);
        assert_eq!(rep.total_trades, 0);
        assert!((rep.final_equity - rep.initial_equity).abs() < 1e-6);
    }

    #[test]
    fn hard_stop_loss_caps_crash_loss() {
        let mut candles = synthetic_uptrend();
        // Inject a sudden -25% flash crash on bar 60
        candles[60].low = candles[59].close * 0.75;
        candles[60].close = candles[59].close * 0.78;
        let mut trig = EmaRsiTrigger::new(9, 21);
        let (rep, _) = run_backtest(&candles, &mut trig, RiskConfig::default(), Regime::Bullish);
        assert!(rep.stop_loss_exits >= 1);
        assert!(rep.max_drawdown_pct < 12.0);
    }

    #[test]
    fn parses_in_memory_csv_and_emits_equity_curve() {
        let csv = "open_time_ms,open,high,low,close,volume\n\
                   1000,100.0,105.0,99.0,104.0,10.0\n\
                   2000,104.0,108.0,103.0,107.0,12.0\n";
        let parsed = parse_candles_csv_str(csv).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].open_time_ms, 1000);

        let candles = synthetic_uptrend();
        let mut trig = EmaRsiTrigger::new(9, 21);
        let (rep, _trajs, curve) =
            run_backtest_with_curve(&candles, &mut trig, RiskConfig::default(), Regime::Bullish);
        assert_eq!(curve.len(), candles.len());
        assert!(rep.final_equity > 0.0);
    }
}
