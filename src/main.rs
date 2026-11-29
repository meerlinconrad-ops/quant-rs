#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use quant_rs::{
    load_candles_csv, run_backtest, run_walk_forward, write_trajectories_jsonl, EmaRsiTrigger,
    Regime, RiskConfig, Trigger,
};

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut csv_path: Option<PathBuf> = None;
    let mut export_path: Option<PathBuf> = None;
    let mut fast: usize = 12;
    let mut slow: usize = 26;
    let mut stop_loss_pct: f64 = 0.03;
    let mut regime = Regime::Bullish;
    let mut walk_forward = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--csv" => csv_path = args.next().map(PathBuf::from),
            "--export-trajectories" => export_path = args.next().map(PathBuf::from),
            "--walk-forward" => walk_forward = true,
            "--fast" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    fast = v;
                }
            }
            "--slow" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    slow = v;
                }
            }
            "--stop-loss" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    stop_loss_pct = v;
                }
            }
            "--regime" => match args.next().as_deref() {
                Some("bullish") => regime = Regime::Bullish,
                Some("neutral") => regime = Regime::Neutral,
                Some("risk-off") => regime = Regime::RiskOff,
                other => {
                    eprintln!("Invalid --regime: {:?} (expected bullish|neutral|risk-off)", other);
                    return ExitCode::from(2);
                }
            },
            "-h" | "--help" => {
                eprintln!(
                    "quant-rs 0.1.0 — Strategy -> Trigger -> Action Rust Backtester\n\
                     USAGE:\n\
                       quant-rs --csv data/btcusdt_1h.csv [--fast 12] [--slow 26] [--stop-loss 0.03] [--regime bullish] [--export-trajectories out.jsonl]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let Some(path) = csv_path else {
        eprintln!("Missing required --csv <path>");
        return ExitCode::from(2);
    };

    let candles = match load_candles_csv(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error loading CSV: {e}");
            return ExitCode::from(1);
        }
    };

    if walk_forward {
        match run_walk_forward(&candles, RiskConfig::default()) {
            Some(wf) => {
                println!("=== quant-rs Walk-Forward Optimization (70% Train / 30% Unseen OOS) ===");
                println!(
                    "Best Params:    EMA {}/{} + Macro EMA{} | Stop-Loss {:.0}%",
                    wf.best_fast,
                    wf.best_slow,
                    wf.best_macro,
                    wf.best_stop_loss * 100.0
                );
                println!(
                    "Train (70%):    Return {:+.2}% | MaxDD -{:.2}% | Sharpe {:.2} | Trades {} (WR {:.1}%)",
                    wf.train_report.total_return_pct,
                    wf.train_report.max_drawdown_pct,
                    wf.train_report.sharpe_ratio,
                    wf.train_report.total_trades,
                    wf.train_report.win_rate_pct
                );
                println!(
                    "OOS Test (30%): Return {:+.2}% | MaxDD -{:.2}% | Sharpe {:.2} | Trades {} (WR {:.1}%)",
                    wf.test_report.total_return_pct,
                    wf.test_report.max_drawdown_pct,
                    wf.test_report.sharpe_ratio,
                    wf.test_report.total_trades,
                    wf.test_report.win_rate_pct
                );
                println!("Buy & Hold OOS: {:+.2}%", wf.buy_and_hold_test_pct);
                return ExitCode::SUCCESS;
            }
            None => {
                eprintln!("Need at least 250 bars for walk-forward optimization.");
                return ExitCode::from(1);
            }
        }
    }

    let mut trigger = EmaRsiTrigger::new(fast, slow);
    let cfg = RiskConfig {
        stop_loss_pct,
        ..RiskConfig::default()
    };
    let (rep, trajs) = run_backtest(&candles, &mut trigger, cfg, regime);

    println!("=== quant-rs Backtest Report ===");
    println!("Strategy:       {} (EMA {}/{})", trigger.name(), fast, slow);
    println!("Bars loaded:    {}", candles.len());
    println!("Initial Equity: ${:.2}", rep.initial_equity);
    println!("Final Equity:   ${:.2}", rep.final_equity);
    println!("Total Return:   {:+.2}%", rep.total_return_pct);
    println!("Max Drawdown:   -{:.2}%", rep.max_drawdown_pct);
    println!("Sharpe (ann.):  {:.2}", rep.sharpe_ratio);
    println!(
        "Trades:         {} (Win Rate: {:.1}%, Stop-Loss Exits: {})",
        rep.total_trades, rep.win_rate_pct, rep.stop_loss_exits
    );
    println!("Fees Paid:      ${:.2}", rep.total_fees_paid);

    if let Some(out) = export_path {
        if let Err(e) = write_trajectories_jsonl(&out, &trajs) {
            eprintln!("Failed to export trajectories: {e}");
            return ExitCode::from(1);
        }
        println!("Exported {} GRPO/LoRA trajectories to {}", trajs.len(), out.display());
    }

    ExitCode::SUCCESS
}
