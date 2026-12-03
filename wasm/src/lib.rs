//! Minimal zero-dependency WebAssembly FFI shim around the `#![forbid(unsafe_code)]`
//! `quant-rs` backtester for the live interactive browser playground.

use quant_rs::{
    parse_candles_csv_str, run_backtest_with_curve, EmaRsiTrigger, Regime, RiskConfig,
    TrendFilteredTrigger,
};

const INPUT_CAP: usize = 262_144;
const OUTPUT_CAP: usize = 262_144;

static mut INPUT: [u8; INPUT_CAP] = [0u8; INPUT_CAP];
static mut OUTPUT: [u8; OUTPUT_CAP] = [0u8; OUTPUT_CAP];

#[no_mangle]
pub extern "C" fn input_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(INPUT).cast::<u8>()
}

#[no_mangle]
pub extern "C" fn output_ptr() -> *const u8 {
    core::ptr::addr_of!(OUTPUT).cast::<u8>()
}

#[no_mangle]
pub extern "C" fn max_input_len() -> usize {
    INPUT_CAP
}

#[no_mangle]
pub extern "C" fn max_output_len() -> usize {
    OUTPUT_CAP
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn sample_indices(len: usize, max_points: usize) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    if len <= max_points {
        return (0..len).collect();
    }
    let mut idxs = Vec::with_capacity(max_points);
    for i in 0..max_points {
        let idx = i * (len - 1) / (max_points - 1);
        idxs.push(idx);
    }
    idxs
}

/// Runs deterministic backtest on CSV bytes in `INPUT[..csv_len]`.
///
/// Returns byte length written to `OUTPUT`, or `-1` on CSV parse error / empty dataset.
#[no_mangle]
pub extern "C" fn run_backtest_wasm(
    csv_len: usize,
    strategy_kind: u32,
    fast: usize,
    slow: usize,
    macro_ema: usize,
    regime_code: u32,
    fee_bps: f64,
    slippage_bps: f64,
    stop_loss_pct: f64,
) -> i32 {
    let safe_len = csv_len.min(INPUT_CAP);
    // SAFETY: Single-threaded WASM linear memory; JS writes INPUT before calling.
    let bytes = unsafe {
        core::slice::from_raw_parts(core::ptr::addr_of!(INPUT).cast::<u8>(), safe_len)
    };
    let csv_str = String::from_utf8_lossy(bytes);
    let Ok(candles) = parse_candles_csv_str(&csv_str) else {
        return -1;
    };
    if candles.is_empty() {
        return -1;
    }

    let cfg = RiskConfig {
        initial_cash: 10_000.0,
        fee_bps: fee_bps.max(0.0),
        slippage_bps: slippage_bps.max(0.0),
        stop_loss_pct: stop_loss_pct.clamp(0.001, 0.5),
        max_position_pct: 0.95,
    };
    let regime = match regime_code {
        1 => Regime::Neutral,
        2 => Regime::RiskOff,
        _ => Regime::Bullish,
    };

    let (report, trajectories, curve) = if strategy_kind == 1 {
        let mut trig = TrendFilteredTrigger::new(fast.max(2), slow.max(fast + 1), macro_ema.max(slow + 1));
        run_backtest_with_curve(&candles, &mut trig, cfg, regime)
    } else {
        let mut trig = EmaRsiTrigger::new(fast.max(2), slow.max(fast + 1));
        run_backtest_with_curve(&candles, &mut trig, cfg, regime)
    };

    let indices = sample_indices(curve.len(), 240);
    let first_close = candles[0].close.max(1e-9);
    let bh_return_pct = ((candles[candles.len() - 1].close - first_close) / first_close) * 100.0;

    let eq_json = indices
        .iter()
        .map(|&i| format!("{:.2}", curve[i]))
        .collect::<Vec<_>>()
        .join(",");
    let bh_json = indices
        .iter()
        .map(|&i| format!("{:.2}", cfg.initial_cash * (candles[i].close / first_close)))
        .collect::<Vec<_>>()
        .join(",");

    let traj_json = trajectories
        .iter()
        .take(20)
        .map(|t| {
            let opt = if t.reward_pct > 0.0 { "BUY" } else { "HOLD" };
            format!(
                "{{\"timestamp_ms\":{},\"prompt\":\"Market state: {}. Decide BUY or HOLD considering {:.2}% fees and {:.1}% stop-loss.\",\"chosen_action\":\"{}\",\"optimal_action\":\"{}\",\"reward_pct\":{:.4}}}",
                t.timestamp_ms,
                json_escape(&t.state_prompt),
                fee_bps / 100.0,
                stop_loss_pct * 100.0,
                t.action,
                opt,
                t.reward_pct
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let json = format!(
        "{{\"candles\":{},\"buy_hold_return_pct\":{:.2},\"report\":{{\"initial_equity\":{:.2},\"final_equity\":{:.2},\"total_return_pct\":{:.2},\"max_drawdown_pct\":{:.2},\"sharpe_ratio\":{:.2},\"total_trades\":{},\"win_rate_pct\":{:.2},\"total_fees_paid\":{:.2},\"stop_loss_exits\":{}}},\"equity_curve\":[{}],\"buy_hold_curve\":[{}],\"trajectories\":[{}]}}",
        candles.len(),
        bh_return_pct,
        report.initial_equity,
        report.final_equity,
        report.total_return_pct,
        report.max_drawdown_pct,
        report.sharpe_ratio,
        report.total_trades,
        report.win_rate_pct,
        report.total_fees_paid,
        report.stop_loss_exits,
        eq_json,
        bh_json,
        traj_json
    );

    let out_bytes = json.as_bytes();
    let copy_len = out_bytes.len().min(OUTPUT_CAP);
    // SAFETY: Single-threaded WASM linear memory; JS reads OUTPUT[..return_val] after return.
    unsafe {
        let dst = core::slice::from_raw_parts_mut(
            core::ptr::addr_of_mut!(OUTPUT).cast::<u8>(),
            copy_len,
        );
        dst.copy_from_slice(&out_bytes[..copy_len]);
    }
    copy_len as i32
}
