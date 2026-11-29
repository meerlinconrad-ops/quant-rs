#!/usr/bin/env python3
"""
Zero-Risk Live 15m Mean-Reversion Paper-Trading Runner for `quant-rs` (No API Key Required).

Fetches live 15m OHLCV candles from Binance Public API for BTCUSDT, ETHUSDT, SOLUSDT,
applies RSI Mean-Reversion (buy RSI < 32, exit RSI > 55 / +1.8% TP / -1.5% hard SL)
with realistic 0.10% taker fees and 0.05% slippage, and persists the virtual $10,000
portfolio in `data/paper_portfolio.json`.

Usage:
    python3 scripts/paper_trader.py backtest  # Honest 1000-bar (~10.4d) 15m backtest
    python3 scripts/paper_trader.py step      # Run one idempotent 15m evaluation cycle
    python3 scripts/paper_trader.py status    # Print current virtual portfolio dashboard
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "paper_portfolio.json"
BINANCE_PUBLIC = "https://api.binance.com"

INTERVAL = "15m"
FEE_RATE = 0.0010   # 10 bps Binance spot taker fee
SLIP_RATE = 0.0005  # 5 bps simulated slippage

ASSETS = {
    "BTCUSDT": {"rsi_buy": 32.0, "rsi_sell": 55.0, "tp": 0.018, "sl": 0.015, "weight": 1 / 3},
    "ETHUSDT": {"rsi_buy": 32.0, "rsi_sell": 55.0, "tp": 0.020, "sl": 0.015, "weight": 1 / 3},
    "SOLUSDT": {"rsi_buy": 30.0, "rsi_sell": 55.0, "tp": 0.022, "sl": 0.018, "weight": 1 / 3},
}


def fetch_klines(symbol: str, interval: str = INTERVAL, limit: int = 200) -> list[dict]:
    qs = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "limit": limit})
    url = f"{BINANCE_PUBLIC}/api/v3/klines?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-rs-paper/0.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    closed = raw[:-1] if len(raw) > 1 else raw
    return [
        {
            "open_time_ms": int(k[0]),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        }
        for k in closed
    ]


def compute_rsi_series(candles: list[dict], period: int = 14) -> list[float]:
    rsis = [50.0]
    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(1, len(candles)):
        delta = candles[i]["close"] - candles[i - 1]["close"]
        avg_gain = (avg_gain * (period - 1) + max(delta, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-delta, 0.0)) / period
        if avg_loss == 0.0:
            rsis.append(100.0 if avg_gain > 0.0 else 50.0)
        else:
            rsis.append(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))
    return rsis


def run_backtest_15m() -> None:
    print("=== quant-rs 15m Mean-Reversion Backtest (1000 bars ≈ 10.4 days, 0.10% fee + 0.05% slip) ===")
    for sym, cfg in ASSETS.items():
        candles = fetch_klines(sym, interval="15m", limit=1000)
        rsis = compute_rsi_series(candles)
        cash = 10_000.0
        qty = 0.0
        entry = 0.0
        trades = 0
        wins = 0
        fees = 0.0
        for i in range(20, len(candles)):
            c = candles[i]
            rsi = rsis[i]
            if qty > 0.0:
                stop_p = entry * (1.0 - cfg["sl"])
                tp_p = entry * (1.0 + cfg["tp"])
                exit_p = None
                if c["low"] <= stop_p:
                    exit_p = stop_p * (1.0 - SLIP_RATE)
                elif c["high"] >= tp_p:
                    exit_p = tp_p * (1.0 - SLIP_RATE)
                elif rsi >= cfg["rsi_sell"]:
                    exit_p = c["close"] * (1.0 - SLIP_RATE)
                if exit_p is not None:
                    gross = qty * exit_p
                    fee = gross * FEE_RATE
                    cash += gross - fee
                    fees += fee
                    pnl = ((exit_p - entry) / entry) * 100.0 - 0.20
                    trades += 1
                    if pnl > 0:
                        wins += 1
                    qty = 0.0
            elif rsi <= cfg["rsi_buy"]:
                alloc = cash * 0.95
                exec_p = c["close"] * (1.0 + SLIP_RATE)
                fee = alloc * FEE_RATE
                qty = (alloc - fee) / exec_p
                cash -= alloc
                fees += fee
                entry = exec_p
        final_eq = cash + (qty * candles[-1]["close"] if qty > 0 else 0.0)
        ret = ((final_eq - 10_000.0) / 10_000.0) * 100.0
        wr = (wins / trades * 100.0) if trades else 0.0
        bh = ((candles[-1]["close"] - candles[20]["close"]) / candles[20]["close"]) * 100.0
        print(
            f"  {sym:8s} | Bot: {ret:+6.2f}% | B&H: {bh:+6.2f}% | Trades: {trades:2d} (WR {wr:4.1f}%) | Fees: ${fees:6.2f}"
        )


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": INTERVAL,
        "initial_cash": 10_000.0,
        "cash": 10_000.0,
        "peak_equity": 10_000.0,
        "max_drawdown_pct": 0.0,
        "total_fees_paid": 0.0,
        "positions": {},
        "last_bar_ms": {},
        "last_prices": {},
        "trades": [],
    }


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def mark_to_market(state: dict) -> float:
    equity = state["cash"]
    for sym, pos in state["positions"].items():
        equity += pos["qty"] * state["last_prices"].get(sym, pos["entry_price"])
    return equity


def run_step() -> None:
    state = load_state()
    state["timeframe"] = INTERVAL
    now_iso = datetime.now(timezone.utc).isoformat()
    actions_log: list[str] = []

    for sym, cfg in ASSETS.items():
        candles = fetch_klines(sym, interval=INTERVAL, limit=120)
        rsis = compute_rsi_series(candles)
        last = candles[-1]
        rsi = rsis[-1]
        state["last_prices"][sym] = last["close"]

        if state["last_bar_ms"].get(sym) == last["open_time_ms"]:
            actions_log.append(f"{sym:8s} @ ${last['close']:9.2f} | RSI {rsi:4.1f} | already evaluated")
            continue
        state["last_bar_ms"][sym] = last["open_time_ms"]

        pos = state["positions"].get(sym)
        if pos is not None:
            stop_p = pos["entry_price"] * (1.0 - cfg["sl"])
            tp_p = pos["entry_price"] * (1.0 + cfg["tp"])
            exit_p = None
            reason = None
            if last["low"] <= stop_p:
                exit_p = stop_p * (1.0 - SLIP_RATE)
                reason = "STOP_LOSS"
            elif last["high"] >= tp_p:
                exit_p = tp_p * (1.0 - SLIP_RATE)
                reason = "TAKE_PROFIT"
            elif rsi >= cfg["rsi_sell"]:
                exit_p = last["close"] * (1.0 - SLIP_RATE)
                reason = "RSI_EXIT"

            if exit_p is not None and reason is not None:
                gross = pos["qty"] * exit_p
                fee = gross * FEE_RATE
                state["cash"] += gross - fee
                state["total_fees_paid"] += fee
                pnl_pct = ((exit_p - pos["entry_price"]) / pos["entry_price"]) * 100.0 - 0.20
                state["trades"].append({
                    "time_utc": now_iso,
                    "symbol": sym,
                    "side": reason,
                    "entry": round(pos["entry_price"], 4),
                    "exit": round(exit_p, 4),
                    "pnl_pct": round(pnl_pct, 3),
                })
                del state["positions"][sym]
                actions_log.append(f"{sym:8s} @ ${exit_p:9.2f} | {reason:11s} ({pnl_pct:+.2f}%)")
                continue

        if pos is None and rsi <= cfg["rsi_buy"]:
            equity = mark_to_market(state)
            alloc = min(state["cash"], equity * cfg["weight"] * 0.95)
            if alloc >= 25.0:
                exec_p = last["close"] * (1.0 + SLIP_RATE)
                fee = alloc * FEE_RATE
                qty = (alloc - fee) / exec_p
                state["cash"] -= alloc
                state["total_fees_paid"] += fee
                state["positions"][sym] = {
                    "qty": qty,
                    "entry_price": exec_p,
                    "entry_utc": now_iso,
                }
                actions_log.append(f"{sym:8s} @ ${exec_p:9.2f} | BUY ${alloc:.2f} (RSI {rsi:.1f})")
            else:
                actions_log.append(f"{sym:8s} @ ${last['close']:9.2f} | RSI {rsi:4.1f} | BUY skipped (no cash)")
        else:
            pos_tag = "IN_POS" if pos else "FLAT"
            actions_log.append(f"{sym:8s} @ ${last['close']:9.2f} | RSI {rsi:4.1f} | {pos_tag:6s} | HOLD")

    equity = mark_to_market(state)
    state["peak_equity"] = max(state["peak_equity"], equity)
    dd = ((state["peak_equity"] - equity) / state["peak_equity"]) * 100.0 if state["peak_equity"] > 0 else 0.0
    state["max_drawdown_pct"] = max(state["max_drawdown_pct"], dd)
    state["updated_utc"] = now_iso
    save_state(state)

    print(f"=== quant-rs 15m Live Paper Step ({now_iso[:19]}Z) ===")
    for line in actions_log:
        print(" ", line)
    ret_pct = ((equity - state["initial_cash"]) / state["initial_cash"]) * 100.0
    print(f"Equity: ${equity:,.2f} ({ret_pct:+.2f}%) | Cash: ${state['cash']:,.2f} | MaxDD: -{state['max_drawdown_pct']:.2f}%")


def print_status() -> None:
    state = load_state()
    equity = mark_to_market(state)
    ret_pct = ((equity - state["initial_cash"]) / state["initial_cash"]) * 100.0
    print(f"=== quant-rs {state.get('timeframe', INTERVAL)} Paper Portfolio Status (0 EUR Risk) ===")
    print(f"Created:       {state.get('created_utc', 'n/a')}")
    print(f"Last Updated:  {state.get('updated_utc', 'never')}")
    print(f"Equity:        ${equity:,.2f} ({ret_pct:+.2f}%)")
    print(f"Free Cash:     ${state['cash']:,.2f}")
    print(f"Max Drawdown:  -{state['max_drawdown_pct']:.2f}%")
    print(f"Fees Paid:     ${state['total_fees_paid']:.2f}")
    print(f"Open Pos:      {len(state['positions'])}")
    for sym, pos in state["positions"].items():
        cur = state["last_prices"].get(sym, pos["entry_price"])
        upnl = ((cur - pos["entry_price"]) / pos["entry_price"]) * 100.0
        print(f"  {sym:8s} qty={pos['qty']:.6f} entry=${pos['entry_price']:.2f} cur=${cur:.2f} ({upnl:+.2f}%)")
    print(f"Closed Trades: {len(state['trades'])}")
    for t in state["trades"][-5:]:
        print(f"  {t['time_utc'][:19]}Z {t['symbol']:8s} {t['side']:11s} {t['pnl_pct']:+.2f}%")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live 15m zero-risk paper trader for quant-rs.")
    parser.add_argument("cmd", choices=["backtest", "step", "status"])
    args = parser.parse_args()
    if args.cmd == "backtest":
        run_backtest_15m()
    elif args.cmd == "step":
        run_step()
    else:
        print_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
