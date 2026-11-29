#!/usr/bin/env python3
"""
Zero-Risk Live Paper-Trading Runner for `quant-rs` (No API Key Required).

Fetches live 4h OHLCV candles from Binance Public API for BTCUSDT, ETHUSDT, SOLUSDT,
applies the Walk-Forward-validated Macro-EMA + RSI + Hard Stop-Loss rules with realistic
0.10% fees and 0.05% slippage, and persists the virtual $10,000 portfolio in
`data/paper_portfolio.json`.

Usage:
    python3 scripts/paper_trader.py step     # Run one idempotent evaluation cycle
    python3 scripts/paper_trader.py status   # Print current virtual portfolio dashboard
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

FEE_RATE = 0.0010   # 10 bps Binance spot taker fee
SLIP_RATE = 0.0005  # 5 bps simulated slippage

# Walk-Forward validated parameters per symbol (equal 1/3 capital cap each)
ASSETS = {
    "BTCUSDT": {"fast": 12, "slow": 50, "macro": 200, "stop_loss": 0.03, "weight": 1 / 3},
    "ETHUSDT": {"fast": 8,  "slow": 50, "macro": 80,  "stop_loss": 0.05, "weight": 1 / 3},
    "SOLUSDT": {"fast": 20, "slow": 21, "macro": 80,  "stop_loss": 0.05, "weight": 1 / 3},
}


def fetch_klines(symbol: str, interval: str = "4h", limit: int = 260) -> list[dict]:
    qs = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "limit": limit})
    url = f"{BINANCE_PUBLIC}/api/v3/klines?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-rs-paper/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    # Drop the still-open final bar so signals only use closed candles (zero look-ahead)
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


def compute_indicators(candles: list[dict], fast_p: int, slow_p: int, macro_p: int) -> dict:
    def ema_series(period: int) -> float:
        k = 2.0 / (period + 1.0)
        val = candles[0]["close"]
        for c in candles[1:]:
            val = c["close"] * k + val * (1.0 - k)
        return val

    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(1, len(candles)):
        delta = candles[i]["close"] - candles[i - 1]["close"]
        avg_gain = (avg_gain * 13.0 + max(delta, 0.0)) / 14.0
        avg_loss = (avg_loss * 13.0 + max(-delta, 0.0)) / 14.0
    rsi = 100.0 if (avg_loss == 0 and avg_gain > 0) else (50.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss))

    last = candles[-1]
    return {
        "open_time_ms": last["open_time_ms"],
        "close": last["close"],
        "low": last["low"],
        "fast": ema_series(fast_p),
        "slow": ema_series(slow_p),
        "macro": ema_series(macro_p),
        "rsi": rsi,
    }


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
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
        price = state["last_prices"].get(sym, pos["entry_price"])
        equity += pos["qty"] * price
    return equity


def run_step() -> None:
    state = load_state()
    now_iso = datetime.now(timezone.utc).isoformat()
    actions_log: list[str] = []

    for sym, cfg in ASSETS.items():
        candles = fetch_klines(sym, interval="4h", limit=260)
        ind = compute_indicators(candles, cfg["fast"], cfg["slow"], cfg["macro"])
        state["last_prices"][sym] = ind["close"]

        # Idempotent guard: skip if we already evaluated this exact closed 4h bar
        if state["last_bar_ms"].get(sym) == ind["open_time_ms"]:
            actions_log.append(f"{sym:8s} @ ${ind['close']:9.2f} | already evaluated (HOLD)")
            continue
        state["last_bar_ms"][sym] = ind["open_time_ms"]

        pos = state["positions"].get(sym)
        bull_macro = ind["close"] > ind["macro"]

        # 1. Hard stop-loss check
        if pos is not None:
            stop_price = pos["entry_price"] * (1.0 - cfg["stop_loss"])
            if ind["low"] <= stop_price:
                exec_price = stop_price * (1.0 - SLIP_RATE)
                gross = pos["qty"] * exec_price
                fee = gross * FEE_RATE
                state["cash"] += gross - fee
                state["total_fees_paid"] += fee
                pnl_pct = ((exec_price - pos["entry_price"]) / pos["entry_price"]) * 100.0 - 0.20
                state["trades"].append({
                    "time_utc": now_iso,
                    "symbol": sym,
                    "side": "STOP_LOSS",
                    "entry": round(pos["entry_price"], 4),
                    "exit": round(exec_price, 4),
                    "pnl_pct": round(pnl_pct, 3),
                })
                del state["positions"][sym]
                actions_log.append(f"{sym:8s} @ ${exec_price:9.2f} | STOP-LOSS EXIT ({pnl_pct:+.2f}%)")
                continue

        # 2. Entry / Exit evaluation
        if pos is None and bull_macro and ind["fast"] > ind["slow"] and 45.0 <= ind["rsi"] <= 70.0:
            equity = mark_to_market(state)
            alloc = min(state["cash"], equity * cfg["weight"] * 0.95)
            if alloc >= 25.0:
                exec_price = ind["close"] * (1.0 + SLIP_RATE)
                fee = alloc * FEE_RATE
                qty = (alloc - fee) / exec_price
                state["cash"] -= alloc
                state["total_fees_paid"] += fee
                state["positions"][sym] = {
                    "qty": qty,
                    "entry_price": exec_price,
                    "entry_utc": now_iso,
                }
                actions_log.append(f"{sym:8s} @ ${exec_price:9.2f} | BUY ${alloc:.2f} (RSI {ind['rsi']:.1f})")
            else:
                actions_log.append(f"{sym:8s} @ ${ind['close']:9.2f} | SIGNAL BUY (insufficient free cash)")
        elif pos is not None and (ind["fast"] < ind["slow"] or not bull_macro):
            exec_price = ind["close"] * (1.0 - SLIP_RATE)
            gross = pos["qty"] * exec_price
            fee = gross * FEE_RATE
            state["cash"] += gross - fee
            state["total_fees_paid"] += fee
            pnl_pct = ((exec_price - pos["entry_price"]) / pos["entry_price"]) * 100.0 - 0.20
            state["trades"].append({
                "time_utc": now_iso,
                "symbol": sym,
                "side": "SELL",
                "entry": round(pos["entry_price"], 4),
                "exit": round(exec_price, 4),
                "pnl_pct": round(pnl_pct, 3),
            })
            del state["positions"][sym]
            actions_log.append(f"{sym:8s} @ ${exec_price:9.2f} | SELL EXIT ({pnl_pct:+.2f}%)")
        else:
            regime_lbl = "BULL" if bull_macro else "BEAR/CASH"
            actions_log.append(
                f"{sym:8s} @ ${ind['close']:9.2f} | {regime_lbl:9s} | RSI {ind['rsi']:4.1f} | HOLD"
            )

    equity = mark_to_market(state)
    state["peak_equity"] = max(state["peak_equity"], equity)
    dd = ((state["peak_equity"] - equity) / state["peak_equity"]) * 100.0 if state["peak_equity"] > 0 else 0.0
    state["max_drawdown_pct"] = max(state["max_drawdown_pct"], dd)
    state["updated_utc"] = now_iso
    save_state(state)

    print(f"=== quant-rs Live Paper Step ({now_iso[:19]}Z) ===")
    for line in actions_log:
        print(" ", line)
    ret_pct = ((equity - state["initial_cash"]) / state["initial_cash"]) * 100.0
    print(f"Equity: ${equity:,.2f} ({ret_pct:+.2f}%) | Cash: ${state['cash']:,.2f} | MaxDD: -{state['max_drawdown_pct']:.2f}%")


def print_status() -> None:
    state = load_state()
    equity = mark_to_market(state)
    ret_pct = ((equity - state["initial_cash"]) / state["initial_cash"]) * 100.0
    print("=== quant-rs Paper Portfolio Status (0 EUR Risk) ===")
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
        print(f"  {t['time_utc'][:19]}Z {t['symbol']:8s} {t['side']:9s} {t['pnl_pct']:+.2f}%")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live zero-risk paper trader for quant-rs.")
    parser.add_argument("cmd", choices=["step", "status"])
    args = parser.parse_args()
    if args.cmd == "step":
        run_step()
    else:
        print_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
