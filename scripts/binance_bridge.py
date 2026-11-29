#!/usr/bin/env python3
"""
Zero-dependency Binance Public Data Fetcher + Binance Spot Testnet Paper-Trading Bridge.
Reads credentials strictly from environment variables or local `.env` (NEVER hardcoded).

Usage:
  # 1. Download 1,000 real historical BTC/USDT 1h candles (no API key needed)
  python3 scripts/binance_bridge.py fetch-candles --symbol BTCUSDT --interval 1h --limit 1000 --out data/btcusdt_1h.csv

  # 2. Query local LLM (e.g. Qwen3.6-35B-A3B or AREX-2 on :8080) for Macro Regime
  python3 scripts/binance_bridge.py llm-regime --csv data/btcusdt_1h.csv --endpoint http://127.0.0.1:8080/v1

  # 3. Check Binance Spot Testnet balance (requires BINANCE_TESTNET_API_KEY & BINANCE_TESTNET_API_SECRET in .env)
  python3 scripts/binance_bridge.py testnet-account
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BINANCE_PUBLIC = "https://api.binance.com"
BINANCE_TESTNET = "https://testnet.binance.vision"


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def fetch_candles(symbol: str, interval: str, limit: int, out_path: Path) -> None:
    qs = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "limit": limit})
    url = f"{BINANCE_PUBLIC}/api/v3/klines?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-rs/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        klines = json.loads(resp.read().decode("utf-8"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("open_time_ms,open,high,low,close,volume\n")
        for k in klines:
            fh.write(f"{k[0]},{k[1]},{k[2]},{k[3]},{k[4]},{k[5]}\n")
    print(f"Saved {len(klines)} real {symbol} ({interval}) candles to {out_path}")


def query_local_llm_regime(csv_path: Path, endpoint: str, model: str) -> str:
    lines = [l.strip() for l in csv_path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("open_time")]
    recent = lines[-12:]
    prompt = (
        "You are a quantitative risk regime classifier. Based on the last 12 hourly BTC/USDT OHLCV bars below, "
        "reply with ONLY one word: bullish, neutral, or risk-off.\n\n"
        + "\n".join(recent)
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 32,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"].strip().lower()
    for r in ("risk-off", "bullish", "neutral"):
        if r in raw:
            print(r)
            return r
    print("neutral")
    return "neutral"


def testnet_account() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    api_key = os.environ.get("BINANCE_TESTNET_API_KEY", "")
    api_secret = os.environ.get("BINANCE_TESTNET_API_SECRET", "")
    if not api_key or not api_secret:
        print("Set BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_API_SECRET in `.env` first.", file=sys.stderr)
        sys.exit(2)

    ts = int(time.time() * 1000)
    query = f"timestamp={ts}"
    sig = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    url = f"{BINANCE_TESTNET}/api/v3/account?{query}&signature={sig}"
    req = urllib.request.Request(url, headers={"X-MBX-APIKEY": api_key, "User-Agent": "quant-rs/0.1"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    balances = [b for b in data.get("balances", []) if float(b["free"]) > 0 or float(b["locked"]) > 0]
    print(f"Binance Spot Testnet connected. Non-zero balances ({len(balances)}):")
    for b in balances[:10]:
        print(f"  {b['asset']:6s} free={b['free']} locked={b['locked']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Binance data & Spot Testnet bridge for quant-rs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch-candles")
    p_fetch.add_argument("--symbol", default="BTCUSDT")
    p_fetch.add_argument("--interval", default="1h")
    p_fetch.add_argument("--limit", type=int, default=1000)
    p_fetch.add_argument("--out", default="data/btcusdt_1h.csv")

    p_llm = sub.add_parser("llm-regime")
    p_llm.add_argument("--csv", required=True)
    p_llm.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    p_llm.add_argument("--model", default="local-model")

    sub.add_parser("testnet-account")

    args = parser.parse_args()
    if args.cmd == "fetch-candles":
        fetch_candles(args.symbol, args.interval, args.limit, Path(args.out))
    elif args.cmd == "llm-regime":
        query_local_llm_regime(Path(args.csv), args.endpoint, args.model)
    elif args.cmd == "testnet-account":
        testnet_account()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
