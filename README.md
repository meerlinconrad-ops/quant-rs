# 📈 `quant-rs` — Deterministic Rust `Strategy → Trigger → Action` Backtester + Binance Testnet & Local-AI Regime Bridge

[![CI](https://github.com/meerlinconrad-ops/quant-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/meerlinconrad-ops/quant-rs/actions/workflows/ci.yml)
[![Live WASM Playground](https://img.shields.io/badge/Live_Demo-WASM_Backtester-38bdf8.svg)](https://meerlinconrad-ops.github.io/quant-rs/)
[![Rust](https://img.shields.io/badge/Rust-forbid(unsafe__code)-orange.svg)](https://www.rust-lang.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-0_(Pure_std)-brightgreen.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Institutional `Strategy → Trigger → Action` backtesting architecture in zero-dependency `#![forbid(unsafe_code)]` Rust — with realistic Binance taker fees, slippage, intrabar hard stop-losses, local-LLM macro regime filtering, GRPO/LoRA trajectory export, and a [Live Rust-to-WASM Browser Backtester](https://meerlinconrad-ops.github.io/quant-rs/).**

---

## 🌐 Live Browser Backtester (100% Client-Side Rust → WASM)

Run `EmaRsiTrigger` and `TrendFilteredTrigger` directly in your browser with interactive stop-loss, fee, slippage, and LLM-regime controls, SVG Equity Curve vs. Buy & Hold, and live GRPO/LoRA JSONL export:

👉 **[Launch `quant-rs` Live WASM Backtester](https://meerlinconrad-ops.github.io/quant-rs/)**

---

## Architecture

- **`Strategy` (`RiskConfig`):** Starting equity, Binance fees (`10 bps`), slippage (`5 bps`), hard intrabar stop-loss (`3%`), and position cap.
- **`Trigger` (`EmaRsiTrigger`):** Evaluates OHLCV bars sequentially with zero look-ahead bias, gated by an optional local-LLM macro `Regime` (`bullish` / `neutral` / `risk-off`).
- **`Action` (`Buy` / `SellAll` / `Hold`):** Executed deterministically in Rust; emits fee-adjusted `(state, action, reward_pct)` JSONL trajectories for local MLX / GRPO post-training.

## Quickstart

```bash
# 1. Fetch 1,000 real BTC/USDT 1h candles from Binance Public API (no key needed)
python3 scripts/binance_bridge.py fetch-candles --symbol BTCUSDT --interval 1h --limit 1000 --out data/btcusdt_1h.csv

# 2. Run deterministic Rust backtest + export GRPO/LoRA trajectories
cargo run --release -- --csv data/btcusdt_1h.csv --fast 12 --slow 26 --stop-loss 0.03 --export-trajectories data/trajectories.jsonl

# 3. Run Zero-Risk Live Paper Trader (virtual $10,000 portfolio on live BTC/ETH/SOL 4h candles, no API key needed)
python3 scripts/paper_trader.py step
python3 scripts/paper_trader.py status

# 4. Optional: Connect Binance Spot Testnet (put keys in local `.env` — never commit!)
cp .env.example .env
python3 scripts/binance_bridge.py testnet-account
```

## Key Guarantees & Testing

- **Zero External Rust Dependencies (`#![forbid(unsafe_code)]`):** Deterministic execution using only the Rust standard library.
- **No Look-Ahead Bias:** Sequential bar-by-bar evaluation with intrabar hard stop-loss enforcement.
- **GRPO / LoRA Trajectory Export:** Emits fee- and slippage-adjusted `(state, action, reward_pct)` JSONL records for local Apple Silicon MLX / GRPO post-training.

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```
