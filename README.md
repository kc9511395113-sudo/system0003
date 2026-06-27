# HSI 5-Minute Automatic Signal System Dashboard

A clean Streamlit web app that runs the complete 5-minute multi-criteria trading signal logic for the Hang Seng Index and all its constituents.

## Features

- **Full HSI coverage** — All ~88–93 constituent stocks + the index itself (`^HSI`) for options trading
- **Buy & Sell signals** using symmetric 4-criteria confluence:
  1. VWAP Pullback / Rejection + Volume
  2. EMA9/20 Crossover + Volume surge
  3. RSI exiting overbought/oversold + confirmation
  4. Positive / Negative Volume Inflow
- **Smart visualization** — Buy signals plotted at the **low** of the bar, sell signals at the **high**
- **Automatic Engine Simulator** — Simulates what happens when a new closed 5-minute bar arrives (only active during HK trading hours 09:30–16:00 HKT)
- **Interactive Scanner** — Click any row in the results table to instantly view that stock’s signal chart
- Real-time HK market clock + status
- Daily MA Crossover backtester (50/200) for reference

## Run the Website

```powershell
cd "$env:USERPROFILE\Projects\hsi_trading_website"

pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Main Tabs

1. **🚀 Automatic Live Simulator**  
   Click the button to simulate a new 5m bar arrival. Shows buy/sell signals with suggested actions.

2. **📡 Signal Scanner**  
   Scan any combination of stocks + ^HSI.  
   Results table is interactive — **click a row** (or the ticker) to see the detailed 5-minute chart with both buy and sell markers.

3. **📈 MA Crossover Backtest**  
   Quick daily 50/200 MA system for comparison.

## Signal Logic

The system looks for **confluence** across the four criteria.  
A signal fires when the total score ≥ 3 **or** a primary signal + at least one secondary.

- Buys are biased toward the **low** of the bar.
- Sells are biased toward the **high** of the bar.

The exact same `generate_signals()` and `calculate_indicators()` functions are used in both this website and the production Futu scripts.

## Important Notes

- Data is fetched via **yfinance** (demo only). Real-time execution uses the separate Futu scripts.
- Volume filters are relaxed for `^HSI` because index volume can be low or zero.
- "Shares per signal" is a fixed size for simulation. Consider using dollar-based or risk-based sizing in live trading.
- The app respects Hong Kong trading hours and resets daily counters automatically.

## Related Production Scripts

For actual automated trading with order placement:
- `futu_live_feed.py` — Core class with data feed + trading logic
- `live_futu_signal_system.py` — Ready-to-run example

## Customization

You can easily:
- Change the default tickers in the sidebar
- Adjust `qty_per_signal` and max trades per day
- Tweak the criteria thresholds directly in the code
- Add stop-loss or take-profit logic in the simulator

Enjoy exploring the signals!