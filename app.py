import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, time as dt_time, timedelta
import pytz
from zoneinfo import ZoneInfo
import requests

# ====================== PAGE CONFIG ======================
st.set_page_config(
    page_title="HSI 5-Min Automatic Signal System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================== CONSTANTS & HELPERS (from our code) ======================
HK_TZ = ZoneInfo("Asia/Hong_Kong")
TRADING_START = dt_time(9, 30)
TRADING_END = dt_time(16, 0)

HSI_TICKERS = ["^HSI"] + sorted([
    # Complete HSI constituents (~88-93 stocks as of mid-2026)
    # ^HSI (the index itself) is prepended for options trading
    '0001.HK', '0002.HK', '0003.HK', '0005.HK', '0006.HK', '0012.HK', '0016.HK', '0027.HK',
    '0066.HK', '0101.HK', '0175.HK', '0241.HK', '0267.HK', '0285.HK', '0288.HK', '0291.HK',
    '0300.HK', '0316.HK', '0322.HK', '0386.HK', '0388.HK', '0669.HK', '0688.HK', '0700.HK',
    '0762.HK', '0823.HK', '0836.HK', '0857.HK', '0868.HK', '0881.HK', '0883.HK', '0939.HK',
    '0941.HK', '0960.HK', '0968.HK', '0981.HK', '0992.HK', '1024.HK', '1038.HK', '1044.HK',
    '1088.HK', '1093.HK', '1099.HK', '1109.HK', '1113.HK', '1177.HK', '1209.HK', '1211.HK',
    '1299.HK', '1378.HK', '1398.HK', '1519.HK', '1810.HK', '1876.HK', '1928.HK', '1929.HK',
    '1997.HK', '2015.HK', '2020.HK', '2057.HK', '2269.HK', '2313.HK', '2318.HK', '2319.HK',
    '2331.HK', '2359.HK', '2382.HK', '2388.HK', '2600.HK', '2618.HK', '2628.HK', '2688.HK',
    '2899.HK', '3690.HK', '3692.HK', '3968.HK', '3988.HK', '6160.HK', '6618.HK', '6690.HK',
    '6862.HK', '9618.HK', '9633.HK', '9888.HK', '9961.HK', '9988.HK', '9992.HK', '9999.HK'
])

def is_hk_trading_hours(dt: datetime) -> bool:
    """Check if datetime is within HKEX trading hours."""
    if dt.tzinfo is None:
        hk_dt = dt.replace(tzinfo=HK_TZ)
    else:
        hk_dt = dt.astimezone(HK_TZ)
    if hk_dt.weekday() >= 5:
        return False
    t = hk_dt.time()
    return TRADING_START <= t < TRADING_END

def get_hk_now():
    return datetime.now(HK_TZ)

def to_futu_code(ticker: str) -> str:
    t = ticker.upper().replace('.HK', '').strip()
    if t.isdigit():
        t = t.zfill(5)
    return f"HK.{t}"

# ====================== CORE SIGNAL LOGIC (ported & cleaned from previous code) ======================
def calculate_vwap(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Guard against missing columns (can happen with bad data or outside-hour filters)
    required = ['high', 'low', 'close', 'volume']
    if not all(col in df.columns for col in required):
        return df  # avoid crash; caller will handle empty/short df

    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['tpv'] = df['typical_price'] * df['volume']
    df['date'] = pd.to_datetime(df.index).normalize()
    df['cum_tpv'] = df.groupby('date')['tpv'].cumsum()
    df['cum_vol'] = df.groupby('date')['volume'].cumsum()
    df['vwap'] = df['cum_tpv'] / df['cum_vol']
    df = df.drop(columns=['date'], errors='ignore')
    return df

def calculate_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta.where(delta < 0, 0.0))
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or len(df) < 10:
        return df
    df = df.copy()
    df = calculate_vwap(df)
    df['ema9'] = calculate_ema(df['close'], 9)
    df['ema20'] = calculate_ema(df['close'], 20)
    df['rsi14'] = calculate_rsi(df['close'], 14)
    df['vol_ma'] = df['volume'].rolling(20, min_periods=5).mean()
    df['rel_vol'] = df['volume'] / df['vol_ma']
    df['bullish_candle'] = df['close'] > df['open']
    df['bearish_candle'] = df['close'] < df['open']
    df['vol_increase'] = df['volume'] > df['volume'].shift(1) * 1.1
    df['positive_inflow'] = (df['bullish_candle'] & df['vol_increase'] & (df['rel_vol'] > 1.2))
    df['negative_inflow'] = (df['bearish_candle'] & df['vol_increase'] & (df['rel_vol'] > 1.2))
    return df

def check_criterion_1_vwap(df: pd.DataFrame) -> pd.Series:
    vwap = df['vwap']
    close = df['close']
    low = df['low']
    rel_vol = df['rel_vol']
    bullish = df['bullish_candle']
    # Use low for pullback conditions to favor buying at lower prices of the bar
    low_near_vwap = (abs(low - vwap) / vwap < 0.003)
    pullback = low_near_vwap & bullish & (rel_vol > 1.5) & (low > vwap * 0.997)
    # Breakout confirmed on close (strength)
    prev_close = close.shift(1)
    prev_vwap = vwap.shift(1)
    breakout = (close > vwap) & (prev_close <= prev_vwap) & (rel_vol > 1.8)
    return (pullback | breakout).astype(int)

def check_criterion_2_ema(df: pd.DataFrame) -> pd.Series:
    ema_cross = (df['ema9'] > df['ema20']) & (df['ema9'].shift(1) <= df['ema20'].shift(1))
    vol_surge = df['rel_vol'] > 1.5
    # Use low > vwap for more conservative "buy low" entry
    above_vwap = df['low'] > df['vwap']
    return (ema_cross & vol_surge & above_vwap).astype(int)

def check_criterion_3_rsi(df: pd.DataFrame) -> pd.Series:
    rsi_cross = (df['rsi14'] > 30) & (df['rsi14'].shift(1) <= 30)
    # Use low for confirmation to trigger on dips
    confirmation = df['bullish_candle'] | (df['low'] > df['vwap']) | (df['low'] > df['ema9'])
    return (rsi_cross & confirmation).astype(int)

def check_criterion_4_volume_inflow(df: pd.DataFrame) -> pd.Series:
    return df['positive_inflow'].astype(int)


# ==================== BEARISH (SELL) CRITERIA ====================
def check_criterion_1_vwap_bearish(df: pd.DataFrame) -> pd.Series:
    """Bearish VWAP: Rejection from above or breakdown with volume"""
    vwap = df['vwap']
    close = df['close']
    high = df['high']
    rel_vol = df['rel_vol']
    bearish = df['bearish_candle']

    # Rejection using high (sell at higher price of the bar)
    high_near_vwap = (abs(high - vwap) / vwap < 0.003)
    rejection = high_near_vwap & bearish & (rel_vol > 1.5) & (high < vwap * 1.003)

    # Breakdown below VWAP
    prev_close = close.shift(1)
    prev_vwap = vwap.shift(1)
    breakdown = (close < vwap) & (prev_close >= prev_vwap) & (rel_vol > 1.8)
    return (rejection | breakdown).astype(int)


def check_criterion_2_ema_bearish(df: pd.DataFrame) -> pd.Series:
    """Bearish EMA cross + volume"""
    ema_cross = (df['ema9'] < df['ema20']) & (df['ema9'].shift(1) >= df['ema20'].shift(1))
    vol_surge = df['rel_vol'] > 1.5
    below_vwap = df['high'] < df['vwap']  # conservative: even high is below
    return (ema_cross & vol_surge & below_vwap).astype(int)


def check_criterion_3_rsi_bearish(df: pd.DataFrame) -> pd.Series:
    """RSI exiting overbought"""
    rsi_cross = (df['rsi14'] < 70) & (df['rsi14'].shift(1) >= 70)
    confirmation = df['bearish_candle'] | (df['high'] < df['vwap']) | (df['high'] < df['ema9'])
    return (rsi_cross & confirmation).astype(int)


def check_criterion_4_volume_inflow_bearish(df: pd.DataFrame) -> pd.Series:
    """Negative volume inflow (selling pressure)"""
    return df['negative_inflow'].astype(int)

def generate_signals(df: pd.DataFrame, min_score: int = 2) -> pd.DataFrame:
    if len(df) < 30:
        df = df.copy()
        df['buy_signal'] = 0
        df['signal_score'] = 0
        df['sell_signal'] = 0
        df['sell_score'] = 0
        df['crit1_vwap_bear'] = 0
        df['crit2_ema_bear'] = 0
        df['crit3_rsi_bear'] = 0
        df['crit4_vol_bear'] = 0
        return df
    df = calculate_indicators(df)
    df['crit1_vwap'] = check_criterion_1_vwap(df)
    df['crit2_ema'] = check_criterion_2_ema(df)
    df['crit3_rsi'] = check_criterion_3_rsi(df)
    df['crit4_vol'] = check_criterion_4_volume_inflow(df)

    # Bearish criteria
    df['crit1_vwap_bear'] = check_criterion_1_vwap_bearish(df)
    df['crit2_ema_bear'] = check_criterion_2_ema_bearish(df)
    df['crit3_rsi_bear'] = check_criterion_3_rsi_bearish(df)
    df['crit4_vol_bear'] = check_criterion_4_volume_inflow_bearish(df)

    df['signal_score'] = df[['crit1_vwap','crit2_ema','crit3_rsi','crit4_vol']].sum(axis=1)
    primary = (df['crit1_vwap'] == 1) | (df['crit2_ema'] == 1)
    secondary = df['crit3_rsi'] + df['crit4_vol']
    df['buy_signal'] = ((primary & (secondary >= 1)) | (df['signal_score'] >= 3)).astype(int)
    # Final filter uses low to prefer signals where the bar's low is still above vwap (buy the dip)
    df['buy_signal'] = (df['buy_signal'] & (df['rel_vol'] > 1.2) & (df['low'] > df['vwap'] * 0.99)).astype(int)

    # Sell signal logic (symmetric, using high for "sell high")
    df['sell_score'] = df[['crit1_vwap_bear','crit2_ema_bear','crit3_rsi_bear','crit4_vol_bear']].sum(axis=1)
    primary_bear = (df['crit1_vwap_bear'] == 1) | (df['crit2_ema_bear'] == 1)
    secondary_bear = df['crit3_rsi_bear'] + df['crit4_vol_bear']
    df['sell_signal'] = ((primary_bear & (secondary_bear >= 1)) | (df['sell_score'] >= 3)).astype(int)
    df['sell_signal'] = (df['sell_signal'] & (df['rel_vol'] > 1.2) & (df['high'] < df['vwap'] * 1.01)).astype(int)

    return df


def plot_stock_signals(ticker: str):
    """Generate and display the signal chart for a given ticker."""
    df = load_5m_data(ticker)
    if df.empty or len(df) < 30:
        st.warning(f"Not enough data for {ticker}")
        return

    signaled = generate_signals(df)
    latest = signaled.iloc[-1]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(signaled.index, signaled["close"], label="Close", color="black", linewidth=1.2, alpha=0.85)
    ax.plot(signaled.index, signaled["vwap"], label="VWAP", color="orange", alpha=0.75)

    buys = signaled[signaled["buy_signal"] == 1]
    if not buys.empty:
        # Plot buy signals at the LOW of the bar (not close) so they appear at the lower price
        ax.scatter(buys.index, buys["low"], marker="^", color="green", s=100, label="Buy Signal @ Low", zorder=5)

    sells = signaled[signaled["sell_signal"] == 1]
    if not sells.empty:
        # Plot sell signals at the HIGH of the bar (symmetric to buy at low)
        ax.scatter(sells.index, sells["high"], marker="v", color="red", s=100, label="Sell Signal @ High", zorder=5)

    ax.set_title(f"{ticker} — 5m Signals | Buy Score: {int(latest['signal_score'])} | Sell Score: {int(latest.get('sell_score', 0))} | Close: {latest['close']:.2f}")
    ax.set_ylabel("Price (HKD)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)

    # Show criteria breakdown for the latest bar
    st.caption(
        f"**Latest bar criteria (Buy)**: "
        f"VWAP={int(latest['crit1_vwap'])}, EMA={int(latest['crit2_ema'])}, "
        f"RSI={int(latest['crit3_rsi'])}, Vol={int(latest['crit4_vol'])} | "
        f"**Sell**: VWAP={int(latest.get('crit1_vwap_bear',0))}, "
        f"EMA={int(latest.get('crit2_ema_bear',0))}, "
        f"RSI={int(latest.get('crit3_rsi_bear',0))}, Vol={int(latest.get('crit4_vol_bear',0))} | "
        f"Rel Vol: {latest['rel_vol']:.2f}"
    )


def send_telegram_signal(token: str, chat_id: str, message: str) -> bool:
    """Send a message via Telegram Bot API. Returns True if sent successfully."""
    if not token or not chat_id:
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "HTML"
        }
        response = requests.post(url, json=payload, timeout=10)
        if response.status_code == 200:
            return True
        else:
            print(f"Telegram error: {response.text}")
            return False
    except Exception as e:
        print(f"Telegram send failed: {e}")
        return False


# ====================== DATA LOADER ======================
@st.cache_data(ttl=60)
def load_5m_data(ticker: str, period: str = "5d"):
    """Load 5-minute data (uses yfinance for web demo)."""
    try:
        df = yf.download(ticker, period=period, interval="5m", progress=False, auto_adjust=True)
        if df.empty:
            return pd.DataFrame()

        # IMPORTANT FIX: yfinance (esp. recent versions) often returns MultiIndex columns
        # like MultiIndex([('Open', '0700.HK'), ('High', '0700.HK'), ...])
        # Selecting df['volume'] then returns a DataFrame (not Series), causing:
        # "ValueError: Cannot set a DataFrame with multiple columns to the single column tpv"
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.rename(columns=str.lower)
        if "adj close" in df.columns:
            df = df.drop(columns=["adj close"])

        if ticker == "^HSI":
            # For the index, volume is often 0 or not reliable.
            # Use a dummy value so rel_vol calculations don't break (volume filters will be neutral).
            df["volume"] = df.get("volume", pd.Series(1, index=df.index)).fillna(1).replace(0, 1)
        else:
            df = df[df["volume"] > 0]

        # Filter to approximate HK hours
        df = df.between_time("09:30", "16:00")
        return df
    except Exception as e:
        st.error(f"Error loading {ticker}: {e}")
        return pd.DataFrame()

# ====================== UI ======================
st.title("📊 HSI 5-Minute Automatic Signal System")
st.markdown("**Event-driven website** — Reacts automatically on every new closed 5-minute bar **only during Hong Kong trading hours (09:30–16:00 HKT)**.\n\nIncludes **^HSI** (the index) for HSI index options trading in addition to all constituent stocks.")

# Sidebar
with st.sidebar:
    st.header("⚙️ System Configuration")
    selected_tickers = st.multiselect(
        "HSI Index + Constituents (includes ^HSI for options)",
        HSI_TICKERS,
        default=["^HSI", "0700.HK", "0005.HK", "1299.HK", "9988.HK", "1810.HK", "3690.HK", "2318.HK"]
    )
    st.divider()
    st.subheader("Risk & Execution")
    qty_per_signal = st.number_input("Shares per signal", value=250, step=50)
    max_trades_day = st.number_input("Max trades per ticker per day", value=5, min_value=1)
    st.caption("Note: Real execution uses the Futu script. This web app is a powerful demo + monitor.")

    st.divider()
    st.subheader("Telegram Alerts (optional)")
    telegram_token = st.text_input(
        "Bot Token", 
        type="password", 
        help="Create a bot with @BotFather in Telegram to get the token"
    )
    telegram_chat_id = st.text_input(
        "Chat ID", 
        help="Your Telegram user ID or group ID. Message the bot and use /getUpdates or a tool like userinfobot"
    )

    if st.button("Send Test Message"):
        test_msg = "✅ Test alert from HSI 5-Minute Signal Dashboard"
        if send_telegram_signal(telegram_token, telegram_chat_id, test_msg):
            st.success("Test message sent to Telegram!")
        else:
            st.error("Failed to send. Check your Bot Token and Chat ID.")

    st.caption("How to get Chat ID: 1) Create bot with @BotFather 2) Message your bot 3) Visit https://api.telegram.org/bot<TOKEN>/getUpdates and look for 'id' in chat.")

    st.divider()
    st.subheader("About the Automatic Engine")
    st.markdown("""
    - Subscribes to 5m bars (via Futu in the Python version)
    - On **new closed bar** arrival:
      1. Run 4-criteria confluence
      2. Check trading hours + daily limits + position
      3. Place order automatically (in production script)
    - **This website simulates the exact logic.**
    - **^HSI** is included for trading HSI index options.
    """)

# HK Market Clock
hk_now = get_hk_now()
market_open = is_hk_trading_hours(hk_now)
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Hong Kong Time (HKT)", hk_now.strftime("%Y-%m-%d %H:%M:%S"))
with col2:
    st.metric("Market Status", "🟢 OPEN" if market_open else "🔴 CLOSED", 
              "09:30–16:00 HKT, Mon–Fri" if market_open else "Next open: 09:30 HKT")
with col3:
    st.metric("Automatic Engine", "ACTIVE (simulated)" if market_open else "IDLE (outside hours)")

st.divider()

# ====================== TAB 1: AUTOMATIC LIVE SIMULATOR ======================
tab1, tab2, tab3 = st.tabs(["🚀 Automatic Live Simulator", "📡 Signal Scanner", "📈 MA Crossover Backtest"])

with tab1:
    st.header("Automatic Bar-Triggered System (Exact Logic from Python Code)")
    st.info("This simulates the production system: **'whenever a new closed 5m bar arrives during HK hours'**.")

    if st.button("🔄 Fetch Latest Data & Simulate Next Bar", type="primary", use_container_width=True):
        with st.spinner("Processing as if a new closed 5m bar just arrived..."):
            signals_found = []
            for ticker in selected_tickers:  # now supports all HSI constituents
                df = load_5m_data(ticker)
                if df.empty or len(df) < 35:
                    continue
                # Simulate "new bar": use the last few bars
                signaled = generate_signals(df)
                latest = signaled.iloc[-1]
                last_ts = signaled.index[-1]

                if is_hk_trading_hours(last_ts) and latest["buy_signal"] == 1:
                    signals_found.append({
                        "Ticker": ticker,
                        "Bar Time (HKT)": str(last_ts),
                        "Close": round(latest["close"], 2),
                        "Score": int(latest["signal_score"]),
                        "Crit1 (VWAP)": int(latest["crit1_vwap"]),
                        "Crit2 (EMA)": int(latest["crit2_ema"]),
                        "Crit3 (RSI)": int(latest["crit3_rsi"]),
                        "Crit4 (Vol Inflow)": int(latest["crit4_vol"]),
                        "Rel Vol": round(latest["rel_vol"], 2),
                        "Action": f"BUY {qty_per_signal} shares @ ~{round(latest['close']*1.001,2)}"
                    })
                elif is_hk_trading_hours(last_ts) and latest.get("sell_signal", 0) == 1:
                    signals_found.append({
                        "Ticker": ticker,
                        "Bar Time (HKT)": str(last_ts),
                        "Close": round(latest["close"], 2),
                        "Score": int(latest.get("sell_score", 0)),
                        "Crit1 (VWAP)": int(latest["crit1_vwap_bear"]),
                        "Crit2 (EMA)": int(latest["crit2_ema_bear"]),
                        "Crit3 (RSI)": int(latest["crit3_rsi_bear"]),
                        "Crit4 (Vol Inflow)": int(latest["crit4_vol_bear"]),
                        "Rel Vol": round(latest["rel_vol"], 2),
                        "Action": f"SELL {qty_per_signal} shares @ ~{round(latest['close']*0.999,2)}"
                    })

            if signals_found:
                st.success(f"✅ {len(signals_found)} automatic buy/sell signal(s) triggered on latest closed bar(s)!")
                st.dataframe(pd.DataFrame(signals_found), use_container_width=True)

                # Send to Telegram if configured
                for sig in signals_found:
                    msg = f"📊 <b>HSI 5m Signal</b>\n"
                    msg += f"<b>{sig['Action']}</b>\n"
                    msg += f"Ticker: {sig['Ticker']}\n"
                    msg += f"Time: {sig['Bar Time (HKT)']}\n"
                    msg += f"Close: {sig['Close']} | Score: {sig['Score']}\n"
                    msg += f"Rel Vol: {sig['Rel Vol']}"
                    send_telegram_signal(telegram_token, telegram_chat_id, msg)
            else:
                st.warning("No qualifying confluence signals on the latest closed bar(s) within trading hours.")

    st.markdown("**How the real automatic system works:**")
    st.code("""
# In production (futu_live_feed.py):
if new_closed_bar_arrived and is_hk_trading_hours(bar_time):
    df = ...append_new_bar...
    signaled = generate_signals(df)
    if signaled.iloc[-1]['buy_signal'] == 1:
        if can_trade_today() and not is_long():
            place_order(...)   # via Futu Trade API
    """, language="python")

# ====================== TAB 2: SIGNAL SCANNER ======================
with tab2:
    st.header("5-Minute Multi-Criteria Scanner")
    st.caption("Run the full 4-criteria system (VWAP Pullback/Breakout + EMA Cross + RSI Exit + Volume Inflow) on recent data.")

    if st.button("Run Full Scan on Selected Tickers", use_container_width=True):
        all_results = []
        progress = st.progress(0)
        for i, ticker in enumerate(selected_tickers):
            df = load_5m_data(ticker)
            if df.empty:
                continue
            signaled = generate_signals(df.tail(200))
            latest = signaled.iloc[-1]
            all_results.append({
                "Ticker": ticker,
                "Latest Bar": str(signaled.index[-1]),
                "Close": round(latest["close"], 2),
                "Buy Score": int(latest["signal_score"]),
                "Buy Signal": "✅ YES" if latest["buy_signal"] else "—",
                "Sell Score": int(latest.get("sell_score", 0)),
                "Sell Signal": "✅ YES" if latest.get("sell_signal", 0) else "—",
                "Crit1 VWAP": int(latest["crit1_vwap"]),
                "Crit2 EMA": int(latest["crit2_ema"]),
                "Crit3 RSI": int(latest["crit3_rsi"]),
                "Crit4 Vol": int(latest["crit4_vol"]),
            })
            progress.progress((i+1)/len(selected_tickers))

        if all_results:
            st.session_state['scan_results'] = pd.DataFrame(all_results)
            st.session_state['selected_ticker'] = None
            st.success("Scan complete. Select a row in the table below to view its chart.")

            # Send signals to Telegram if configured
            for row in all_results:
                if row["Buy Signal"] == "✅ YES" or row["Sell Signal"] == "✅ YES":
                    direction = "🟢 BUY" if row["Buy Signal"] == "✅ YES" else "🔴 SELL"
                    score = row["Buy Score"] if row["Buy Signal"] == "✅ YES" else row["Sell Score"]
                    msg = f"📊 <b>HSI 5m {direction} Signal</b>\n"
                    msg += f"Ticker: {row['Ticker']}\n"
                    msg += f"Time: {row['Latest Bar']}\n"
                    msg += f"Close: {row['Close']} | Score: {score}\n"
                    msg += f"Buy: {row['Buy Signal']} | Sell: {row['Sell Signal']}"
                    send_telegram_signal(telegram_token, telegram_chat_id, msg)
        else:
            st.warning("No data returned.")
            if 'scan_results' in st.session_state:
                del st.session_state['scan_results']

    # Display logic outside the button so selection reruns keep the results
    if 'scan_results' in st.session_state:
        df_res = st.session_state['scan_results']
        st.subheader("Scan Results — Click a row to view the signal chart for that stock")

        # Interactive table with row selection
        selection = st.dataframe(
            df_res,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row",
            hide_index=True
        )

        # Update selected ticker from the current selection
        if selection and "selection" in selection:
            rows = selection["selection"].get("rows", [])
            if rows:
                st.session_state['selected_ticker'] = df_res.iloc[rows[0]]["Ticker"]

        if st.session_state.get('selected_ticker'):
            ticker = st.session_state['selected_ticker']
            st.subheader(f"📈 Signal Chart for {ticker}")
            plot_stock_signals(ticker)
        else:
            st.info("👆 Select any row in the table above (e.g. click the stock code) to display its detailed 5-minute signal chart.")

        # Optional clear button
        if st.button("Clear Scan Results", key="clear_scan"):
            for key in ['scan_results', 'selected_ticker']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

# ====================== TAB 3: MA CROSSOVER (from first script) ======================
with tab3:
    st.header("Daily MA Crossover Backtest (Original System)")
    st.caption("50/200 MA on daily data for comparison.")

    ma_ticker = st.selectbox("Ticker for MA Backtest", HSI_TICKERS, index=0)
    if st.button("Run MA Backtest"):
        df = yf.download(ma_ticker, period="2y", auto_adjust=True, progress=False)
        if not df.empty:
            # Fix for yfinance MultiIndex columns (same issue as the 5m signals)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[["Close"]].dropna()
            df["SMA50"] = df["Close"].rolling(50).mean()
            df["SMA200"] = df["Close"].rolling(200).mean()
            df["Signal"] = np.where(df["SMA50"] > df["SMA200"], 1, 0)
            df["Position"] = df["Signal"].shift(1).fillna(0)
            df["Strategy"] = df["Position"] * df["Close"].pct_change()
            df["Cum_Strat"] = (1 + df["Strategy"]).cumprod()
            df["Cum_BH"] = (df["Close"] / df["Close"].iloc[0])

            st.line_chart(df[["Cum_Strat", "Cum_BH"]].rename(columns={"Cum_Strat": "MA Strategy", "Cum_BH": "Buy & Hold"}))
            st.write("Last signal:", "BUY/LONG" if df["Signal"].iloc[-1] == 1 else "SELL/OUT")

# ====================== FOOTER ======================
st.divider()
st.markdown("""
**Production Notes**
- Real automatic execution (Futu WebSocket + order placement) lives in `futu_live_feed.py` / `live_futu_signal_system.py`
- This website demonstrates the **exact same signal generation and automatic hours logic**.
- For live trading: run the Python script locally with FutuOpenD.

Made with the complete HSI trading logic from our session.
""")