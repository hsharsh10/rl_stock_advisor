"""
app.py — Streamlit RL Stock Advisor

Run with:
    streamlit run app.py

Workflow:
  1. User enters a stock ticker.
  2. App fetches the last 6 months of data from Yahoo Finance.
  3. Computes RSI, SMA 20, SMA 50.
  4. If a trained DQN model exists for the ticker it loads it; otherwise
     it auto-trains one on the spot (shows a progress spinner).
  5. Runs the model deterministically on the latest data window.
  6. Shows: current price, BUY/SELL/HOLD recommendation, confidence score,
     interactive price chart with SMA overlays and RSI.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import DQN
import gymnasium as gym
from gymnasium import spaces

# Silence noisy library output
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── Windows stdout fix (safe for Streamlit) ──────────────────────────────
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

MODEL_DIR = "models"
ACTION_LABELS = {0: "HOLD", 1: "BUY", 2: "SELL"}
ACTION_COLORS = {"BUY": "#00C853", "SELL": "#D50000", "HOLD": "#FFD600"}
ACTION_ICONS  = {"BUY": "📈", "SELL": "📉", "HOLD": "⏸️"}


# ════════════════════════════════════════════════════════════════════════
# Technical Indicators (self-contained, no ta dependency at runtime)
# ════════════════════════════════════════════════════════════════════════

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    df = df.copy()
    df["RSI"] = compute_rsi(close, 14)
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()
    df["SMA20_ratio"] = close / df["SMA20"] - 1
    df["SMA50_ratio"] = close / df["SMA50"] - 1
    df["RSI_norm"] = df["RSI"] / 100.0
    df["Return_1d"] = close.pct_change()
    df.dropna(inplace=True)
    return df


# ════════════════════════════════════════════════════════════════════════
# Gymnasium Environment (must match train.py exactly)
# ════════════════════════════════════════════════════════════════════════

class StockTradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, initial_capital: float = 100_000.0):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self.initial_capital = initial_capital
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self._reset_state()

    def _reset_state(self):
        self.step_idx = 0
        self.cash = self.initial_capital
        self.shares = 0
        self.buy_price = 0.0
        self.portfolio_value = self.initial_capital

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        row = self.df.iloc[self.step_idx]
        price = float(row["Close"])
        position = 1.0 if self.shares > 0 else 0.0
        unrealised = (price - self.buy_price) / (self.buy_price + 1e-9) if self.shares > 0 else 0.0
        return np.array([
            float(row["RSI_norm"]),
            float(row["SMA20_ratio"]),
            float(row["SMA50_ratio"]),
            float(row["Return_1d"]),
            position,
            unrealised,
        ], dtype=np.float32)

    def step(self, action: int):
        row = self.df.iloc[self.step_idx]
        price = float(row["Close"])
        prev_value = self.portfolio_value
        if action == 1 and self.shares == 0 and self.cash >= price:
            self.shares = int(self.cash // price)
            self.buy_price = price
            self.cash -= self.shares * price
        elif action == 2 and self.shares > 0:
            self.cash += self.shares * price
            self.shares = 0
            self.buy_price = 0.0
        self.portfolio_value = self.cash + self.shares * price
        reward = (self.portfolio_value - prev_value) / (prev_value + 1e-9)
        self.step_idx += 1
        terminated = self.step_idx >= self.n - 1
        return self._obs(), reward, terminated, False, {}


# ════════════════════════════════════════════════════════════════════════
# Data & Model helpers
# ════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker: str) -> pd.DataFrame:
    """Fetch 6 months of daily OHLCV data from Yahoo Finance."""
    raw = yf.download(ticker, period="6mo", progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    raw.dropna(inplace=True)
    return raw


def model_path(ticker: str) -> str:
    safe = ticker.replace(".", "_").replace("^", "_")
    return os.path.join(MODEL_DIR, f"{safe}_dqn")


def train_model(ticker: str):
    """Import and run the training pipeline (used by Streamlit spinner)."""
    from train import train
    train(ticker)


def load_model(ticker: str, env: StockTradingEnv) -> DQN:
    path = model_path(ticker)
    return DQN.load(path, env=env)


def get_recommendation(model: DQN, df_ind: pd.DataFrame):
    """
    Run model on the full 6-month window and return the final-step action,
    a confidence score, and per-step action history.
    """
    env = StockTradingEnv(df_ind)
    obs, _ = env.reset()
    actions = []
    done = False

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, _info = env.step(int(action))
        actions.append(int(action))
        done = terminated or truncated

    # Final recommendation = last action
    final_action = actions[-1] if actions else 0

    # Confidence: fraction of last-20-step actions agreeing with recommendation
    window = actions[-20:]
    confidence = window.count(final_action) / len(window) if window else 1.0

    return final_action, confidence, actions


# ════════════════════════════════════════════════════════════════════════
# Plotly Charts
# ════════════════════════════════════════════════════════════════════════

def make_price_chart(df: pd.DataFrame, df_ind: pd.DataFrame,
                     actions: list, ticker: str) -> go.Figure:
    """Candlestick + SMA overlays + Buy/Sell markers + RSI subplot."""

    dates = df_ind.index
    action_arr = np.array(actions)

    # Align indices
    n = min(len(df_ind), len(actions))
    dates = df_ind.index[:n]
    close = df_ind["Close"].values[:n]
    sma20 = df_ind["SMA20"].values[:n]
    sma50 = df_ind["SMA50"].values[:n]
    rsi   = df_ind["RSI"].values[:n]

    buy_mask  = action_arr[:n] == 1
    sell_mask = action_arr[:n] == 2

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.05,
        subplot_titles=(f"{ticker} Price & Indicators", "RSI (14)"),
    )

    # Candlestick (only if OHLC available in df)
    df_aligned = df.loc[dates] if all(d in df.index for d in dates) else None
    if df_aligned is not None and {"Open", "High", "Low"}.issubset(df.columns):
        fig.add_trace(go.Candlestick(
            x=dates,
            open=df_aligned["Open"],
            high=df_aligned["High"],
            low=df_aligned["Low"],
            close=df_aligned["Close"],
            name="OHLC",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=dates, y=close, mode="lines",
            name="Close", line=dict(color="#90caf9", width=1.5),
        ), row=1, col=1)

    # SMA lines
    fig.add_trace(go.Scatter(
        x=dates, y=sma20, mode="lines",
        name="SMA 20", line=dict(color="#FFA726", width=1.5, dash="dot"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=dates, y=sma50, mode="lines",
        name="SMA 50", line=dict(color="#AB47BC", width=1.5, dash="dash"),
    ), row=1, col=1)

    # Buy markers
    if buy_mask.any():
        fig.add_trace(go.Scatter(
            x=dates[buy_mask], y=close[buy_mask],
            mode="markers", name="BUY Signal",
            marker=dict(symbol="triangle-up", color="#00C853", size=12,
                        line=dict(color="white", width=1)),
        ), row=1, col=1)

    # Sell markers
    if sell_mask.any():
        fig.add_trace(go.Scatter(
            x=dates[sell_mask], y=close[sell_mask],
            mode="markers", name="SELL Signal",
            marker=dict(symbol="triangle-down", color="#D50000", size=12,
                        line=dict(color="white", width=1)),
        ), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(
        x=dates, y=rsi, mode="lines",
        name="RSI", line=dict(color="#64B5F6", width=1.5),
    ), row=2, col=1)
    # Overbought / oversold bands
    fig.add_hline(y=70, line_dash="dash", line_color="#ef5350", opacity=0.6, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#26a69a", opacity=0.6, row=2, col=1)
    fig.add_hrect(y0=70, y1=100, fillcolor="#ef5350", opacity=0.05, row=2, col=1)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="#26a69a", opacity=0.05, row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#e0e0e0", family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=60, b=10),
        xaxis_rangeslider_visible=False,
        height=600,
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#1e2330", zeroline=False)

    return fig


# ════════════════════════════════════════════════════════════════════════
# Streamlit Page Layout
# ════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="RL Stock Advisor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0e1117;
    color: #e0e0e0;
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #42a5f5, #ab47bc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
}
.hero-sub {
    text-align: center;
    color: #90a4ae;
    font-size: 1.0rem;
    margin-bottom: 2rem;
}
.metric-card {
    background: linear-gradient(135deg, #1a1f2e, #0d1117);
    border: 1px solid #2a3050;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #78909c;
    margin-bottom: 0.5rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #e0e0e0;
}
.reco-badge {
    display: inline-block;
    padding: 0.55rem 2.2rem;
    border-radius: 50px;
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: 3px;
    box-shadow: 0 0 24px rgba(0,0,0,0.5);
}
.conf-bar-bg {
    background: #1e2330;
    border-radius: 100px;
    height: 10px;
    margin-top: 0.4rem;
    overflow: hidden;
}
.conf-bar-fill {
    height: 10px;
    border-radius: 100px;
    background: linear-gradient(90deg, #42a5f5, #ab47bc);
    transition: width 0.6s ease;
}
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #90caf9;
    margin: 1.5rem 0 0.8rem;
    letter-spacing: 0.5px;
}
.stTextInput > div > div > input {
    background-color: #1a1f2e !important;
    border: 1px solid #2a3050 !important;
    color: #e0e0e0 !important;
    border-radius: 10px !important;
    font-size: 1.1rem !important;
    padding: 0.7rem 1rem !important;
}
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #1565C0, #6A1B9A) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.6rem 2rem !important;
    transition: opacity 0.2s !important;
    width: 100% !important;
}
div[data-testid="stButton"] > button:hover { opacity: 0.85 !important; }
.indicator-row {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    margin-bottom: 1rem;
}
.ind-chip {
    background: #1a1f2e;
    border: 1px solid #2a3050;
    border-radius: 8px;
    padding: 0.5rem 1rem;
    font-size: 0.88rem;
}
.ind-chip span { color: #78909c; }
.ind-chip b { color: #e0e0e0; }
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">RL Stock Advisor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Deep Reinforcement Learning · DQN · BUY / SELL / HOLD</div>',
    unsafe_allow_html=True,
)

# ── Input row ────────────────────────────────────────────────────────────
col_inp, col_btn = st.columns([4, 1])
with col_inp:
    ticker_input = st.text_input(
        label="Stock Ticker",
        value="RELIANCE.NS",
        placeholder="e.g. AAPL, TCS.NS, RELIANCE.NS",
        label_visibility="collapsed",
    )
with col_btn:
    analyze_clicked = st.button("Analyze")

st.markdown("---")

# ════════════════════════════════════════════════════════════════════════
# Main Analysis Flow
# ════════════════════════════════════════════════════════════════════════

if analyze_clicked and ticker_input.strip():
    ticker = ticker_input.strip().upper()

    # ── 1. Fetch Data ────────────────────────────────────────────────────
    with st.spinner(f"Fetching 6 months of data for **{ticker}** ..."):
        try:
            df_raw = fetch_data(ticker)
        except Exception as e:
            st.error(f"Could not download data for **{ticker}**: {e}")
            st.stop()

    if len(df_raw) < 60:
        st.error(
            f"Not enough historical data for **{ticker}** "
            f"(got {len(df_raw)} rows, need at least 60). "
            "Please try a different ticker."
        )
        st.stop()

    # ── 2. Compute Indicators ────────────────────────────────────────────
    df_ind = compute_indicators(df_raw)

    # ── 3. Model: load or train ──────────────────────────────────────────
    mp = model_path(ticker)
    if not os.path.exists(mp + ".zip"):
        st.info(
            f"No pre-trained model found for **{ticker}**. "
            "Training now (this takes ~1-2 minutes)..."
        )
        with st.spinner("Training DQN model on 2 years of historical data ..."):
            try:
                train_model(ticker)
            except Exception as e:
                st.error(f"Training failed: {e}")
                st.stop()
        st.success("Model trained successfully!")

    # ── 4. Load & Run ────────────────────────────────────────────────────
    with st.spinner("Running DQN inference ..."):
        try:
            env_dummy = StockTradingEnv(df_ind)
            model = load_model(ticker, env_dummy)
            action_id, confidence, action_history = get_recommendation(model, df_ind)
        except Exception as e:
            st.error(f"Inference error: {e}")
            st.stop()

    recommendation = ACTION_LABELS[action_id]
    reco_color     = ACTION_COLORS[recommendation]
    reco_icon      = ACTION_ICONS[recommendation]

    # ── 5. Key metrics ───────────────────────────────────────────────────
    current_price = float(df_raw["Close"].iloc[-1])
    prev_price    = float(df_raw["Close"].iloc[-2])
    change_pct    = (current_price - prev_price) / prev_price * 100
    rsi_val       = float(df_ind["RSI"].iloc[-1])
    sma20_val     = float(df_ind["SMA20"].iloc[-1])
    sma50_val     = float(df_ind["SMA50"].iloc[-1])

    change_arrow = "▲" if change_pct >= 0 else "▼"
    change_color = "#00C853" if change_pct >= 0 else "#D50000"

    # ── 6. Metric Cards ──────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Current Price</div>
          <div class="metric-value">₹{current_price:,.2f}</div>
          <div style="color:{change_color};font-size:0.9rem;margin-top:0.3rem;">
            {change_arrow} {abs(change_pct):.2f}% today
          </div>
        </div>""", unsafe_allow_html=True)

    with m2:
        badge_style = (
            f"background:{'rgba(0,200,83,0.15)' if recommendation=='BUY' else 'rgba(213,0,0,0.15)' if recommendation=='SELL' else 'rgba(255,214,0,0.15)'};"
            f"color:{reco_color};border:2px solid {reco_color};"
        )
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Recommendation</div>
          <div style="margin-top:0.4rem;">
            <span class="reco-badge" style="{badge_style}">{reco_icon} {recommendation}</span>
          </div>
        </div>""", unsafe_allow_html=True)

    with m3:
        conf_pct = int(confidence * 100)
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Confidence Score</div>
          <div class="metric-value">{conf_pct}%</div>
          <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{conf_pct}%;"></div>
          </div>
        </div>""", unsafe_allow_html=True)

    with m4:
        rsi_status = "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral"
        rsi_color  = "#ef5350" if rsi_val > 70 else "#26a69a" if rsi_val < 30 else "#90a4ae"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">RSI (14)</div>
          <div class="metric-value" style="color:{rsi_color};">{rsi_val:.1f}</div>
          <div style="color:{rsi_color};font-size:0.85rem;margin-top:0.3rem;">{rsi_status}</div>
        </div>""", unsafe_allow_html=True)

    # ── 7. Indicator summary row ─────────────────────────────────────────
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="indicator-row">
      <div class="ind-chip"><span>SMA 20 </span> <b>₹{sma20_val:,.2f}</b></div>
      <div class="ind-chip"><span>SMA 50 </span> <b>₹{sma50_val:,.2f}</b></div>
      <div class="ind-chip"><span>Price vs SMA20 </span>
        <b style="color:{'#26a69a' if current_price>sma20_val else '#ef5350'};">
          {'Above' if current_price>sma20_val else 'Below'}</b></div>
      <div class="ind-chip"><span>Price vs SMA50 </span>
        <b style="color:{'#26a69a' if current_price>sma50_val else '#ef5350'};">
          {'Above' if current_price>sma50_val else 'Below'}</b></div>
      <div class="ind-chip"><span>Data points </span> <b>{len(df_ind)}</b></div>
      <div class="ind-chip"><span>Period </span> <b>6 Months</b></div>
    </div>
    """, unsafe_allow_html=True)

    # ── 8. Chart ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Price Chart with RL Signals</div>',
                unsafe_allow_html=True)
    fig = make_price_chart(df_raw, df_ind, action_history, ticker)
    st.plotly_chart(fig, use_container_width=True)

    # ── 9. Action distribution ───────────────────────────────────────────
    st.markdown('<div class="section-title">Action Distribution (full episode)</div>',
                unsafe_allow_html=True)
    arr = np.array(action_history)
    total = max(len(arr), 1)
    buys  = int((arr == 1).sum())
    sells = int((arr == 2).sum())
    holds = int((arr == 0).sum())

    dist_cols = st.columns(3)
    for col, label, count, color in zip(
        dist_cols,
        ["HOLD", "BUY", "SELL"],
        [holds, buys, sells],
        ["#FFD600", "#00C853", "#D50000"],
    ):
        pct = count / total * 100
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">{label}</div>
              <div class="metric-value" style="color:{color};">{count}</div>
              <div style="color:#90a4ae;font-size:0.85rem;">{pct:.1f}% of steps</div>
            </div>""", unsafe_allow_html=True)

    # ── 10. Disclaimer ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        """<div style="text-align:center;color:#546e7a;font-size:0.78rem;padding:0.5rem;">
        ⚠️ <b>Disclaimer:</b> This tool is for educational and research purposes only.
        It does not constitute financial advice. Always conduct your own due diligence
        before making investment decisions.
        </div>""",
        unsafe_allow_html=True,
    )

elif not ticker_input.strip():
    st.markdown("""
    <div style="text-align:center;color:#546e7a;padding:4rem 0;">
        Enter a stock ticker above and click <b>Analyze</b> to get started.<br><br>
        <span style="font-size:0.9rem;">
        Examples: <code>RELIANCE.NS</code> &nbsp;·&nbsp; <code>TCS.NS</code> &nbsp;·&nbsp;
        <code>AAPL</code> &nbsp;·&nbsp; <code>MSFT</code> &nbsp;·&nbsp; <code>INFY.NS</code>
        </span>
    </div>
    """, unsafe_allow_html=True)
