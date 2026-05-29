"""
train.py -- Train a DQN model on a stock ticker and save it.

Usage:
    python train.py --ticker RELIANCE.NS
    python train.py --ticker AAPL
    python train.py            # defaults to RELIANCE.NS

The trained model is saved to models/<TICKER>_dqn.zip
Technical indicators (RSI, SMA20, SMA50) are used as the state space.
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

warnings.filterwarnings("ignore")

# Reconfigure stdout for Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL_DIR = "models"
TRAIN_PERIOD = "2y"          # 2 years of data for training
TOTAL_TIMESTEPS = 30_000
WINDOW = 10                  # look-back window for state


# ===========================================================================
# Helper: Technical indicators
# ===========================================================================

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_indicators(df):
    """Add RSI, SMA20, SMA50, and normalised features to the dataframe."""
    close = df["Close"]
    df = df.copy()
    df["RSI"] = compute_rsi(close, 14)
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()
    df["SMA20_ratio"] = close / df["SMA20"] - 1   # % above/below SMA20
    df["SMA50_ratio"] = close / df["SMA50"] - 1   # % above/below SMA50
    df["RSI_norm"] = df["RSI"] / 100.0             # normalise 0-1
    df["Return_1d"] = close.pct_change()
    df.dropna(inplace=True)
    return df


# ===========================================================================
# Custom Gymnasium Environment
# ===========================================================================

class StockTradingEnv(gym.Env):
    """
    Single-stock trading environment.

    State  : [RSI_norm, SMA20_ratio, SMA50_ratio, Return_1d,
               position (0/1), unrealised_pnl_norm]
    Actions: 0=HOLD  1=BUY  2=SELL
    Reward : change in portfolio value (cash + position value)
    """

    metadata = {"render_modes": []}

    def __init__(self, df, initial_capital=100_000.0):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self.initial_capital = initial_capital

        # 6 features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)   # 0=Hold 1=Buy 2=Sell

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

    def _obs(self):
        row = self.df.iloc[self.step_idx]
        price = float(row["Close"])
        position = 1.0 if self.shares > 0 else 0.0
        unrealised = (
            (price - self.buy_price) / (self.buy_price + 1e-9)
            if self.shares > 0 else 0.0
        )
        return np.array([
            float(row["RSI_norm"]),
            float(row["SMA20_ratio"]),
            float(row["SMA50_ratio"]),
            float(row["Return_1d"]),
            position,
            unrealised,
        ], dtype=np.float32)

    def step(self, action):
        row = self.df.iloc[self.step_idx]
        price = float(row["Close"])
        prev_value = self.portfolio_value

        # Execute action
        if action == 1 and self.shares == 0 and self.cash >= price:    # BUY
            self.shares = int(self.cash // price)
            self.buy_price = price
            self.cash -= self.shares * price
        elif action == 2 and self.shares > 0:                           # SELL
            self.cash += self.shares * price
            self.shares = 0
            self.buy_price = 0.0

        self.portfolio_value = self.cash + self.shares * price
        reward = (self.portfolio_value - prev_value) / (prev_value + 1e-9)

        self.step_idx += 1
        terminated = self.step_idx >= self.n - 1
        truncated = False

        return self._obs(), reward, terminated, truncated, {}


# ===========================================================================
# Training Pipeline
# ===========================================================================

class ProgressCallback(BaseCallback):
    def __init__(self, total, interval=5000):
        super().__init__()
        self.total = total
        self.interval = interval

    def _on_step(self):
        if self.n_calls % self.interval == 0:
            pct = self.n_calls / self.total * 100
            print(f"  [TRAIN] {self.n_calls:>6,d}/{self.total:,d}  ({pct:.0f}%)")
        return True


def download_data(ticker, period):
    print(f"[DATA]  Downloading {ticker} ({period}) ...")
    raw = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[["Close"]].copy()
    raw.dropna(inplace=True)
    if len(raw) < 60:
        raise ValueError(
            f"Not enough data for {ticker} (got {len(raw)} rows, need >= 60)"
        )
    return raw


def train(ticker):
    print("=" * 55)
    print(f"  RL Stock Advisor -- Training [{ticker}]")
    print("=" * 55)

    # --- Data ---
    raw = download_data(ticker, TRAIN_PERIOD)
    df = compute_indicators(raw)
    print(f"[DATA]  {len(df)} usable rows after indicators")

    # --- Environment ---
    env = StockTradingEnv(df)
    print(
        f"[ENV]   Obs space: {env.observation_space.shape}  |  "
        f"Action space: {env.action_space.n}"
    )

    # --- Model ---
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=5e-4,
        buffer_size=20_000,
        learning_starts=500,
        batch_size=64,
        gamma=0.99,
        target_update_interval=300,
        exploration_fraction=0.4,
        exploration_final_eps=0.05,
        verbose=0,
        seed=42,
    )

    print(f"[TRAIN] Training for {TOTAL_TIMESTEPS:,d} timesteps ...")
    cb = ProgressCallback(TOTAL_TIMESTEPS, interval=5000)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=cb)

    # --- Save ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    safe_ticker = ticker.replace(".", "_").replace("^", "_")
    path = os.path.join(MODEL_DIR, f"{safe_ticker}_dqn")
    model.save(path)
    print(f"[DONE]  Model saved to {path}.zip\n")
    return path


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN stock advisor")
    parser.add_argument(
        "--ticker", default="RELIANCE.NS",
        help="Yahoo Finance ticker symbol (default: RELIANCE.NS)"
    )
    args = parser.parse_args()
    train(args.ticker.upper())
