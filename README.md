# RL Stock Advisor

A **Deep Reinforcement Learning** web application that analyses any stock ticker and provides an AI-powered **BUY / SELL / HOLD** recommendation with a confidence score, powered by a **DQN (Deep Q-Network)** agent trained with Stable-Baselines3.

---

## Features

| Feature | Detail |
|---------|--------|
| **Framework** | Streamlit (dark-mode, responsive) |
| **RL Algorithm** | DQN — Stable-Baselines3 |
| **Data Source** | Yahoo Finance via `yfinance` |
| **Indicators** | RSI (14), SMA 20, SMA 50 |
| **Recommendation** | BUY / SELL / HOLD |
| **Confidence Score** | Agreement % over last 20 agent steps |
| **Chart** | Interactive Plotly candlestick + signals + RSI |

---

## Project Structure

```
stock_advisor/
├── app.py              # Streamlit web application
├── train.py            # DQN training pipeline (CLI)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── models/             # Saved DQN models (auto-created)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Pre-train a model

By default the app auto-trains a model on first use.
To pre-train manually:

```bash
python train.py --ticker RELIANCE.NS
python train.py --ticker TCS.NS
python train.py --ticker AAPL
```

Models are saved to `models/<TICKER>_dqn.zip`.

### 3. Run the app

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## How It Works

```
Yahoo Finance (6 months)
        │
        ▼
 Compute Indicators
  ├── RSI (14)
  ├── SMA 20
  └── SMA 50
        │
        ▼
 DQN Agent (State = 6 features)
  ├── RSI normalised
  ├── Price / SMA20 ratio
  ├── Price / SMA50 ratio
  ├── 1-day return
  ├── Position held (0/1)
  └── Unrealised P&L
        │
        ▼
 Action → BUY / SELL / HOLD
        │
        ▼
 Streamlit Dashboard
  ├── Current Price + daily change
  ├── Recommendation badge
  ├── Confidence score + bar
  ├── RSI status card
  ├── Indicator chips (SMA values, above/below)
  ├── Candlestick chart with signals
  └── Action distribution breakdown
```

---

## Environment Design

| Component | Detail |
|-----------|--------|
| State dim | 6 |
| Actions | 0 = Hold, 1 = Buy, 2 = Sell |
| Reward | % change in portfolio value per step |
| Episodes | Full historical window (1 episode per training cycle) |
| Capital | ₹1,00,000 simulated |

### DQN Hyperparameters

| Parameter | Value |
|-----------|-------|
| Policy | MlpPolicy |
| Learning rate | 5e-4 |
| Buffer size | 20,000 |
| Batch size | 64 |
| Gamma | 0.99 |
| Exploration fraction | 0.4 |
| Final ε | 0.05 |
| Timesteps | 30,000 |

---

## Supported Tickers

Any ticker supported by Yahoo Finance:

| Market | Examples |
|--------|---------|
| India (NSE) | `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS` |
| India (BSE) | `RELIANCE.BO`, `TCS.BO` |
| US | `AAPL`, `MSFT`, `GOOGL`, `TSLA` |
| Crypto | `BTC-USD`, `ETH-USD` |

---

## Disclaimer

> This application is for **educational and research purposes only**. It does not constitute financial advice. Always conduct your own due diligence before making investment decisions.
