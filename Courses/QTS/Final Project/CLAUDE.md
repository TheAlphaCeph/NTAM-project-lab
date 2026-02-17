# RL Pair Trading Strategy - Project Context

## Project Overview

Reinforcement learning-based cryptocurrency pair trading strategy. Uses PPO/SAC agents trained in a custom Gymnasium environment to trade mean-reverting spread positions across crypto pairs.

**Location:** `/Users/abhay/Git/quantitative-finance-projects/Courses/QTS/Final Project`

## Current Status (Feb 2026)

### Phase 1: Anti-Overtrading Overhaul (Complete)
The original strategy had a **positive edge before costs** (Sharpe 0.7-2.8 with zero transaction costs) but was **destroyed by over-trading** (~25 trades/day consuming 308% of capital in costs over 60 days). A comprehensive anti-overtrading overhaul was implemented across 6 files.

**Single-split backtest results (50k rows, 70/30):**

| Metric | OLD (before) | NEW (after) | Change |
|--------|-------------|-------------|--------|
| Final Value | $89,526 | $106,173 | +$16,647 |
| Total Return | -10.47% | **+6.17%** | Loss → Profit |
| Sharpe Ratio | -8.45 | **+4.72** | Massive improvement |
| Max Drawdown | 11.08% | **6.10%** | Nearly halved |
| Total Trades | 190 | 60 | 68% reduction |
| Trades/Day | 18.7 | 5.9 | Much more selective |

### Phase 2: Overfitting Validation (Complete — Strategy is OVERFIT)
Walk-forward analysis, random chronological splits, and regime testing across 13 OOS runs revealed **mean Sharpe -2.36** — the strategy does not generalize. The single-split Sharpe +4.72 was misleading.

### Phase 3: Volatility Regime Gate (Complete — Marginal Improvement, Still OVERFIT)
To address overfitting, a **soft volatility regime gate** was added. The hypothesis: the strategy trades in all market conditions including low-vol periods where spreads are too narrow to pay off after costs. By gating trades to high-vol periods, we concentrate capital on periods with favorable risk/reward.

**How it works:**
- New parameter `min_vol_regime=0.3` (default)
- When `vol_regime < min_vol_regime`, position changes are scaled by `(vol_regime / min_vol_regime)^2`
- Existing positions are preserved — only the *delta* (new entries/changes) is suppressed
- `vol_regime = 0` → action = current position (no change allowed)
- `vol_regime = min_vol_regime/2` → 75% of intended position change is suppressed
- `vol_regime >= min_vol_regime` → action passes through unchanged

**Bug fix (Feb 2026):** Inverse-vol position sizing was scaling actions UP in low-vol periods (1.5x) right before the vol gate tried to suppress them, causing ~40% position leakage through the gate. Fixed by conditioning vol scaling on `vol_regime >= min_vol_regime`.

**Files modified:** `env_trading_final.py`, `sensitivity_analysis.py`, `validate_overfitting.py`, `run_backtest_real.py`, `paper_trade.py`, `test_env_trading_final.py`

**Validation results (13 OOS runs with vol gate, Feb 2026):**

| Test Type | Mean Sharpe | Positive Rate | Notes |
|-----------|-----------|---------------|-------|
| Walk-Forward (5 runs) | -1.96 | 1/5 (20%) | WF4 only positive (+1.50) |
| Random Splits (5 runs) | -2.23 | 0/5 (0%) | Worst: -4.06, losses up to -29% |
| Regime Testing (3 runs) | -0.75 | 1/3 (33%) | Bear regime positive (+1.23) |
| **OVERALL (13 runs)** | **-1.79** | **2/13 (15%)** | Improved from -2.36 but still overfit |

**Backtest comparison (single split, 200k steps, post bug fix):**

| Metric | OLD (gate=0.0) | NEW (gate=0.3) | Change |
|--------|---------------|----------------|--------|
| Total Return | -9.79% | -10.60% | Similar loss |
| Sharpe Ratio | -6.46 | -9.12 | Both negative |
| Max Drawdown | 12.12% | 11.39% | Slightly better |
| Total Trades | 182 | 52 | **-71%** |
| Trades/Day | 17.9 | 5.1 | Much lower |

**Conclusion:** Vol gate improved mean OOS Sharpe from -2.36 to -1.79 (24% improvement) and cut trades by 71%, but the strategy remains overfit. Only 2/13 OOS runs are profitable. The bear regime and late-period walk-forward are the only windows with positive performance, suggesting the spread signal only works in specific market conditions.

### Phase 4: Additional Regime Filters (Current)
Since Sharpe improved but remains negative, implementing additional regime filters per Phase 3 recommendations:

1. **Half-life adaptive gate:** Only trade when estimated half-life < threshold (fast mean reversion = higher probability of spread convergence within holding period)
2. **Correlation gate:** Suspend trading when rolling pair correlation drops below threshold (breakdown = spread is trending, not mean-reverting)
3. **Z-score magnitude gate:** Only enter when |z-score| > threshold (require stronger signal to justify cost)

### What Needs To Be Done Next
1. **Implement Phase 4 regime filters** in `env_trading_final.py`
2. **Re-run validation** — `python validate_overfitting.py` — target: mean Sharpe > 0 and >50% positive rate
3. **Run sensitivity sweep** — `python sensitivity_analysis.py` — verify new params are robust
4. **If Sharpe turns positive:** Paper trade with `python paper_trade.py`
5. **If still negative:** Consider abandoning RL approach in favor of rule-based mean-reversion with same anti-overtrading controls

---

## Architecture

### File Structure
```
Final Project/
├── cmds/                          # Core modules
│   ├── env_trading_final.py       # Trading environment (~680 lines) - THE CORE
│   ├── data_loading.py            # Data pipeline + cointegration (449 lines)
│   ├── ensemble_agent.py          # PPO+SAC ensemble (374 lines)
│   ├── agent_rl_advanced.py       # Training wrapper (70 lines)
│   ├── kalman_hedge.py            # Kalman filter hedge ratios (243 lines)
│   ├── results_analysis.py        # Metrics & plotting (214 lines)
│   └── portfolio_manager.py       # Walk-forward portfolio scenarios (254 lines)
├── tests/
│   └── test_env_trading_final.py  # 22 unit tests (~580 lines)
├── data/                          # Minute-level crypto OHLCV CSVs (~150 MB)
│   ├── btcusd_preprocessed.csv
│   ├── ethusd_preprocessed.csv
│   ├── ltcusd_preprocessed.csv
│   ├── xrpusd_preprocessed.csv
│   └── ftmusd_preprocessed.csv
├── results/                       # Backtest outputs, plots, saved models
├── Complete_Analysis_All_in_One.ipynb  # Main notebook (41 cells)
├── run_backtest.py                # Full ensemble backtest script
├── run_backtest_quick.py          # Synthetic data OLD vs NEW comparison
├── run_backtest_real.py           # Real data OLD vs NEW comparison (200k steps)
├── validate_overfitting.py        # Walk-forward, random splits, regime testing
├── sensitivity_analysis.py        # Parameter sweep across 5 key params
├── paper_trade.py                 # Live paper trading with CryptoCompare API
└── requirements.txt               # Dependencies
```

### Data
- **Assets:** BTC, ETH, XRP, LTC, FTM (preprocessed), SOL, DOGE, AVAX, MATIC (downloadable)
- **Period:** Jul 1, 2022 - Jul 1, 2023 (525,600 minute-level rows per asset)
- **Format:** time, open, high, low, close, volume
- **Source:** CryptoCompare histominute API

### How to Run Tests
```bash
cd "/Users/abhay/Git/quantitative-finance-projects/Courses/QTS/Final Project"
python -m pytest tests/ -v
# OR if pytest unavailable:
python -m unittest discover -s tests -v
```
All 22 tests should pass.

### How to Run Backtests
```bash
# Quick synthetic comparison (< 2 min)
python run_backtest_quick.py

# Real data comparison (3-5 min)
python run_backtest_real.py

# Full ensemble backtest with pair selection (5-10 min)
python run_backtest.py

# Overfitting validation: walk-forward, random splits, regime tests (~30-60 min)
python validate_overfitting.py

# Parameter sensitivity sweep across 5 params (~60-90 min)
python sensitivity_analysis.py

# Paper trading with live CryptoCompare data (runs indefinitely)
python paper_trade.py
```

---

## Core Components

### 1. Trading Environment (`cmds/env_trading_final.py`)

**Class:** `FinalPairTradingEnv(gym.Env)`

**Observation Space** (dim = num_pairs * 8 + 4):
- Per-pair (8 features): zscore, momentum, volatility, vol_regime, position, time_in_position, half_life, cooldown_remaining
- Global (4 features): pv_ratio, recent_trades_ratio, unrealized_pnl, rolling_trade_intensity

**Action Space:** Continuous [-0.5, 0.5] per pair (negative = short, positive = long, ~0 = flat)

**Key Constructor Parameters:**
```python
FinalPairTradingEnv(
    df_merged,                        # DataFrame with close_btc, close_eth, etc.
    pair_list=['btc-eth', 'btc-ltc'], # Pairs to trade
    window_size=60,                   # Rolling window for indicators
    step_size=60,                     # Minutes per env step (1 hour)
    initial_capital=100000,
    transaction_cost=0.001,           # 0.1% per trade (10 bps)
    max_episode_steps=5000,
    risk_stop=0.3,                    # Terminate at 30% loss
    # Anti-overtrading params:
    trade_penalty=5.0,                # Multiplier on transaction costs in reward
    cooldown_steps=6,                 # Min steps between trades per pair
    min_vol_regime=0.3,               # Below this vol_regime, scale new entries toward zero
    min_trade_threshold=0.15,         # Position change must exceed this
    mean_reversion_bonus=0.2,         # Reward for trading with z-score signal
    progressive_penalty_window=20,    # Window for escalating penalty
    holding_reward=0.01,              # Base reward for holding (time-scaled)
    # Hedge ratio:
    hedge_method='fixed',             # 'fixed', 'rolling_ols', or 'kalman'
    use_dynamic_hedge=False,
    half_lives=None,                  # Dict of {pair: half_life} for obs space
)
```

**Anti-Overtrading Mechanisms:**
1. **Vol Regime Gate:** When `vol_regime < min_vol_regime`, new entries are scaled by `(vol_regime / min_vol_regime)^2` — existing positions preserved
2. **Cooldown:** After trading pair i, forces action[i] = current_position for next `cooldown_steps` steps
3. **Progressive Penalty:** `penalty = trade_penalty * cost * (1 + num_recent_trades)` - escalates with frequency
4. **Trade Threshold:** Position changes < 0.15 are ignored (no micro-adjustments)
5. **Time-Scaled Holding Reward:** `reward += holding_reward * capital * min(sqrt(time/10), 2.0)` - grows with patience
6. **Realized Profit Bonus:** +50% of profit when closing a winning position

**Reward Components (in order of importance):**
1. Raw PnL from spread changes (dominant signal)
2. Progressive transaction cost penalty (prevents overtrading)
3. Smooth quadratic position-change penalty
4. Mean-reversion bonus (trades aligned with z-score get bonus)
5. Time-scaled holding reward (patience)
6. Realized profit bonus (closing winners)

### 2. Data Pipeline (`cmds/data_loading.py`)

**Key Functions:**
- `create_merged_df()` - Loads all preprocessed CSVs, merges on time column
- `select_best_pairs(merged_df, max_pairs=8, max_half_life=500, p_value_threshold=0.05)` - Cointegration-based pair selection
- `test_cointegration(series_a, series_b)` - Engle-Granger test, returns {p_value, coint_stat}
- `compute_half_life(spread)` - OU model regression, returns half-life in periods
- `download_crypto_data(symbols=['SOL','DOGE','AVAX','MATIC'])` - CryptoCompare API download

### 3. Ensemble Agent (`cmds/ensemble_agent.py`)

**Class:** `EnsembleAgent`
- Trains PPO + SAC (default) with independent hyperparameters
- Weights models by Sharpe ratio from 500-step validation runs
- `predict()` returns weighted average of all model actions

**Default Training Config:**
- PPO: lr=1e-4, n_steps=4096, gamma=0.999, ent_coef=0.005, net_arch=[256, 128]
- SAC: lr=1e-4, buffer_size=200k, gamma=0.999
- Default timesteps: 200k per algorithm

### 4. Kalman Hedge (`cmds/kalman_hedge.py`)

**Classes:** `KalmanHedgeRatio` (online), `KalmanHedgeRatioVectorized` (batch)
- State: [beta (hedge ratio), alpha (intercept)]
- Process noise delta=1e-4, observation noise vw=1e-3
- Spread = price_base - beta * price_quote

### 5. Results Analysis (`cmds/results_analysis.py`)

**Key Functions:**
- `analyze_run(label, backtest_res)` - Full analysis with plots
- `compute_metrics(df_daily)` - CAGR, Sharpe, max DD, skewness, kurtosis
- `save_trade_history(trades, label)` - CSV export

### 6. Portfolio Manager (`cmds/portfolio_manager.py`)

**Function:** `run_portfolio_scenarios(df, results_dir, timesteps, algo, weekly_retrain)`
- Runs 3 portfolio configs x 2 cost scenarios = 6 backtests
- Supports walk-forward with weekly retraining
- Portfolio configs: 5-pair, single-pair, 2-pair

---

## Parameter Reference

### OLD Parameters (Pre-Fix, Over-Trading)
```python
trade_penalty=1.0, cooldown_steps=0, min_trade_threshold=0.05, mean_reversion_bonus=0.5, min_vol_regime=0.0
```
Result: ~190 trades in 10 days, Sharpe -8.45, -10.5% return (single split)

### NEW Parameters (Anti-Overtrading + Vol Gate, Current)
```python
trade_penalty=5.0, cooldown_steps=6, min_trade_threshold=0.15, mean_reversion_bonus=0.2, min_vol_regime=0.3
```
Result (single split): ~60 trades in 10 days, Sharpe +4.72, +6.2% return
Result (13 OOS runs, pre-vol-gate): mean Sharpe -2.36
Result (13 OOS runs, with vol gate): mean Sharpe -1.79, 2/13 positive — still overfit

### Environment Creation Patterns
```python
# For training:
env = FinalPairTradingEnv(df_merged=train_df, pair_list=['btc-eth', 'btc-ltc'],
    window_size=60, step_size=60, initial_capital=100000,
    transaction_cost=0.001, max_episode_steps=500, risk_stop=0.3,
    trade_penalty=5.0, cooldown_steps=6, min_vol_regime=0.3,
    min_trade_threshold=0.15, mean_reversion_bonus=0.2,
    hedge_method='fixed', holding_reward=0.01)

# For testing (longer episodes):
test_env = FinalPairTradingEnv(df_merged=test_df, **{**env_kwargs, 'max_episode_steps': 5000})
```

### PPO Training Pattern
```python
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

vec_env = DummyVecEnv([lambda: FinalPairTradingEnv(df_merged=train_df, **env_kwargs)])
model = PPO("MlpPolicy", vec_env, learning_rate=1e-4, n_steps=2048,
            batch_size=64, gamma=0.999, ent_coef=0.005, verbose=0,
            policy_kwargs=dict(net_arch=[256, 128]))
model.learn(total_timesteps=50000)
```

---

## Dependencies

```
gymnasium>=1.0.0
stable-baselines3>=2.0.0
torch>=1.10.0
numpy>=1.21.0
pandas>=1.3.0
statsmodels>=0.13.0
scipy>=1.7.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

---

## Implementation History

### Commit 7ee25fb - Initial commit
- Basic environment, data loading, single PPO agent

### Commit 5955dca - Portfolio expansion
- Added ensemble agent, results analysis, portfolio manager

### Commit 3180409 - L3 microprice + test fixes
- Documentation and test improvements

### Uncommitted changes - Anti-overtrading overhaul
Files modified:
- `cmds/env_trading_final.py` - Cooldown, progressive penalty, time-scaled holding, expanded obs (15→20 dim)
- `cmds/data_loading.py` - Cointegration testing, half-life, pair selection, 4 new assets
- `cmds/ensemble_agent.py` - PPO+SAC default, updated hyperparams (gamma=0.999)
- `cmds/agent_rl_advanced.py` - SAC support, 200k default timesteps
- `tests/test_env_trading_final.py` - Updated dims, 5 new tests (22 total, all passing)
- `Complete_Analysis_All_in_One.ipynb` - Ensemble training, cointegration pairs

Files created:
- `run_backtest.py` - Full ensemble backtest
- `run_backtest_quick.py` - Synthetic data comparison
- `run_backtest_real.py` - Real data comparison

### Uncommitted changes (current) - Volatility regime gate + validation tooling
Overfitting validation revealed mean Sharpe -2.36 across 13 OOS runs. Added soft vol regime gate to suppress trading in low-vol periods where spread mean-reversion has insufficient room to pay costs.

Files modified:
- `cmds/env_trading_final.py` - Added `min_vol_regime` param + soft gate in `step()` (scales position delta by `(vol/threshold)^2`)
- `sensitivity_analysis.py` - Added `min_vol_regime=0.3` to base kwargs + `[0.0, 0.2, 0.4, 0.6]` sweep
- `validate_overfitting.py` - Added `min_vol_regime=0.3` to env kwargs
- `run_backtest_real.py` - NEW gets `min_vol_regime=0.3`, OLD gets `0.0` for fair comparison
- `paper_trade.py` - Added `min_vol_regime=0.3` to env kwargs
- `tests/test_env_trading_final.py` - Added `test_vol_regime_gate`, disabled gate in `test_reward_encourages_trading`

Files created (earlier):
- `validate_overfitting.py` - Walk-forward, random splits, regime testing
- `sensitivity_analysis.py` - 5-parameter sweep (trade_penalty, cooldown, threshold, mean_rev_bonus, min_vol_regime)
- `paper_trade.py` - Live paper trading with CryptoCompare API

### Uncommitted changes (current) - Vol scaling bug fix + Phase 3 validation
Fixed conflicting vol scaling / vol gate interaction. Ran validation and backtest comparison.

Files modified:
- `cmds/env_trading_final.py` - Conditioned inverse-vol position scaling on `vol_regime >= min_vol_regime` to prevent leakage through vol gate
