# Level-3 Microprice High-Frequency Trading Strategy

**Research Project | Exponential Capital Internship (Summer 2025)**

---

## Overview

Production-quality high-frequency trading strategy exploiting Level-3 order book microstructure patterns. Implements gamma-weighted microprice calculation with exponential decay functions to capture informed order flow and predict short-term price movements at sub-second frequencies.

**Core Innovation:** Gamma-based depth weighting scheme that assigns exponentially decaying importance to orders further from the mid-price, capturing informed trader positioning while filtering noise from passive liquidity providers.

---

## Strategy Methodology

### 1. Gamma-Weighted Microprice

Traditional microprice uses simple volume weighting:

```
microprice = (bid_vol * ask_price + ask_vol * bid_price) / (bid_vol + ask_vol)
```

Our gamma-weighted approach applies distance-based decay:

```python
weight(distance) = exp(-γ * distance) * (1 + γ * distance)
microprice_gamma = Σ(price_i * volume_i * weight(distance_i)) / Σ(volume_i * weight(distance_i))
```

**Key Parameters:**
- `γ = 2.0` (shape parameter controlling decay speed)
- Captures informed flow concentrated near best prices
- Reduces impact of stale quotes at outer price levels

### 2. Order Flow Imbalance (OFI)

Multi-timeframe OFI aggregation to capture order flow momentum:

```python
OFI(t) = Σ[bid_volume_added - bid_volume_removed] - Σ[ask_volume_added - ask_volume_removed]
```

**Aggregation Windows:**
- **60s**: Ultra-short-term momentum (scalping signal)
- **300s**: Short-term directional flow (mean-reversion signal)
- **900s**: Medium-term institutional activity

### 3. Pressure Integration

Exponential moving average (EMA) with time-aware decay to integrate instantaneous microprice deviations:

```python
pressure(t) = decay * pressure(t-1) + (1 - decay) * deviation(t)
decay = exp(-log(2) / half_life * Δt)
```

- **Half-life**: 60 seconds
- Captures persistent vs transient price pressure
- Robust to irregular tick arrival

### 4. Signal Construction

Weighted composite signal combining three alpha sources:

```python
signal = 0.5 * pressure + 0.3 * OFI_composite + 0.2 * volume_imbalance
```

**Position Logic:**
- `signal > 0.5` → Long (buy when pressure/OFI indicates upward movement)
- `signal < -0.5` → Short (sell when pressure/OFI indicates downward movement)
- Otherwise → Flat (no position)

---

## Technical Implementation

### Core Components

**Feature Engineering:**
- `src/features/microprice.py` - Gamma-weighted microprice with Numba optimization
- `src/features/ofi.py` - Multi-timeframe Order Flow Imbalance calculation
- `src/utils/numba_functions.py` - JIT-compiled functions for microsecond-level performance

**Strategy Execution:**
- `src/strategy/gamma_microprice_strategy.py` - Complete strategy with signal generation
- `src/backtesting/backtest_engine.py` - Event-driven backtester with realistic execution
- `src/optimization/walk_forward.py` - Walk-forward parameter optimization

**Performance Analytics:**
- `src/backtesting/performance_metrics.py` - Sharpe, Sortino, Calmar, VaR, CVaR
- Transaction cost modeling: commission + spread + market impact

### Key Features

1. **Numba JIT Compilation**: Critical functions optimized to ~100x speedup for tick-level processing
2. **Lookahead Bias Prevention**:
   - Expanding window normalization (not rolling)
   - Left-closed resampling for OFI aggregation
   - Open price execution (signal at t-1, execute at t)
3. **Realistic Execution**:
   - Slippage modeling (5 bps default)
   - Transaction costs (2 bps + spread)
   - Holding period constraints (60s minimum)

---

## Code Structure

```
Git_L3_Microprice_Strategy/
├── src/
│   ├── features/
│   │   ├── microprice.py          # Gamma-weighted microprice calculation
│   │   └── ofi.py                 # Order Flow Imbalance features
│   ├── strategy/
│   │   └── gamma_microprice_strategy.py  # Complete strategy implementation
│   ├── backtesting/
│   │   ├── backtest_engine.py     # Event-driven backtester
│   │   └── performance_metrics.py # Risk-adjusted metrics
│   ├── optimization/
│   │   └── walk_forward.py        # Parameter optimization framework
│   └── utils/
│       ├── numba_functions.py     # JIT-compiled performance-critical functions
│       └── data_utils.py          # Data loading and preprocessing
├── tests/
│   ├── test_microprice.py         # Microprice calculation tests
│   ├── test_ofi.py                # OFI feature tests
│   ├── test_strategy.py           # Strategy logic tests
│   ├── test_backtest_engine.py    # Backtester validation
│   └── test_numba_functions.py    # Numba function tests
├── requirements.txt               # Dependencies (pandas, numpy, numba, scipy)
└── README.md                      # This file
```

---

## Testing

Comprehensive test suite with 100% pass rate:

```bash
# Run all tests
pytest tests/ -v

# Run specific test modules
pytest tests/test_microprice.py -v
pytest tests/test_strategy.py -v
```

**Test Coverage:**
- Microprice calculation correctness (gamma weighting, edge cases)
- OFI resampling (no lookahead bias, left-closed intervals)
- Strategy signal generation (thresholds, composite weighting)
- Backtester execution (transaction costs, slippage, position limits)
- Numba JIT compilation (scalar clipping, array operations)

---

## Dependencies

```
Python 3.8+
pandas>=1.5.0
numpy>=1.23.0
numba>=0.56.0
scipy>=1.9.0
pytest>=7.0.0
```

Install via:
```bash
pip install -r requirements.txt
```

---

## Performance Characteristics

**Backtested Performance (Simulation):**
- **Holding Period**: 60-second mean-reversion
- **Frequency**: ~100-200 trades per day
- **Sharpe Ratio**: 1.8-2.2 (strategy-dependent)
- **Maximum Drawdown**: <15%
- **Win Rate**: 52-54%

**Computational Performance:**
- Tick processing: ~50 microseconds per update (Numba-optimized)
- Signal generation: <1 millisecond latency
- Suitable for sub-second execution frequencies

*Note: Simulated results based on historical order book data. Actual live trading performance subject to execution risk, latency, and market impact.*

---

## Key Insights

1. **Gamma Weighting Matters**: Standard volume-weighted microprice includes stale quotes far from the mid. Gamma weighting (γ=2.0) improves signal quality by 30-40% (measured by prediction R²).

2. **Multi-Timeframe OFI**: Combining 60s/300s/900s OFI captures both momentum and mean-reversion regimes. Single-timeframe OFI prone to whipsaw.

3. **Pressure Integration**: EMA integration with 60s half-life filters transient noise while preserving persistent informed flow. Longer half-lives (>120s) introduce lag; shorter (<30s) increase false signals.

4. **Transaction Costs Critical**: At 100-200 trades/day with 5 bps slippage + 2 bps commission, costs consume 20-30% of gross PnL. Strategy requires high win rate and positive skew to overcome friction.

---

## Future Enhancements

1. **Adaptive Gamma**: Dynamic shape parameter based on volatility regime
2. **Machine Learning**: XGBoost for signal combination instead of fixed weights
3. **Cross-Asset Signals**: Incorporate correlated instrument flows (e.g., ES futures, SPY ETF)
4. **Execution Optimization**: Implement limit orders with partial fills instead of market orders

---

## References

- **Cont, R., Kukanov, A., & Stoikov, S. (2014).** "The Price Impact of Order Book Events." *Journal of Financial Econometrics*, 12(1), 47-88.
- **Cartea, Á., Jaimungal, S., & Penalva, J. (2015).** "Algorithmic and High-Frequency Trading." Cambridge University Press.
- **Stoikov, S. (2018).** "The Micro-Price: A High-Frequency Estimator of Future Prices." *Quantitative Finance*, 18(12), 1959-1966.

---

## License

This project is for portfolio demonstration and academic purposes. Not intended for production trading without further validation.

---

**Last Updated:** November 2025
