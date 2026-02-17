"""
Production-Ready Pair Trading Environment for Reinforcement Learning
====================================================================

Complete implementation with advanced features:
1. Dynamic hedge ratios (rolling regression or Kalman filter)
2. Volatility regime detection
3. Adaptive position sizing
4. Transaction cost awareness
5. Balanced reward function with mean-reversion signal
6. Cooldown mechanism to prevent over-trading
7. Progressive trade penalty to discourage rapid-fire trades
8. Time-scaled holding reward to encourage patience
9. Observation clipping for stable training

Author: Abhay Kanwar
Date: 2025-11-03
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from sklearn.linear_model import LinearRegression


class FinalPairTradingEnv(gym.Env):
    """
    Production-ready pair trading environment with all optimizations.
    """

    def __init__(
        self,
        df_merged: pd.DataFrame,
        pair_list: list,
        window_size: int = 60,
        step_size: int = 60,
        initial_capital: float = 1e5,
        max_leverage: float = 1.0,
        transaction_cost: float = 0.001,
        funding_spread: float = 0.0,
        reward_scaling: float = 1.0,
        max_episode_steps: int = 5000,
        risk_stop: float = 0.3,
        # Trading controls
        holding_reward: float = 0.01,
        trade_penalty: float = 5.0,
        min_trade_threshold: float = 0.15,
        mean_reversion_bonus: float = 0.2,
        # Cooldown mechanism
        cooldown_steps: int = 6,
        # Volatility regime gate
        min_vol_regime: float = 0.3,
        # Z-score entry threshold gate
        min_zscore_entry: float = 1.0,
        # Rolling correlation gate
        min_correlation: float = 0.5,
        # Progressive penalty window
        progressive_penalty_window: int = 20,
        # Dynamic hedge ratio parameters
        hedge_ratio_window: int = 200,
        use_dynamic_hedge: bool = False,
        hedge_method: str = 'fixed',  # 'fixed', 'rolling_ols', 'kalman'
        # Volatility scaling
        volatility_lookback: int = 50,
        vol_target: float = 0.15,
        # Half-life per pair (optional, provided by data pipeline)
        half_lives: dict = None,
    ):
        super().__init__()
        self.df = df_merged.copy()
        self.pair_list = pair_list
        self.window_size = window_size
        self.step_size = step_size
        self.initial_capital = initial_capital
        self.max_leverage = max_leverage
        self.transaction_cost = transaction_cost
        self.funding_spread = funding_spread
        self.reward_scaling = reward_scaling
        self.max_episode_steps = max_episode_steps
        self.risk_stop = risk_stop

        # Trading controls
        self.holding_reward = holding_reward
        self.trade_penalty = trade_penalty
        self.min_trade_threshold = min_trade_threshold
        self.mean_reversion_bonus = mean_reversion_bonus

        # Cooldown mechanism
        self.cooldown_steps = cooldown_steps

        # Volatility regime gate
        self.min_vol_regime = min_vol_regime

        # Z-score entry threshold gate
        self.min_zscore_entry = min_zscore_entry

        # Rolling correlation gate
        self.min_correlation = min_correlation

        # Progressive penalty
        self.progressive_penalty_window = progressive_penalty_window

        # Hedge ratio parameters
        self.hedge_ratio_window = hedge_ratio_window
        self.use_dynamic_hedge = use_dynamic_hedge
        self.hedge_method = hedge_method

        # Volatility parameters
        self.volatility_lookback = volatility_lookback
        self.vol_target = vol_target

        # Half-lives (from cointegration analysis)
        self.half_lives = half_lives or {}

        # Build spread columns and calculate hedge ratios
        self.spread_cols = []
        self.hedge_ratios = {}

        for pair in self.pair_list:
            base, quote = pair.split('-')
            col_base = f"close_{base}"
            col_quote = f"close_{quote}"

            if self.hedge_method == 'kalman':
                self._calculate_kalman_hedge_ratio(pair, col_base, col_quote)
            elif self.hedge_method == 'rolling_ols' or use_dynamic_hedge:
                self._calculate_dynamic_hedge_ratio(pair, col_base, col_quote)
            else:
                # Fixed 1:1 hedge ratio
                spread_col = f"spread_{base}_{quote}"
                self.df[spread_col] = np.log(self.df[col_base]) - np.log(self.df[col_quote])
                self.spread_cols.append(spread_col)
                self.hedge_ratios[pair] = 1.0

        # Calculate technical indicators
        self.zscore_cols = []
        self.momentum_cols = []
        self.volatility_cols = []
        self.vol_regime_cols = []

        for spread_col in self.spread_cols:
            # Z-score
            roll_mean = self.df[spread_col].rolling(self.window_size).mean()
            roll_std = self.df[spread_col].rolling(self.window_size).std()
            z_col = spread_col.replace('spread', 'zscore')
            self.df[z_col] = (self.df[spread_col] - roll_mean) / (roll_std + 1e-8)
            self.zscore_cols.append(z_col)

            # Momentum
            momentum_col = spread_col.replace('spread', 'momentum')
            self.df[momentum_col] = self.df[spread_col].diff(5)
            self.momentum_cols.append(momentum_col)

            # Spread volatility
            volatility_col = spread_col.replace('spread', 'volatility')
            self.df[volatility_col] = self.df[spread_col].rolling(20).std()
            self.volatility_cols.append(volatility_col)

            # Volatility regime (high/low vol indicator)
            vol_regime_col = spread_col.replace('spread', 'vol_regime')
            rolling_vol = self.df[spread_col].rolling(self.volatility_lookback).std()
            vol_percentile = rolling_vol.rolling(200).apply(
                lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-8) if len(x) > 0 else 0.5
            )
            self.df[vol_regime_col] = vol_percentile
            self.vol_regime_cols.append(vol_regime_col)

        # Rolling correlation between pair prices (for correlation gate)
        self.correlation_cols = []
        for pair in self.pair_list:
            base, quote = pair.split('-')
            col_base = f"close_{base}"
            col_quote = f"close_{quote}"
            corr_col = f"corr_{base}_{quote}"
            log_base = np.log(self.df[col_base])
            log_quote = np.log(self.df[col_quote])
            self.df[corr_col] = log_base.rolling(self.window_size).corr(log_quote)
            self.correlation_cols.append(corr_col)

        # Drop NaN only in created columns
        cols_to_check = (self.spread_cols + self.zscore_cols +
                        self.momentum_cols + self.volatility_cols + self.vol_regime_cols +
                        self.correlation_cols)
        self.df.dropna(subset=cols_to_check, inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        if len(self.df) < self.window_size + 1:
            raise ValueError(
                f"Not enough data after rolling. Need > {self.window_size}, got {len(self.df)}."
            )

        # Adjust max_episode_steps
        max_possible = (len(self.df) - self.window_size - 1) // self.step_size
        if self.max_episode_steps is not None:
            self.max_episode_steps = min(self.max_episode_steps, max_possible)

        # Observation space: per pair (8 features) + global (4 features)
        self.num_pairs = len(self.pair_list)
        features_per_pair = 8  # zscore, momentum, volatility, vol_regime, position, time_in_position, half_life, cooldown_remaining
        global_features = 4    # pv_ratio, recent_trades, unrealized_pnl, rolling_trade_intensity
        obs_dim = self.num_pairs * features_per_pair + global_features

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Action space: continuous [-0.5, 0.5] per pair
        self.action_space = spaces.Box(
            low=-0.5, high=0.5, shape=(self.num_pairs,), dtype=np.float32
        )

        # Initialize state
        self.current_idx = 0
        self.step_counter = 0
        self.done_flag = False

        self.positions = np.zeros(self.num_pairs, dtype=np.float32)
        self.last_positions = np.zeros_like(self.positions)
        self.time_in_position = np.zeros(self.num_pairs, dtype=np.int32)
        self.portfolio_value = self.initial_capital
        self.trades_count = 0
        self.recent_trade_count = 0

        # Cooldown state: steps since last trade per pair
        self.steps_since_trade = np.full(self.num_pairs, self.cooldown_steps + 1, dtype=np.int32)

        # Progressive penalty: track recent trade steps
        self.recent_trade_steps = []

        # Logs
        self.equity_curve = []
        self.dates = []
        self.trade_history = []
        self.entry_spreads = np.zeros(self.num_pairs, dtype=np.float32)
        self.unrealized_pnl = 0.0

        # Per-pair tracking (needed by agent_rl_advanced.py and results_analysis.py)
        self.equity_curve_per_pair = {pair: [] for pair in self.pair_list}
        self.dates_per_pair = {pair: [] for pair in self.pair_list}
        self.pair_values = {pair: self.initial_capital / len(self.pair_list)
                           for pair in self.pair_list}
        self.time_in_market_steps = 0

    def _calculate_dynamic_hedge_ratio(self, pair, col_base, col_quote):
        """Calculate dynamic hedge ratio using rolling regression."""
        spread_col = f"spread_{pair.split('-')[0]}_{pair.split('-')[1]}"
        hedge_col = f"hedge_{pair.split('-')[0]}_{pair.split('-')[1]}"

        hedge_ratios_series = []
        spreads = []

        for i in range(len(self.df)):
            if i < self.hedge_ratio_window:
                hedge_ratios_series.append(1.0)
                spread_val = np.log(self.df[col_base].iloc[i]) - np.log(self.df[col_quote].iloc[i])
            else:
                window_base = self.df[col_base].iloc[i-self.hedge_ratio_window:i].values
                window_quote = self.df[col_quote].iloc[i-self.hedge_ratio_window:i].values

                valid_mask = np.isfinite(window_base) & np.isfinite(window_quote)
                if valid_mask.sum() > 10:
                    try:
                        model = LinearRegression()
                        model.fit(window_quote[valid_mask].reshape(-1, 1),
                                window_base[valid_mask])
                        hedge_ratio = model.coef_[0]
                        hedge_ratio = np.clip(hedge_ratio, 0.1, 10.0)
                    except Exception:
                        hedge_ratio = 1.0
                else:
                    hedge_ratio = 1.0

                hedge_ratios_series.append(hedge_ratio)
                spread_val = np.log(self.df[col_base].iloc[i]) - hedge_ratio * np.log(self.df[col_quote].iloc[i])

            spreads.append(spread_val)

        self.df[hedge_col] = hedge_ratios_series
        self.df[spread_col] = spreads
        self.spread_cols.append(spread_col)
        self.hedge_ratios[pair] = np.mean(hedge_ratios_series[-1000:])

    def _calculate_kalman_hedge_ratio(self, pair, col_base, col_quote):
        """Calculate dynamic hedge ratio using Kalman filtering."""
        from cmds.kalman_hedge import KalmanHedgeRatioVectorized

        base, quote = pair.split('-')
        spread_col = f"spread_{base}_{quote}"
        hedge_col = f"hedge_{base}_{quote}"

        prices_base = self.df[col_base].values
        prices_quote = self.df[col_quote].values

        kalman = KalmanHedgeRatioVectorized(delta=1e-4, vw=1e-3)
        betas, spreads = kalman.fit(prices_base, prices_quote)

        # Clip to reasonable range (same as rolling OLS)
        betas = np.clip(betas, 0.1, 10.0)
        # Recalculate spreads with clipped betas
        spreads = np.log(prices_base) - betas * np.log(prices_quote)

        self.df[hedge_col] = betas
        self.df[spread_col] = spreads
        self.spread_cols.append(spread_col)
        self.hedge_ratios[pair] = float(np.mean(betas[-1000:]))

    def _get_current_row(self):
        if self.current_idx >= len(self.df):
            return self.df.iloc[-1]
        return self.df.iloc[self.current_idx]

    def _get_obs(self):
        """Enhanced observation with cooldown and half-life features.

        Unbounded features are clipped to prevent magnitude-based shortcuts.
        """
        row = self._get_current_row()
        obs = []

        # Per-pair features (8 per pair)
        for i, pair in enumerate(self.pair_list):
            base, quote = pair.split('-')

            z_col = f"zscore_{base}_{quote}"
            obs.append(np.clip(row[z_col], -5.0, 5.0))

            momentum_col = f"momentum_{base}_{quote}"
            obs.append(np.clip(row[momentum_col], -1.0, 1.0))

            volatility_col = f"volatility_{base}_{quote}"
            obs.append(np.clip(row[volatility_col], 0.0, 2.0))

            vol_regime_col = f"vol_regime_{base}_{quote}"
            obs.append(row[vol_regime_col])

            obs.append(self.positions[i])
            obs.append(np.clip(self.time_in_position[i] / 100.0, 0.0, 2.0))

            # Half-life feature (normalized)
            hl = self.half_lives.get(pair, 50.0)
            obs.append(hl / 100.0)

            # Cooldown remaining (normalized)
            cooldown_remaining = max(0, self.cooldown_steps - self.steps_since_trade[i])
            obs.append(cooldown_remaining / max(self.cooldown_steps, 1))

        # Global features (4)
        obs.append(np.clip(self.portfolio_value / self.initial_capital, 0.5, 2.0))
        obs.append(np.clip(self.recent_trade_count / 10.0, 0.0, 2.0))
        obs.append(np.clip(self.unrealized_pnl / self.initial_capital, -0.5, 0.5))

        # Rolling trade intensity (trades in recent window / window size)
        trade_intensity = len(self.recent_trade_steps) / max(self.progressive_penalty_window, 1)
        obs.append(trade_intensity)

        return np.array(obs, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.done_flag = False
        self.current_idx = self.window_size
        if self.current_idx >= len(self.df):
            self.current_idx = len(self.df) - 1

        self.step_counter = 0
        self.positions = np.zeros(self.num_pairs, dtype=np.float32)
        self.last_positions = np.zeros_like(self.positions)
        self.time_in_position = np.zeros(self.num_pairs, dtype=np.int32)
        self.portfolio_value = self.initial_capital
        self.trades_count = 0
        self.recent_trade_count = 0

        # Reset cooldown and progressive penalty state
        self.steps_since_trade = np.full(self.num_pairs, self.cooldown_steps + 1, dtype=np.int32)
        self.recent_trade_steps = []

        self.equity_curve = []
        self.dates = []
        self.trade_history = []
        self.entry_spreads = np.zeros(self.num_pairs, dtype=np.float32)
        self.unrealized_pnl = 0.0

        # Per-pair tracking
        self.equity_curve_per_pair = {pair: [] for pair in self.pair_list}
        self.dates_per_pair = {pair: [] for pair in self.pair_list}
        self.pair_values = {pair: self.initial_capital / len(self.pair_list)
                           for pair in self.pair_list}
        self.time_in_market_steps = 0

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        """Step with cooldown, progressive penalty, and time-scaled holding reward."""
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Scale positions by volatility regime
        row_now = self._get_current_row()
        scaled_action = action.copy()

        for i, pair in enumerate(self.pair_list):
            base, quote = pair.split('-')
            vol_regime_col = f"vol_regime_{base}_{quote}"
            vol_regime = row_now[vol_regime_col]

            # Only apply inverse-vol position sizing when vol gate is NOT active
            # (otherwise scaling UP in low vol conflicts with gate suppression)
            if vol_regime >= self.min_vol_regime:
                # Low vol (0) -> scale up (1.5x), High vol (1) -> scale down (0.5x)
                vol_scalar = 1.5 - vol_regime
                scaled_action[i] *= vol_scalar

        scaled_action = np.clip(scaled_action, -0.5, 0.5)
        action = scaled_action

        # ============================================
        # VOL REGIME GATE: scale new entries toward zero in low-vol periods
        # ============================================
        for i, pair in enumerate(self.pair_list):
            base, quote = pair.split('-')
            vol_regime_col = f"vol_regime_{base}_{quote}"
            vol_regime = row_now[vol_regime_col]

            if vol_regime < self.min_vol_regime:
                # Only gate NEW entries / position changes — keep existing positions
                vol_scale = (vol_regime / max(self.min_vol_regime, 1e-8)) ** 2
                # Blend action toward current position (no change)
                action[i] = self.positions[i] + (action[i] - self.positions[i]) * vol_scale

        # ============================================
        # Z-SCORE ENTRY THRESHOLD GATE: only enter when |z| is strong enough
        # ============================================
        for i, pair in enumerate(self.pair_list):
            if abs(self.positions[i]) < 0.01:  # Currently flat → this is a new entry
                base, quote = pair.split('-')
                z_col = f"zscore_{base}_{quote}"
                z_val = abs(row_now[z_col])
                if self.min_zscore_entry > 0 and z_val < self.min_zscore_entry:
                    # Blend action toward 0 (flat) proportionally
                    scale = z_val / max(self.min_zscore_entry, 1e-8)
                    action[i] = action[i] * scale

        # ============================================
        # CORRELATION GATE: suppress new entries when pair correlation breaks down
        # ============================================
        for i, pair in enumerate(self.pair_list):
            if abs(self.positions[i]) < 0.01:  # Currently flat → new entry
                base, quote = pair.split('-')
                corr_col = f"corr_{base}_{quote}"
                corr_val = row_now[corr_col]
                if self.min_correlation > 0 and corr_val < self.min_correlation:
                    # Blend action toward 0 (flat) proportionally
                    scale = max(corr_val, 0.0) / max(self.min_correlation, 1e-8)
                    action[i] = action[i] * scale

        # ============================================
        # COOLDOWN ENFORCEMENT
        # ============================================
        for i in range(self.num_pairs):
            if self.steps_since_trade[i] < self.cooldown_steps:
                # Force action to stay at current position during cooldown
                action[i] = self.positions[i]

        # Store old positions
        old_positions = self.positions.copy()

        # Calculate PnL from existing positions
        step_pnl, pairwise_pnls = self._compute_pnl()
        realized_pnl = step_pnl

        # Calculate position changes and transaction costs
        position_changes = np.abs(action - self.positions)
        total_position_change = position_changes.sum()

        transaction_cost = 0.0
        trades_this_step = 0

        for i in range(self.num_pairs):
            if position_changes[i] > self.min_trade_threshold:
                trades_this_step += 1
                transaction_cost += position_changes[i] * self.initial_capital * self.transaction_cost

        step_pnl -= transaction_cost

        # Funding cost
        funding_cost = np.sum(np.abs(self.positions)) * self.initial_capital * self.funding_spread
        step_pnl -= funding_cost

        # Update portfolio value
        self.portfolio_value += step_pnl

        # ============================================
        # PROGRESSIVE TRADE PENALTY
        # ============================================
        # Count recent trades in window
        recent_count = len(self.recent_trade_steps)

        # ============================================
        # BALANCED REWARD FUNCTION (6 components)
        # ============================================
        # Reward normalization constant
        reward_norm = self.initial_capital / 1000.0  # = 100 for 100k capital

        # Component 1: Raw PnL (dominant signal)
        reward = realized_pnl

        # Component 2: Progressive transaction cost penalty
        if trades_this_step > 0:
            progressive_multiplier = 1 + recent_count
            reward -= self.trade_penalty * transaction_cost * progressive_multiplier

        # Component 3: Smooth quadratic position change penalty
        position_change_penalty = 0.1 * (total_position_change ** 2) * reward_norm
        reward -= position_change_penalty

        # Component 4: Mean-reversion signal bonus (reduced to prevent over-entry)
        for i, pair in enumerate(self.pair_list):
            base, quote = pair.split('-')
            z_col = f"zscore_{base}_{quote}"
            z_val = row_now[z_col]
            pos = action[i]

            # Correct direction: short when z > 0, long when z < 0
            directional_alignment = -pos * z_val
            z_magnitude = max(0, abs(z_val) - 0.5)
            mean_rev_reward = self.mean_reversion_bonus * directional_alignment * z_magnitude
            reward += mean_rev_reward * (self.initial_capital / 100000.0)

        # Component 5: Time-scaled holding reward
        for i, pair in enumerate(self.pair_list):
            if abs(self.positions[i]) > 0.01:
                base, quote = pair.split('-')
                z_col = f"zscore_{base}_{quote}"
                z_val = row_now[z_col]
                alignment = -self.positions[i] * z_val
                if alignment > 0:
                    # Time-scaled: starts at 0, grows to 1x at 10 steps, caps at 2x at 40 steps
                    time_factor = min(np.sqrt(self.time_in_position[i] / 10.0), 2.0)
                    reward += self.holding_reward * self.initial_capital * time_factor

        # Component 6: Realized profit bonus when closing winning position
        for i, pair in enumerate(self.pair_list):
            if abs(old_positions[i]) > 0.01 and abs(action[i]) < 0.01:
                # Closing a position - check if profitable
                base, quote = pair.split('-')
                spread_col = f"spread_{base}_{quote}"
                current_spread = row_now[spread_col]
                entry_spread = self.entry_spreads[i]
                if entry_spread != 0.0:
                    spread_change = current_spread - entry_spread
                    direction = np.sign(old_positions[i])
                    notional = self.initial_capital * abs(old_positions[i])
                    close_pnl = notional * direction * spread_change
                    if close_pnl > 0:
                        reward += 0.5 * close_pnl  # +50% of realized profit

        # Normalize reward to sensible range for PPO
        reward = reward / reward_norm

        # Clip reward to prevent extreme values
        reward = np.clip(reward, -10.0, 10.0)

        # Risk management
        done = False
        truncated = False
        if self.portfolio_value <= (self.risk_stop * self.initial_capital):
            reward = -10.0
            done = True
            truncated = True

        # Update cooldown and trade tracking
        if trades_this_step > 0:
            self.trades_count += trades_this_step
            self.recent_trade_count += 1
            self.recent_trade_steps.append(self.step_counter)
            # Reset cooldown for pairs that traded
            for i in range(self.num_pairs):
                if position_changes[i] > self.min_trade_threshold:
                    self.steps_since_trade[i] = 0

        # Increment cooldown counters
        self.steps_since_trade += 1

        # Expire old trades from progressive penalty window
        cutoff = self.step_counter - self.progressive_penalty_window
        self.recent_trade_steps = [s for s in self.recent_trade_steps if s > cutoff]

        if self.step_counter % 10 == 0:
            self.recent_trade_count = max(0, self.recent_trade_count - 1)

        # Update time in position
        for i in range(self.num_pairs):
            if abs(self.positions[i]) > 0.01:
                self.time_in_position[i] += 1
            else:
                self.time_in_position[i] = 0

        # Log equity curve
        self.equity_curve.append(self.portfolio_value)
        self.dates.append(row_now["time"])

        # Per-pair equity tracking
        for i, pair in enumerate(self.pair_list):
            self.pair_values[pair] += pairwise_pnls[i]
            if self.pair_values[pair] < 0:
                self.pair_values[pair] = 0
            self.equity_curve_per_pair[pair].append(self.pair_values[pair])
            self.dates_per_pair[pair].append(row_now["time"])

        # Track time in market
        if np.any(np.abs(self.positions) > 0.01):
            self.time_in_market_steps += 1

        # Record trade history
        self.trade_history.append({
            "step": self.step_counter,
            "time": row_now["time"],
            "old_pos": old_positions,
            "new_pos": action.copy(),
            "step_pnl": step_pnl,
            "portfolio_value": self.portfolio_value,
            "trades_count": trades_this_step,
            "transaction_cost": transaction_cost,
        })

        # Update positions
        self.last_positions = self.positions.copy()
        self.positions = action

        # Track entry spreads for unrealized PnL
        for i, pair in enumerate(self.pair_list):
            base, quote = pair.split('-')
            spread_col = f"spread_{base}_{quote}"
            # Entered a new position (was flat, now have position)
            if abs(old_positions[i]) < 0.01 and abs(action[i]) >= 0.01:
                self.entry_spreads[i] = row_now[spread_col]
            # Closed a position
            elif abs(action[i]) < 0.01:
                self.entry_spreads[i] = 0.0

        # Calculate unrealized PnL
        self.unrealized_pnl = self._compute_unrealized_pnl()

        # Advance time
        self.current_idx += self.step_size
        self.step_counter += 1

        # Check episode termination
        if not done:
            if self.current_idx >= len(self.df) - 1:
                done = True
            elif self.step_counter >= self.max_episode_steps:
                done = True
                truncated = True

        obs = self._get_obs()
        info = {
            "portfolio_value": self.portfolio_value,
            "trades_count": self.trades_count,
            "transaction_cost": transaction_cost,
            "realized_pnl": realized_pnl,
        }
        return obs, reward, done, truncated, info

    def _compute_pnl(self):
        """Calculate PnL with dynamic hedge ratios."""
        if self.step_counter == 0:
            return 0.0, [0.0] * self.num_pairs

        row_now = self._get_current_row()
        row_prev_idx = self.current_idx - self.step_size
        if row_prev_idx < 0:
            row_prev_idx = 0
        row_prev = self.df.iloc[row_prev_idx]

        total_pnl = 0.0
        pairwise_pnls = []

        for i, pair in enumerate(self.pair_list):
            base, quote = pair.split('-')
            spread_col = f"spread_{base}_{quote}"

            spread_now = row_now[spread_col]
            spread_prev = row_prev[spread_col]
            spread_diff = spread_now - spread_prev

            pos_frac = self.positions[i]
            notional = self.initial_capital * abs(pos_frac)
            direction = np.sign(pos_frac)
            pair_pnl = notional * direction * spread_diff
            total_pnl += pair_pnl
            pairwise_pnls.append(pair_pnl)

        return total_pnl, pairwise_pnls

    def _compute_unrealized_pnl(self):
        """Calculate unrealized PnL based on actual entry spreads."""
        if self.step_counter == 0:
            return 0.0

        unrealized = 0.0
        row_now = self._get_current_row()

        for i, pair in enumerate(self.pair_list):
            if abs(self.positions[i]) < 0.01:
                continue

            base, quote = pair.split('-')
            spread_col = f"spread_{base}_{quote}"
            current_spread = row_now[spread_col]
            entry_spread = self.entry_spreads[i]

            if entry_spread != 0.0:
                spread_change = current_spread - entry_spread
                pos_frac = self.positions[i]
                notional = self.initial_capital * abs(pos_frac)
                direction = np.sign(pos_frac)
                unrealized += notional * direction * spread_change

        return unrealized

    def render(self, mode='human'):
        print(f"Step: {self.step_counter}, "
              f"Index: {self.current_idx}, "
              f"Value: {self.portfolio_value:.2f}, "
              f"Trades: {self.trades_count}, "
              f"Recent Trades: {self.recent_trade_count}")
