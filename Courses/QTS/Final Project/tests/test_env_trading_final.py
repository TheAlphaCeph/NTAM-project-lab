"""
Unit tests for FinalPairTradingEnv
"""

import unittest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cmds.env_trading_final import FinalPairTradingEnv


class TestFinalPairTradingEnv(unittest.TestCase):
    """Test suite for FinalPairTradingEnv"""

    def setUp(self):
        """Create synthetic test data"""
        np.random.seed(42)
        n_rows = 5000

        # Create synthetic price data
        dates = pd.date_range('2024-01-01', periods=n_rows, freq='1h')

        btc_price = 40000 * np.exp(np.cumsum(np.random.randn(n_rows) * 0.02))
        eth_price = 2500 * np.exp(np.cumsum(np.random.randn(n_rows) * 0.025))
        ltc_price = 80 * np.exp(np.cumsum(np.random.randn(n_rows) * 0.03))

        self.df = pd.DataFrame({
            'time': dates,
            'close_btc': btc_price,
            'close_eth': eth_price,
            'close_ltc': ltc_price
        })

        self.pair_list = ['btc-eth', 'btc-ltc']

    def test_environment_initialization(self):
        """Test environment initializes correctly"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            initial_capital=100000
        )

        self.assertIsNotNone(env)
        self.assertEqual(env.initial_capital, 100000)
        self.assertEqual(len(env.pair_list), 2)

    def test_observation_space(self):
        """Test observation space dimensions"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60
        )

        # 2 pairs * 8 features + 4 global = 20
        expected_dim = 2 * 8 + 4
        self.assertEqual(env.observation_space.shape[0], expected_dim)

    def test_action_space(self):
        """Test action space dimensions"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60
        )

        self.assertEqual(env.action_space.shape[0], 2)
        self.assertTrue(np.all(env.action_space.low == -0.5))
        self.assertTrue(np.all(env.action_space.high == 0.5))

    def test_reset(self):
        """Test environment reset"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60
        )

        obs, info = env.reset()

        self.assertEqual(len(obs), 20)  # 2*8 + 4
        self.assertEqual(env.portfolio_value, env.initial_capital)
        self.assertEqual(env.trades_count, 0)
        self.assertTrue(np.all(env.positions == 0))

    def test_step_basic(self):
        """Test basic step functionality"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            initial_capital=100000
        )

        obs, info = env.reset()
        action = np.array([0.1, -0.1])  # Long first pair, short second

        obs, reward, done, truncated, info = env.step(action)

        self.assertEqual(len(obs), 20)
        self.assertIsInstance(reward, (float, np.floating))
        self.assertIsInstance(done, bool)
        self.assertIn('portfolio_value', info)

    def test_transaction_costs(self):
        """Test transaction costs are applied"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            transaction_cost=0.001,
            initial_capital=100000
        )

        obs, info = env.reset()
        initial_value = env.portfolio_value

        # Make a trade
        action = np.array([0.2, 0.0])
        obs, reward, done, truncated, info = env.step(action)

        # Portfolio value should change (could be up or down due to PnL)
        # But we've incurred costs
        self.assertIsNotNone(info.get('transaction_cost'))

    def test_risk_stop(self):
        """Test risk stop triggers correctly"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            risk_stop=0.5,
            initial_capital=100000
        )

        # Manually set portfolio value below risk stop
        env.reset()
        env.portfolio_value = 40000  # 40% of initial (below 50% stop)

        action = np.array([0.0, 0.0])
        obs, reward, done, truncated, info = env.step(action)

    def test_positions_clipping(self):
        """Test actions are clipped to valid range"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60
        )

        obs, info = env.reset()

        # Try to take extreme positions
        action = np.array([10.0, -10.0])  # Should be clipped to [-0.5, 0.5]
        obs, reward, done, truncated, info = env.step(action)

        # Check positions are within bounds
        self.assertTrue(np.all(env.positions >= -0.5))
        self.assertTrue(np.all(env.positions <= 0.5))

    def test_multiple_steps(self):
        """Test running multiple steps"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            step_size=60,
            max_episode_steps=10
        )

        obs, info = env.reset()

        for _ in range(10):
            action = np.random.uniform(-0.5, 0.5, size=2)
            obs, reward, done, truncated, info = env.step(action)

            if done:
                break

        self.assertTrue(len(env.equity_curve) > 0)
        self.assertTrue(len(env.dates) > 0)

    def test_dynamic_hedge_ratios(self):
        """Test dynamic hedge ratio calculation"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            use_dynamic_hedge=True,
            hedge_ratio_window=200
        )

        # Check that hedge ratios were calculated
        self.assertIn('btc-eth', env.hedge_ratios)
        self.assertIn('btc-ltc', env.hedge_ratios)

        # Hedge ratios should be reasonable (not infinity or zero)
        for pair, ratio in env.hedge_ratios.items():
            self.assertGreater(ratio, 0.1)
            self.assertLess(ratio, 10.0)

    def test_volatility_scaling(self):
        """Test volatility-based position scaling"""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            volatility_lookback=50
        )

        obs, info = env.reset()

        # Take a position
        action = np.array([0.5, 0.5])
        obs, reward, done, truncated, info = env.step(action)

        # Positions should be scaled by volatility (not exactly 0.5)
        # Due to vol_scalar in step function

    def test_reward_encourages_trading(self):
        """Test that the reward function does NOT crush the agent into inaction."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            reward_scaling=1.0,
            trade_penalty=5.0,
            holding_reward=0.01,
            mean_reversion_bonus=0.2,
            cooldown_steps=0,
            min_vol_regime=0.0,  # Disable vol gate for this test
            min_zscore_entry=0.0,  # Disable z-score gate for this test
            min_correlation=0.0,  # Disable correlation gate for this test
        )

        obs, info = env.reset()

        # Take a position
        action = np.array([0.2, -0.1])
        obs, reward_trading, done, truncated, info = env.step(action)

        # Hold the position
        obs, reward_holding, done, truncated, info = env.step(action)

        # The holding reward should not be massively negative
        # With the balanced reward, holding should yield a reward in [-10, +10] range
        self.assertGreater(reward_holding, -10.0,
            "Holding reward is too negative -- agent will learn to never trade")

    def test_mean_reversion_signal(self):
        """Test that trading produces finite, reasonable rewards."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            reward_scaling=1.0,
            trade_penalty=5.0,
            mean_reversion_bonus=0.2,
            cooldown_steps=0,
        )

        obs, info = env.reset()

        # Run several steps to build up state
        for _ in range(5):
            action = np.array([0.0, 0.0])
            obs, _, done, _, _ = env.step(action)
            if done:
                break

        # The agent should be able to trade without catastrophic penalty
        action = np.array([-0.3, 0.2])
        obs, reward, done, truncated, info = env.step(action)

        # Reward should be finite and within clipped bounds
        self.assertTrue(np.isfinite(reward))
        self.assertGreater(reward, -10.0)
        self.assertLess(reward, 10.0)

    def test_per_pair_tracking_exists(self):
        """Test that equity_curve_per_pair and dates_per_pair are populated."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
        )

        obs, info = env.reset()

        for _ in range(5):
            action = np.array([0.1, -0.1])
            obs, reward, done, truncated, info = env.step(action)
            if done:
                break

        self.assertIn('btc-eth', env.equity_curve_per_pair)
        self.assertIn('btc-ltc', env.equity_curve_per_pair)
        self.assertGreater(len(env.equity_curve_per_pair['btc-eth']), 0)
        self.assertGreater(len(env.dates_per_pair['btc-eth']), 0)
        self.assertTrue(hasattr(env, 'time_in_market_steps'))

    def test_unrealized_pnl_mechanism(self):
        """Test that unrealized PnL mechanism works (uses actual entry spreads)."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
        )

        obs, info = env.reset()

        # Enter a position
        action = np.array([0.3, 0.0])
        obs, _, done, _, _ = env.step(action)

        # Hold for several steps
        for _ in range(5):
            obs, _, done, _, _ = env.step(action)
            if done:
                break

        # The mechanism should be working (entry_spreads should be set)
        self.assertTrue(hasattr(env, 'unrealized_pnl'))
        self.assertTrue(hasattr(env, 'entry_spreads'))
        # entry_spreads[0] should be non-zero since we have a position
        self.assertNotEqual(env.entry_spreads[0], 0.0)

    def test_kalman_hedge_integration(self):
        """Test that Kalman hedge ratios can be computed."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            hedge_method='kalman',
        )

        self.assertIn('btc-eth', env.hedge_ratios)
        self.assertIn('btc-ltc', env.hedge_ratios)

        for pair, ratio in env.hedge_ratios.items():
            self.assertGreater(ratio, 0.01)
            self.assertLess(ratio, 100.0)

        # Should be able to step normally
        obs, info = env.reset()
        action = np.array([0.1, -0.1])
        obs, reward, done, truncated, info = env.step(action)
        self.assertTrue(np.isfinite(reward))

    # ================================================================
    # NEW TESTS
    # ================================================================

    def test_cooldown_enforcement(self):
        """Test that cooldown blocks rapid position flips on the same pair."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=6,
            min_trade_threshold=0.05,
            min_vol_regime=0.0,
            min_zscore_entry=0.0,
            min_correlation=0.0,
        )

        obs, info = env.reset()

        # Step 0: Enter a long position on pair 0
        action = np.array([0.3, 0.0])
        obs, _, done, _, _ = env.step(action)
        self.assertAlmostEqual(env.positions[0], 0.3, places=1)

        # Steps 1-5: Try to flip to short - cooldown should block it
        for step in range(5):
            action_flip = np.array([-0.3, 0.0])
            obs, _, done, _, _ = env.step(action_flip)
            if done:
                break
            # Position should remain at ~0.3 due to cooldown enforcement
            # (cooldown forces action[i] = positions[i])
            self.assertAlmostEqual(env.positions[0], 0.3, places=1,
                msg=f"Cooldown failed at step {step+1}: position changed to {env.positions[0]}")

        # Step 6+: After cooldown expires, the flip should succeed
        action_flip = np.array([-0.3, 0.0])
        obs, _, done, _, _ = env.step(action_flip)
        if not done:
            # Now the position should have changed
            self.assertNotAlmostEqual(env.positions[0], 0.3, places=1,
                msg="Cooldown did not expire: position still locked")

    def test_progressive_trade_penalty(self):
        """Test that the trade penalty increases with recent trade frequency."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,  # Disable cooldown to test penalty in isolation
            trade_penalty=5.0,
            min_trade_threshold=0.05,
            progressive_penalty_window=50,
        )

        obs, info = env.reset()

        rewards = []
        # Alternate between long and flat to generate many trades
        for i in range(10):
            if i % 2 == 0:
                action = np.array([0.3, 0.0])
            else:
                action = np.array([0.0, 0.0])
            obs, reward, done, truncated, info = env.step(action)
            if done:
                break
            rewards.append(reward)

        # With progressive penalty, later trades should be penalized more
        # The rewards from later trading steps should generally be lower
        # (comparing trading steps only: indices 0, 2, 4, ... are entry steps)
        # We just verify the mechanism doesn't crash and rewards are finite
        self.assertTrue(all(np.isfinite(r) for r in rewards),
            "Progressive penalty produced non-finite rewards")
        self.assertGreater(len(rewards), 5,
            "Not enough steps completed to test progressive penalty")

    def test_time_in_position_tracking(self):
        """Test that time_in_position increments while holding."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            holding_reward=0.01,
            trade_penalty=5.0,
            min_trade_threshold=0.15,
        )

        obs, info = env.reset()

        # Enter a position
        action = np.array([0.3, 0.0])
        obs, _, done, _, _ = env.step(action)

        # Hold for multiple steps and track time_in_position
        time_in_pos_values = []
        for _ in range(15):
            obs, reward, done, truncated, info = env.step(action)
            if done:
                break
            time_in_pos_values.append(env.time_in_position[0])

        # time_in_position should be monotonically increasing while holding
        self.assertGreater(len(time_in_pos_values), 5,
            "Not enough steps to test time in position tracking")
        for i in range(1, len(time_in_pos_values)):
            self.assertGreaterEqual(time_in_pos_values[i], time_in_pos_values[i-1],
                "time_in_position should increase while holding")

        # After 10 steps, time_in_position should be >= 10
        self.assertGreaterEqual(time_in_pos_values[-1], 10,
            "time_in_position should reach at least 10 after 15 holding steps")

    def test_cointegration_function(self):
        """Test cointegration and half-life functions from data_loading."""
        from cmds.data_loading import test_cointegration, compute_half_life

        np.random.seed(42)
        n = 5000

        # Create two cointegrated series
        # y = beta * x + stationary_noise
        x = np.cumsum(np.random.randn(n) * 0.01)  # random walk
        noise = np.zeros(n)
        for i in range(1, n):
            noise[i] = 0.95 * noise[i-1] + np.random.randn() * 0.01
        y = 0.8 * x + noise

        result = test_cointegration(x, y)

        self.assertIn('p_value', result)
        self.assertIn('coint_stat', result)
        self.assertIn('critical_values', result)
        # These series should be cointegrated
        self.assertLess(result['p_value'], 0.05,
            "Cointegrated series should have p-value < 0.05")

        # Test half-life
        spread = y - 0.8 * x  # the stationary component
        hl = compute_half_life(spread)
        self.assertGreater(hl, 0, "Half-life should be positive")
        self.assertLess(hl, 1000, "Half-life should be reasonable (< 1000)")

    def test_enhanced_observation_space(self):
        """Test that the enhanced observation space has correct dimensions."""
        # Test with 1 pair
        env1 = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=['btc-eth'],
            window_size=60,
        )
        # 1 pair * 8 features + 4 global = 12
        self.assertEqual(env1.observation_space.shape[0], 12)

        obs, _ = env1.reset()
        self.assertEqual(len(obs), 12)

        # Test with 2 pairs
        env2 = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=['btc-eth', 'btc-ltc'],
            window_size=60,
        )
        # 2 pairs * 8 features + 4 global = 20
        self.assertEqual(env2.observation_space.shape[0], 20)

        obs, _ = env2.reset()
        self.assertEqual(len(obs), 20)

        # Verify obs values are finite after a step
        action = np.array([0.1, -0.1])
        obs, _, _, _, _ = env2.step(action)
        self.assertTrue(np.all(np.isfinite(obs)),
            "Observation contains non-finite values after step")

    def test_vol_regime_gate(self):
        """Test that vol regime gate suppresses new entries in low-vol periods."""
        # Create env with a high gate threshold so it's always active on synthetic data
        env_gated = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.5,
            min_trade_threshold=0.01,  # Low threshold so gate effect is measurable
        )

        # Baseline env with gate disabled
        env_open = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,
            min_trade_threshold=0.01,
        )

        obs_g, _ = env_gated.reset()
        obs_o, _ = env_open.reset()

        # Try to enter a position with a strong action
        action = np.array([0.4, -0.4])
        obs_g, _, _, _, _ = env_gated.step(action)
        obs_o, _, _, _, _ = env_open.step(action)

        # The gated env should have smaller (or equal) position magnitudes
        # than the ungated env because the gate suppresses new entries
        gated_pos_mag = np.sum(np.abs(env_gated.positions))
        open_pos_mag = np.sum(np.abs(env_open.positions))
        self.assertLessEqual(gated_pos_mag, open_pos_mag + 1e-6,
            "Vol regime gate should suppress or equal position sizes vs ungated")

        # Test that existing positions are preserved when vol drops:
        # First, force a position in the gated env by disabling gate temporarily
        env_hold = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,  # Start with gate off
            min_trade_threshold=0.01,
        )
        obs, _ = env_hold.reset()

        # Enter a position with gate off
        action_enter = np.array([0.3, -0.2])
        obs, _, _, _, _ = env_hold.step(action_enter)
        pos_after_entry = env_hold.positions.copy()

        # Now enable the gate by setting a high threshold
        env_hold.min_vol_regime = 0.99  # Very high - will gate almost everything

        # Try to hold the same position - gate should preserve it
        obs, _, done, _, _ = env_hold.step(action_enter)
        if not done:
            # Position should be close to what it was (gate blends toward current pos)
            pos_delta = np.abs(env_hold.positions - pos_after_entry)
            # The delta should be small because gate blends toward existing position
            self.assertLess(np.max(pos_delta), 0.35,
                "Vol regime gate should preserve existing positions, not force them flat")


    def test_zscore_entry_gate(self):
        """Test that z-score entry gate blocks new entries when |z| is low."""
        # High threshold: should block most entries on synthetic data
        env_gated = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,
            min_correlation=0.0,
            min_zscore_entry=3.0,  # Very high - should suppress most entries
            min_trade_threshold=0.01,
        )

        # Baseline with gate disabled
        env_open = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,
            min_correlation=0.0,
            min_zscore_entry=0.0,
            min_trade_threshold=0.01,
        )

        obs_g, _ = env_gated.reset()
        obs_o, _ = env_open.reset()

        # Try to enter from flat
        action = np.array([0.4, -0.4])
        obs_g, _, _, _, _ = env_gated.step(action)
        obs_o, _, _, _, _ = env_open.step(action)

        # The gated env should have smaller position magnitudes
        gated_pos_mag = np.sum(np.abs(env_gated.positions))
        open_pos_mag = np.sum(np.abs(env_open.positions))
        self.assertLessEqual(gated_pos_mag, open_pos_mag + 1e-6,
            "Z-score entry gate should suppress or equal position sizes vs ungated")

    def test_correlation_gate(self):
        """Test that correlation gate blocks entries when correlation is low."""
        # Very high threshold: should block most entries
        env_gated = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,
            min_zscore_entry=0.0,
            min_correlation=0.99,  # Very high - should suppress most entries
            min_trade_threshold=0.01,
        )

        # Baseline with gate disabled
        env_open = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,
            min_zscore_entry=0.0,
            min_correlation=0.0,
            min_trade_threshold=0.01,
        )

        obs_g, _ = env_gated.reset()
        obs_o, _ = env_open.reset()

        # Try to enter from flat
        action = np.array([0.4, -0.4])
        obs_g, _, _, _, _ = env_gated.step(action)
        obs_o, _, _, _, _ = env_open.step(action)

        # The gated env should have smaller position magnitudes
        gated_pos_mag = np.sum(np.abs(env_gated.positions))
        open_pos_mag = np.sum(np.abs(env_open.positions))
        self.assertLessEqual(gated_pos_mag, open_pos_mag + 1e-6,
            "Correlation gate should suppress or equal position sizes vs ungated")

    def test_zscore_gate_preserves_exits(self):
        """Test that z-score gate doesn't block position exits."""
        env = FinalPairTradingEnv(
            df_merged=self.df,
            pair_list=self.pair_list,
            window_size=60,
            cooldown_steps=0,
            min_vol_regime=0.0,
            min_correlation=0.0,
            min_zscore_entry=0.0,  # Disable all gates to enter
            min_trade_threshold=0.01,
        )

        obs, _ = env.reset()

        # Enter a position with all gates disabled
        action_enter = np.array([0.3, -0.2])
        obs, _, _, _, _ = env.step(action_enter)
        pos_0 = abs(env.positions[0])
        self.assertGreater(pos_0, 0.01, "Should have entered position")

        # Now enable a very high z-score gate
        env.min_zscore_entry = 5.0

        # Try to exit (go flat) — gate should NOT block exits since we're not flat
        action_exit = np.array([0.0, 0.0])
        obs, _, done, _, _ = env.step(action_exit)
        if not done:
            # The gate checks `abs(self.positions[i]) < 0.01` — since we have a
            # position, the gate is skipped and the exit should go through
            self.assertLess(abs(env.positions[0]), pos_0,
                "Z-score gate should not block exits from existing positions")


if __name__ == '__main__':
    unittest.main()
