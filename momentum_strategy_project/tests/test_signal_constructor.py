"""
Unit tests for SignalConstructor

Tests composite signal construction from price momentum,
sentiment momentum, and Frog-in-the-Pan scores.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from signals.signal_constructor import SignalConstructor
from signals.frog_in_pan_detector import FrogInPanDetector


class TestSignalConstructor(unittest.TestCase):
    """Test cases for SignalConstructor class"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create sample data with multi-index (date, ticker)
        dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
        tickers = ['AAPL', 'MSFT', 'GOOGL']

        # Create multi-index
        np.random.seed(42)
        idx = pd.MultiIndex.from_product([dates, tickers], names=['date', 'ticker'])

        # Sample prices (trending up with noise)
        n_rows = len(dates) * len(tickers)
        prices_flat = np.tile(
            np.cumsum(np.random.randn(len(dates), len(tickers)) * 0.02 + 0.001, axis=0) + 100,
            (1, 1)
        ).T.ravel()[:n_rows]

        self.prices = pd.DataFrame(
            {'close': prices_flat, 'open': prices_flat * 0.999},
            index=idx
        )

        # Sample sentiment (mean-reverting with trend)
        sentiment_flat = (
            np.tile(np.random.randn(len(dates), len(tickers)) * 0.1, (1, 1)).T.ravel()[:n_rows] +
            np.repeat(np.linspace(-0.2, 0.2, len(dates)), len(tickers))[:n_rows]
        )
        sentiment_flat = np.clip(sentiment_flat, -1, 1)

        self.sentiment = pd.DataFrame(
            {'sentiment': sentiment_flat},
            index=idx
        )
        
        # Initialize constructor
        self.constructor = SignalConstructor(
            price_weight=0.40,
            sentiment_weight=0.35,
            frog_weight=0.25,
            normalize_cross_section=False  # Disable for testing
        )
        
        # Initialize detector
        self.detector = FrogInPanDetector(
            gradual_window=63,
            sudden_threshold=2.0,
            min_persistence=126
        )
    
    def test_initialization(self):
        """Test constructor initialization"""
        self.assertAlmostEqual(self.constructor.price_weight, 0.40)
        self.assertAlmostEqual(self.constructor.sentiment_weight, 0.35)
        self.assertAlmostEqual(self.constructor.frog_weight, 0.25)
        self.assertFalse(self.constructor.normalize_cross_section)
    
    def test_weights_sum_to_one(self):
        """Test that signal weights sum to 1.0"""
        total_weight = (
            self.constructor.price_weight +
            self.constructor.sentiment_weight +
            self.constructor.frog_weight
        )
        self.assertAlmostEqual(total_weight, 1.0)
    
    def test_signal_construction(self):
        """Test composite signal construction"""
        signals = self.constructor.construct_signals(
            prices=self.prices,
            sentiment=self.sentiment,
            frog_detector=self.detector,
        )

        # Check output shape
        self.assertIsInstance(signals, pd.DataFrame)
        # Should have 4 columns: price_momentum, sentiment_momentum, frog_score, composite_signal
        self.assertEqual(signals.shape[1], 4)
        # Should have correct number of tickers in index
        self.assertEqual(signals.index.get_level_values('ticker').nunique(), 3)

        # Check dates (signals start after lookback windows, around mid-2020)
        self.assertGreaterEqual(signals.index.get_level_values('date')[0], pd.Timestamp('2020-01-01'))
        self.assertLessEqual(signals.index.get_level_values('date')[-1], pd.Timestamp('2023-12-31'))

        # Check signals are finite
        self.assertTrue(np.all(np.isfinite(signals.dropna())))
    
    def test_signal_range(self):
        """Test that signals have reasonable range"""
        signals = self.constructor.construct_signals(
            prices=self.prices,
            sentiment=self.sentiment,
            frog_detector=self.detector,
        )

        # Signals should typically be in reasonable range
        # Calculate mean and std of composite_signal column
        signal_mean = signals['composite_signal'].mean()
        signal_std = signals['composite_signal'].std()

        self.assertLess(abs(signal_mean), 1.0)  # Mean near zero
        self.assertGreater(signal_std, 0.01)     # Has some variation
        self.assertLess(signal_std, 5.0)         # Not too extreme
    
    def test_price_momentum_component(self):
        """Test price momentum calculation"""
        # Create simple trending prices with multi-index
        dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
        tickers_simple = ['UP', 'DOWN']
        idx_simple = pd.MultiIndex.from_product([dates, tickers_simple], names=['date', 'ticker'])

        # UP stock trends up, DOWN stock trends down
        n_dates = len(dates)
        up_prices = np.linspace(100, 200, n_dates)
        down_prices = np.linspace(200, 100, n_dates)

        # Interleave UP and DOWN prices to match multi-index structure
        prices_combined = np.empty(len(idx_simple))
        for i in range(n_dates):
            prices_combined[i * 2] = up_prices[i]      # UP ticker
            prices_combined[i * 2 + 1] = down_prices[i]  # DOWN ticker

        simple_prices = pd.DataFrame(
            {'close': prices_combined, 'open': prices_combined * 0.999},
            index=idx_simple
        )

        # Create matching sentiment with same structure
        np.random.seed(42)
        sentiment_values = np.random.randn(len(idx_simple)) * 0.1
        simple_sentiment = pd.DataFrame(
            {'sentiment': np.clip(sentiment_values, -1, 1)},
            index=idx_simple
        )

        signals = self.constructor.construct_signals(
            prices=simple_prices,
            sentiment=simple_sentiment,
            frog_detector=self.detector
        )

        # UP stock should generally have higher signal than DOWN stock
        signals_unstacked = signals.unstack('ticker')
        avg_signal_up = signals_unstacked['composite_signal']['UP'].mean()
        avg_signal_down = signals_unstacked['composite_signal']['DOWN'].mean()
        self.assertGreater(avg_signal_up, avg_signal_down)
    
    def test_different_weight_combinations(self):
        """Test with different signal weight combinations"""
        weights = [
            (0.5, 0.3, 0.2),
            (0.33, 0.33, 0.34),
            (0.6, 0.25, 0.15)
        ]
        
        for w_price, w_sentiment, w_frog in weights:
            constructor = SignalConstructor(
                price_weight=w_price,
                sentiment_weight=w_sentiment,
                frog_weight=w_frog,
                normalize_cross_section=False
            )
            
            signals = constructor.construct_signals(
                prices=self.prices,
                sentiment=self.sentiment,
                frog_detector=self.detector
            )
            
            # Should produce valid signals
            self.assertIsInstance(signals, pd.DataFrame)
            self.assertGreater(len(signals), 0)
    
    def test_missing_data_handling(self):
        """Test handling of missing data"""
        # Create data with missing values
        prices_with_nan = self.prices.copy()
        # Set some 'close' prices to NaN
        prices_with_nan.loc[prices_with_nan.index[100:110], 'close'] = np.nan

        signals = self.constructor.construct_signals(
            prices=prices_with_nan,
            sentiment=self.sentiment,
            frog_detector=self.detector,
        )

        # Should handle NaNs gracefully
        self.assertIsInstance(signals, pd.DataFrame)
        # Some values may be NaN, but not all
        self.assertLess(signals.isna().sum().sum(), len(signals) * len(signals.columns) * 0.5)
    
    def test_cross_sectional_standardization(self):
        """Test that signals have reasonable cross-sectional properties"""
        signals = self.constructor.construct_signals(
            prices=self.prices,
            sentiment=self.sentiment,
            frog_detector=self.detector,
        )

        # For each date, check signals have variation across stocks
        # Sample unique dates
        unique_dates = signals.index.get_level_values('date').unique()
        for i in range(0, len(unique_dates), 50):  # Sample every 50 days
            date = unique_dates[i]
            cross_section = signals.xs(date, level='date')['composite_signal'].dropna()
            if len(cross_section) > 1:
                mean = cross_section.mean()
                std = cross_section.std()

                # Should have reasonable properties (not normalized in this test)
                self.assertLess(abs(mean), 2.0)  # Mean is finite
                self.assertGreater(std, 0.0)     # Has some variation
                self.assertLess(std, 5.0)        # Not too extreme


def run_tests():
    """Run all tests"""
    unittest.main(argv=[''], exit=False, verbosity=2)


if __name__ == '__main__':
    run_tests()
