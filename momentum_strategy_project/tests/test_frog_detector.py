"""
Unit tests for FrogInPanDetector
"""

import pytest
import numpy as np
import pandas as pd
from src.signals import FrogInPanDetector


def test_detector_initialization():
    """Test detector initializes with correct parameters."""
    detector = FrogInPanDetector(
        gradual_window=63,
        sudden_threshold=2.0
    )
    assert detector.gradual_window == 63
    assert detector.sudden_threshold == 2.0


def test_gradual_shift_detection():
    """Test detector identifies gradual shifts correctly."""
    # Create synthetic data with high initial volatility, then very smooth gradual shift
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')

    # First 300 days: noisy mean-reverting (high volatility)
    noise_period = np.random.randn(300) * 0.15

    # Last 200 days: very smooth gradual shift with minimal noise
    # Use cumsum of small positive increments to ensure high monotonicity
    smooth_increments = np.abs(np.random.randn(200)) * 0.001 + 0.002  # Mostly positive, small steps
    gradual_shift = np.cumsum(smooth_increments)

    sentiment = pd.Series(
        np.concatenate([noise_period, gradual_shift]),
        index=dates
    )

    # Use shorter persistence for testing
    detector = FrogInPanDetector(min_persistence=60, volatility_window=252)
    result = detector.detect_gradual_shifts(sentiment)

    # Should detect gradual shift in later periods (after volatility window builds)
    # Detection should occur in the smooth gradual shift period
    assert result.iloc[350:].sum() > 0, "Should detect gradual shift in smooth period"
    assert len(result) == len(sentiment)


def test_sudden_jump_rejection():
    """Test detector rejects sudden jumps."""
    dates = pd.date_range('2020-01-01', periods=300, freq='D')
    sentiment = pd.Series(0.0, index=dates)
    sentiment.iloc[150] = 0.5  # Sudden jump
    
    detector = FrogInPanDetector()
    result = detector.detect_gradual_shifts(sentiment)
    
    # Should not detect gradual shift due to jump
    assert result.iloc[150:200].sum() == 0
