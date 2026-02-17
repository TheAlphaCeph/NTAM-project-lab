"""Overfitting validation: walk-forward, random splits, and regime testing.

Uses PPO with [128,128] network, VecNormalize, and 100k training steps
per run. Tests whether the strategy generalizes beyond a single train/test split.

Usage:
    python validate_overfitting.py
"""
import sys, os, warnings, time
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

import torch
np.random.seed(42)
torch.manual_seed(42)

from cmds.data_loading import create_merged_df
from cmds.env_trading_final import FinalPairTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PAIR_LIST = ['btc-eth', 'btc-ltc']
TIMESTEPS = 100_000
STEP_SIZE = 60       # 1-hour env steps
MAX_EVAL_STEPS = 3000

ENV_KWARGS = dict(
    pair_list=PAIR_LIST, window_size=60, step_size=STEP_SIZE,
    initial_capital=100_000, transaction_cost=0.001, max_episode_steps=500,
    risk_stop=0.3, trade_penalty=5.0, cooldown_steps=6,
    min_trade_threshold=0.15, mean_reversion_bonus=0.2,
    hedge_method='fixed', holding_reward=0.01,
    min_vol_regime=0.3,
    min_zscore_entry=1.0,
    min_correlation=0.5,
)

# ---------------------------------------------------------------------------
# Shared helper: train PPO and evaluate on OOS data
# ---------------------------------------------------------------------------
def train_and_evaluate(train_df, test_df, env_kwargs, label, timesteps=TIMESTEPS):
    """Train PPO with VecNormalize and evaluate on out-of-sample data.

    Returns dict with sharpe, return_pct, trades, max_dd_pct, trades_per_day.
    """
    def make_env():
        return FinalPairTradingEnv(df_merged=train_df, **env_kwargs)

    vec_env = DummyVecEnv([make_env])
    model = PPO(
        "MlpPolicy", vec_env, learning_rate=1e-4, n_steps=2048,
        batch_size=64, gamma=0.999, ent_coef=0.005, verbose=0,
        policy_kwargs=dict(net_arch=[128, 128]),
    )
    model.learn(total_timesteps=timesteps)

    # Evaluate on test set
    test_kw = {**env_kwargs, 'max_episode_steps': 5000}
    test_env = FinalPairTradingEnv(df_merged=test_df, **test_kw)
    obs, _ = test_env.reset()
    done, steps = False, 0
    while not done and steps < MAX_EVAL_STEPS:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        steps += 1

    eq = np.array(test_env.equity_curve)
    iv = test_env.initial_capital
    fv = test_env.portfolio_value
    ret = (fv - iv) / iv * 100
    trades = test_env.trades_count

    # Max drawdown
    pk = np.maximum.accumulate(eq) if len(eq) > 0 else np.array([iv])
    dd = (pk - eq) / pk if len(eq) > 0 else np.array([0])
    maxdd = float(np.max(dd) * 100)

    # Sharpe (hourly returns annualised)
    r = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
    sr = float((r.mean() / r.std()) * np.sqrt(8760)) if len(r) > 0 and r.std() > 1e-12 else 0.0

    days = steps / 24.0
    tpd = trades / days if days > 0 else 0.0

    return dict(label=label, sharpe=sr, return_pct=ret, trades=trades,
                max_dd_pct=maxdd, trades_per_day=tpd, steps=steps, days=days)


def print_results_table(results, title):
    print(f'\n{"="*80}')
    print(f'  {title}')
    print(f'{"="*80}')
    print(f'  {"Window":<28s} {"Sharpe":>8s} {"Return%":>9s} {"Trades":>7s} '
          f'{"MaxDD%":>7s} {"Trd/Day":>8s} {"Days":>6s}')
    print(f'  {"-"*28} {"-"*8} {"-"*9} {"-"*7} {"-"*7} {"-"*8} {"-"*6}')
    for r in results:
        print(f'  {r["label"]:<28s} {r["sharpe"]:>+8.2f} {r["return_pct"]:>+9.2f} '
              f'{r["trades"]:>7d} {r["max_dd_pct"]:>7.2f} {r["trades_per_day"]:>8.1f} '
              f'{r["days"]:>6.1f}')

    sharpes = [r['sharpe'] for r in results]
    mean_sr = np.mean(sharpes)
    std_sr = np.std(sharpes)
    positive = sum(1 for s in sharpes if s > 0)
    print(f'\n  Mean Sharpe: {mean_sr:+.2f}  Std: {std_sr:.2f}  '
          f'Positive: {positive}/{len(sharpes)} ({positive/len(sharpes)*100:.0f}%)')
    return mean_sr, std_sr, positive / len(sharpes) if sharpes else 0


# ---------------------------------------------------------------------------
# Section 1: Walk-Forward Analysis
# ---------------------------------------------------------------------------
def walk_forward(merged_df):
    """Expanding-window walk-forward with 30-day test blocks."""
    print('\n' + '#'*80)
    print('#  SECTION 1: Walk-Forward Analysis')
    print('#'*80)

    total_rows = len(merged_df)
    rows_per_day = 24 * 60  # minute data, 1440 rows/day

    # Define windows in days
    initial_train_days = 200
    test_block_days = 30
    slide_days = 30

    results = []
    window_num = 0

    train_end_day = initial_train_days
    while train_end_day + test_block_days <= 365:
        train_end_row = min(train_end_day * rows_per_day, total_rows)
        test_start_row = train_end_row
        test_end_row = min((train_end_day + test_block_days) * rows_per_day, total_rows)

        if test_end_row - test_start_row < 5000:
            # Not enough test data
            train_end_day += slide_days
            continue

        train_df = merged_df.iloc[:train_end_row].copy().reset_index(drop=True)
        test_df = merged_df.iloc[test_start_row:test_end_row].copy().reset_index(drop=True)

        label = f'WF{window_num}: [0-{train_end_day}d]->[{train_end_day}-{train_end_day+test_block_days}d]'
        print(f'\n  {label}  (train={len(train_df)} rows, test={len(test_df)} rows)')

        t0 = time.time()
        r = train_and_evaluate(train_df, test_df, ENV_KWARGS, label)
        print(f'    Sharpe={r["sharpe"]:+.2f}  Return={r["return_pct"]:+.2f}%  '
              f'Trades={r["trades"]}  ({time.time()-t0:.0f}s)')

        results.append(r)
        window_num += 1
        train_end_day += slide_days

    return results


# ---------------------------------------------------------------------------
# Section 2: Random Chronological Splits
# ---------------------------------------------------------------------------
def random_splits(merged_df, n_splits=5, seed=42):
    """Random split points between 40%-80% of the data."""
    print('\n' + '#'*80)
    print('#  SECTION 2: Random Chronological Splits')
    print('#'*80)

    rng = np.random.RandomState(seed)
    split_fracs = rng.uniform(0.4, 0.8, size=n_splits)
    split_fracs.sort()

    results = []
    for i, frac in enumerate(split_fracs):
        split_idx = int(len(merged_df) * frac)
        train_df = merged_df.iloc[:split_idx].copy().reset_index(drop=True)
        test_df = merged_df.iloc[split_idx:].copy().reset_index(drop=True)

        label = f'Split{i}: {frac:.0%} ({len(train_df)}/{len(test_df)})'
        print(f'\n  {label}')

        t0 = time.time()
        r = train_and_evaluate(train_df, test_df, ENV_KWARGS, label)
        print(f'    Sharpe={r["sharpe"]:+.2f}  Return={r["return_pct"]:+.2f}%  '
              f'Trades={r["trades"]}  ({time.time()-t0:.0f}s)')

        results.append(r)

    return results


# ---------------------------------------------------------------------------
# Section 3: Regime Testing
# ---------------------------------------------------------------------------
def regime_test(merged_df):
    """Train/test across bull, bear, and sideways market regimes."""
    print('\n' + '#'*80)
    print('#  SECTION 3: Regime Testing')
    print('#'*80)

    # Compute 30-day rolling BTC return
    rows_per_day = 24 * 60
    btc_close = merged_df['close_btc'].values

    # Subsample daily for regime classification
    daily_idx = np.arange(0, len(btc_close), rows_per_day)
    daily_close = btc_close[daily_idx]

    rolling_ret_30d = np.full(len(daily_close), np.nan)
    for i in range(30, len(daily_close)):
        rolling_ret_30d[i] = (daily_close[i] / daily_close[i - 30] - 1) * 100

    # Classify regimes
    regimes = {}
    for i in range(30, len(daily_close)):
        ret = rolling_ret_30d[i]
        if ret > 10:
            regimes.setdefault('bull', []).append(i)
        elif ret < -10:
            regimes.setdefault('bear', []).append(i)
        else:
            regimes.setdefault('sideways', []).append(i)

    # Find longest contiguous block of each regime
    def longest_contiguous(indices):
        if not indices:
            return None, None
        best_start, best_len = indices[0], 1
        cur_start, cur_len = indices[0], 1
        for j in range(1, len(indices)):
            if indices[j] == indices[j-1] + 1:
                cur_len += 1
            else:
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
                cur_start, cur_len = indices[j], 1
        if cur_len > best_len:
            best_start, best_len = cur_start, cur_len
        return best_start, best_len

    results = []
    for regime_name in ['bull', 'bear', 'sideways']:
        indices = regimes.get(regime_name, [])
        if not indices:
            print(f'\n  No {regime_name} regime found in data')
            continue

        start_day, length_days = longest_contiguous(indices)
        if length_days < 10:
            print(f'\n  {regime_name} regime block too short ({length_days} days)')
            continue

        # Convert back to minute indices
        test_start = start_day * rows_per_day
        test_end = min((start_day + length_days) * rows_per_day, len(merged_df))

        # Train on everything before the regime block
        if test_start < rows_per_day * 60:
            print(f'\n  {regime_name} regime too early for meaningful training')
            continue

        train_df = merged_df.iloc[:test_start].copy().reset_index(drop=True)
        test_df = merged_df.iloc[test_start:test_end].copy().reset_index(drop=True)

        label = f'{regime_name.upper()} [{start_day}-{start_day+length_days}d] ({length_days}d)'
        print(f'\n  {label}  (train={len(train_df)}, test={len(test_df)})')

        t0 = time.time()
        r = train_and_evaluate(train_df, test_df, ENV_KWARGS, label)
        print(f'    Sharpe={r["sharpe"]:+.2f}  Return={r["return_pct"]:+.2f}%  '
              f'Trades={r["trades"]}  ({time.time()-t0:.0f}s)')

        results.append(r)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()

    print('Loading full dataset...')
    merged_df = create_merged_df()
    print(f'  Shape: {merged_df.shape}  ({len(merged_df)/1440:.0f} days)')

    # Run all three sections
    wf_results = walk_forward(merged_df)
    rs_results = random_splits(merged_df)
    rg_results = regime_test(merged_df)

    # Print summary tables
    all_results = []
    if wf_results:
        m, s, p = print_results_table(wf_results, 'Walk-Forward Analysis')
        all_results.extend(wf_results)
    if rs_results:
        m, s, p = print_results_table(rs_results, 'Random Chronological Splits')
        all_results.extend(rs_results)
    if rg_results:
        m, s, p = print_results_table(rg_results, 'Regime Testing')
        all_results.extend(rg_results)

    # Overall verdict
    print('\n' + '='*80)
    print('  OVERALL OVERFITTING ASSESSMENT')
    print('='*80)

    sharpes = [r['sharpe'] for r in all_results]
    if sharpes:
        mean_sr = np.mean(sharpes)
        std_sr = np.std(sharpes)
        pct_positive = sum(1 for s in sharpes if s > 0) / len(sharpes)

        print(f'  Total runs:      {len(sharpes)}')
        print(f'  Mean Sharpe:     {mean_sr:+.2f}')
        print(f'  Std Sharpe:      {std_sr:.2f}')
        print(f'  Positive rate:   {pct_positive:.0%} ({sum(1 for s in sharpes if s > 0)}/{len(sharpes)})')
        print(f'  Min Sharpe:      {min(sharpes):+.2f}')
        print(f'  Max Sharpe:      {max(sharpes):+.2f}')

        # Verdict
        if pct_positive >= 0.7 and std_sr < 3.0:
            verdict = 'ROBUST'
            detail = 'Strategy generalizes well across time periods and regimes'
        elif pct_positive >= 0.5 and std_sr < 5.0:
            verdict = 'VARIABLE'
            detail = 'Strategy shows promise but is regime-dependent'
        else:
            verdict = 'OVERFIT'
            detail = 'Strategy performance is inconsistent; likely overfit to initial data split'

        print(f'\n  Verdict:  ** {verdict} **')
        print(f'  {detail}')
    else:
        print('  No results to assess.')

    elapsed = time.time() - t_start
    print(f'\n  Total runtime: {elapsed/60:.1f} min')
    print('='*80)


if __name__ == '__main__':
    main()
