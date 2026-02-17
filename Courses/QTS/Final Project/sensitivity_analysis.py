"""Parameter sensitivity analysis for the anti-overtrading strategy.

Sweeps each of 4 key parameters across 5 values while holding others at the
current optimum. Uses last 100k rows with a 70/30 split and PPO with [128,128]
network, VecNormalize, and 100k training steps per run.

Usage:
    python sensitivity_analysis.py
"""
import sys, os, warnings, time, copy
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
MAX_EVAL_STEPS = 3000

BASE_ENV_KWARGS = dict(
    pair_list=PAIR_LIST, window_size=60, step_size=60,
    initial_capital=100_000, transaction_cost=0.001, max_episode_steps=500,
    risk_stop=0.3, trade_penalty=5.0, cooldown_steps=6,
    min_trade_threshold=0.15, mean_reversion_bonus=0.2,
    hedge_method='fixed', holding_reward=0.01,
    min_vol_regime=0.3,
    min_zscore_entry=1.0,
    min_correlation=0.5,
)

# Parameter sweep definitions: (name, values_list)
SWEEPS = [
    ('trade_penalty',       [1.0, 3.0, 5.0, 7.0, 10.0]),
    ('cooldown_steps',      [0, 3, 6, 9, 12]),
    ('min_trade_threshold', [0.05, 0.10, 0.15, 0.20, 0.30]),
    ('mean_reversion_bonus',[0.0, 0.1, 0.2, 0.3, 0.5]),
    ('min_vol_regime',      [0.0, 0.2, 0.4, 0.6]),
    ('min_zscore_entry',    [0.0, 0.5, 1.0, 1.5, 2.0]),
    ('min_correlation',     [0.0, 0.3, 0.5, 0.7]),
]


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------
def train_and_evaluate(train_df, test_df, env_kwargs, label, timesteps=TIMESTEPS):
    """Train PPO and evaluate on out-of-sample data."""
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

    pk = np.maximum.accumulate(eq) if len(eq) > 0 else np.array([iv])
    dd = (pk - eq) / pk if len(eq) > 0 else np.array([0])
    maxdd = float(np.max(dd) * 100)

    r = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
    sr = float((r.mean() / r.std()) * np.sqrt(8760)) if len(r) > 0 and r.std() > 1e-12 else 0.0

    days = steps / 24.0
    tpd = trades / days if days > 0 else 0.0

    return dict(label=label, sharpe=sr, return_pct=ret, trades=trades,
                max_dd_pct=maxdd, trades_per_day=tpd, steps=steps, days=days)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()

    print('Loading data (last 100k rows, 70/30 split)...')
    merged_df = create_merged_df()
    df_sub = merged_df.tail(100_000).copy().reset_index(drop=True)
    split = int(len(df_sub) * 0.7)
    train_df = df_sub.iloc[:split].copy().reset_index(drop=True)
    test_df = df_sub.iloc[split:].copy().reset_index(drop=True)
    print(f'  Train: {len(train_df)}  Test: {len(test_df)}')

    all_sweep_results = {}

    for param_name, values in SWEEPS:
        print(f'\n{"="*80}')
        print(f'  Sweeping: {param_name}')
        print(f'  Values: {values}')
        print(f'  Current optimum: {BASE_ENV_KWARGS[param_name]}')
        print(f'{"="*80}')

        results = []
        for val in values:
            env_kw = copy.deepcopy(BASE_ENV_KWARGS)
            env_kw[param_name] = val
            is_default = '  *' if val == BASE_ENV_KWARGS[param_name] else ''

            label = f'{param_name}={val}{is_default}'
            print(f'\n  {label}')

            t0 = time.time()
            r = train_and_evaluate(train_df, test_df, env_kw, label)
            print(f'    Sharpe={r["sharpe"]:+.2f}  Return={r["return_pct"]:+.2f}%  '
                  f'Trades={r["trades"]}  MaxDD={r["max_dd_pct"]:.1f}%  '
                  f'Trd/Day={r["trades_per_day"]:.1f}  ({time.time()-t0:.0f}s)')
            results.append(r)

        all_sweep_results[param_name] = results

        # Print table for this parameter
        print(f'\n  {"-"*72}')
        print(f'  {"Value":<12s} {"Sharpe":>8s} {"Return%":>9s} {"Trades":>7s} '
              f'{"MaxDD%":>7s} {"Trd/Day":>8s}')
        print(f'  {"-"*12} {"-"*8} {"-"*9} {"-"*7} {"-"*7} {"-"*8}')
        for r in results:
            print(f'  {r["label"]:<12s} {r["sharpe"]:>+8.2f} {r["return_pct"]:>+9.2f} '
                  f'{r["trades"]:>7d} {r["max_dd_pct"]:>7.2f} {r["trades_per_day"]:>8.1f}')

        # Assessment
        sharpes = [r['sharpe'] for r in results]
        std_sr = np.std(sharpes)
        pct_positive = sum(1 for s in sharpes if s > 0) / len(sharpes)

        if std_sr < 2.0 and pct_positive > 0.6:
            assessment = 'BROAD PLATEAU (robust)'
        elif std_sr < 4.0:
            assessment = 'MODERATE (acceptable)'
        else:
            assessment = 'SHARP PEAK (overfit risk)'

        print(f'\n  Sharpe std: {std_sr:.2f}  Positive: {pct_positive:.0%}')
        print(f'  Assessment: {assessment}')

    # Overall summary
    print('\n' + '='*80)
    print('  SENSITIVITY ANALYSIS SUMMARY')
    print('='*80)
    print(f'  {"Parameter":<25s} {"Sharpe Std":>10s} {"Pos Rate":>9s} {"Assessment":<30s}')
    print(f'  {"-"*25} {"-"*10} {"-"*9} {"-"*30}')

    for param_name, results in all_sweep_results.items():
        sharpes = [r['sharpe'] for r in results]
        std_sr = np.std(sharpes)
        pct_positive = sum(1 for s in sharpes if s > 0) / len(sharpes)

        if std_sr < 2.0 and pct_positive > 0.6:
            assessment = 'BROAD PLATEAU'
        elif std_sr < 4.0:
            assessment = 'MODERATE'
        else:
            assessment = 'SHARP PEAK'

        print(f'  {param_name:<25s} {std_sr:>10.2f} {pct_positive:>9.0%} {assessment:<30s}')

    # Overall verdict
    all_sharpes = [r['sharpe'] for results in all_sweep_results.values() for r in results]
    overall_positive = sum(1 for s in all_sharpes if s > 0) / len(all_sharpes) if all_sharpes else 0
    overall_std = np.std(all_sharpes) if all_sharpes else 0

    sharp_peak_count = sum(
        1 for results in all_sweep_results.values()
        if np.std([r['sharpe'] for r in results]) >= 4.0
    )

    print(f'\n  Overall: {len(all_sharpes)} runs, '
          f'{overall_positive:.0%} positive, '
          f'std={overall_std:.2f}')

    if sharp_peak_count == 0:
        print('  Verdict:  ** PARAMETERS ARE ROBUST **')
        print('  Strategy performance is stable across reasonable parameter ranges.')
    elif sharp_peak_count <= 1:
        print('  Verdict:  ** MOSTLY ROBUST **')
        print(f'  {sharp_peak_count} parameter(s) show sensitivity; consider wider validation.')
    else:
        print('  Verdict:  ** PARAMETER-SENSITIVE **')
        print(f'  {sharp_peak_count} parameters show sharp peaks; risk of overfit to specific tuning.')

    elapsed = time.time() - t_start
    print(f'\n  Total runtime: {elapsed/60:.1f} min')
    print('='*80)


if __name__ == '__main__':
    main()
