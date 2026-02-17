"""Backtest with real crypto data: OLD vs NEW params comparison.
Uses 200k training steps with VecNormalize for stable learning."""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

import torch
np.random.seed(42)
torch.manual_seed(42)

from cmds.data_loading import create_merged_df
from cmds.env_trading_final import FinalPairTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

print('Loading real crypto data...')
merged_df = create_merged_df()
print(f'  Shape: {merged_df.shape}')

pair_list = ['btc-eth', 'btc-ltc']

# Use last 50k rows, split 70/30
df_sub = merged_df.tail(50000).copy().reset_index(drop=True)
split = int(len(df_sub) * 0.7)
train_df = df_sub.iloc[:split].copy().reset_index(drop=True)
test_df = df_sub.iloc[split:].copy().reset_index(drop=True)
print(f'  Train: {len(train_df)}  Test: {len(test_df)}')

TIMESTEPS = 200_000

def run_experiment(label, env_kwargs, train_df, test_df):
    def make_env():
        return FinalPairTradingEnv(df_merged=train_df, **env_kwargs)

    print(f'\n  Training PPO ({label}, {TIMESTEPS} steps)...')
    vec_env = DummyVecEnv([make_env])
    model = PPO("MlpPolicy", vec_env, learning_rate=1e-4, n_steps=2048,
                batch_size=64, gamma=0.999, ent_coef=0.005, verbose=0,
                policy_kwargs=dict(net_arch=[128, 128]))
    model.learn(total_timesteps=TIMESTEPS)
    print(f'  Done.')

    test_env = FinalPairTradingEnv(df_merged=test_df, **{**env_kwargs, 'max_episode_steps': 5000})
    obs, _ = test_env.reset()
    done, steps = False, 0
    while not done and steps < 2000:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        steps += 1

    eq = np.array(test_env.equity_curve)
    iv, fv = test_env.initial_capital, test_env.portfolio_value
    ret = (fv - iv) / iv * 100
    trades = test_env.trades_count
    pk = np.maximum.accumulate(eq) if len(eq) > 0 else np.array([iv])
    dd = (pk - eq) / pk if len(eq) > 0 else np.array([0])
    maxdd = np.max(dd) * 100
    r = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
    sr = (r.mean() / r.std()) * np.sqrt(8760) if len(r) > 0 and r.std() > 1e-12 else 0.0
    days = steps / 24.0
    tpd = trades / days if days > 0 else 0.0
    tim = (test_env.time_in_market_steps / steps * 100) if steps > 0 else 0.0

    return dict(fv=fv, ret=ret, trades=trades, maxdd=maxdd,
                sharpe=sr, tpd=tpd, steps=steps, days=days, tim=tim)

NEW_KWARGS = dict(
    pair_list=pair_list, window_size=60, step_size=60, initial_capital=100000,
    transaction_cost=0.001, max_episode_steps=500, risk_stop=0.3,
    trade_penalty=5.0, cooldown_steps=6, min_trade_threshold=0.15,
    mean_reversion_bonus=0.2, hedge_method='fixed', holding_reward=0.01,
    min_vol_regime=0.3,
    min_zscore_entry=1.0,
    min_correlation=0.5,
)

OLD_KWARGS = dict(
    pair_list=pair_list, window_size=60, step_size=60, initial_capital=100000,
    transaction_cost=0.001, max_episode_steps=500, risk_stop=0.3,
    trade_penalty=1.0, cooldown_steps=0, min_trade_threshold=0.05,
    mean_reversion_bonus=0.5, hedge_method='fixed', holding_reward=0.01,
    min_vol_regime=0.0,
    min_zscore_entry=0.0,
    min_correlation=0.0,
)

print('\n--- OLD params (original) ---')
old = run_experiment('OLD', OLD_KWARGS, train_df, test_df)
print('\n--- NEW params (anti-overtrading) ---')
new = run_experiment('NEW', NEW_KWARGS, train_df, test_df)

print()
print('=' * 68)
print(f'  REAL DATA BACKTEST: {TIMESTEPS//1000}k training steps')
print('=' * 68)
print(f'  {"Metric":<20s} {"OLD (before)":<22s} {"NEW (after)":<22s}')
print(f'  {"-"*20} {"-"*22} {"-"*22}')
print(f'  {"Final Value":<20s} ${old["fv"]:>16,.0f}   ${new["fv"]:>16,.0f}')
print(f'  {"Total Return":<20s} {old["ret"]:>+16.2f}%  {new["ret"]:>+16.2f}%')
print(f'  {"Sharpe Ratio":<20s} {old["sharpe"]:>+16.2f}   {new["sharpe"]:>+16.2f}')
print(f'  {"Max Drawdown":<20s} {old["maxdd"]:>16.2f}%  {new["maxdd"]:>16.2f}%')
print(f'  {"Total Trades":<20s} {old["trades"]:>16d}   {new["trades"]:>16d}')
print(f'  {"Trades/Day":<20s} {old["tpd"]:>16.1f}   {new["tpd"]:>16.1f}')
print(f'  {"Time in Market":<20s} {old["tim"]:>15.1f}%  {new["tim"]:>15.1f}%')
print(f'  {"Test Days":<20s} {old["days"]:>16.1f}   {new["days"]:>16.1f}')
print('=' * 68)
if old['trades'] > 0:
    print(f'  Trade reduction:    {(1 - new["trades"] / old["trades"]) * 100:.0f}%')
print(f'  Sharpe:             {old["sharpe"]:+.2f} -> {new["sharpe"]:+.2f}')
print(f'  Max DD:             {old["maxdd"]:.1f}% -> {new["maxdd"]:.1f}%')
print('=' * 68)
