"""Minimal backtest of the updated RL pair trading strategy."""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

from cmds.env_trading_final import FinalPairTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# Generate synthetic data (avoids slow CSV loading)
print('Creating synthetic data...')
np.random.seed(42)
n = 10000
dates = pd.date_range('2024-01-01', periods=n, freq='1h')
btc = 40000 * np.exp(np.cumsum(np.random.randn(n) * 0.001))
eth = 2500 * np.exp(np.cumsum(np.random.randn(n) * 0.0012))
ltc = 80 * np.exp(np.cumsum(np.random.randn(n) * 0.0015))
df = pd.DataFrame({'time': dates, 'close_btc': btc, 'close_eth': eth, 'close_ltc': ltc})

pair_list = ['btc-eth', 'btc-ltc']

split = int(len(df) * 0.7)
train_df = df.iloc[:split].copy().reset_index(drop=True)
test_df = df.iloc[split:].copy().reset_index(drop=True)
print(f'  Train: {len(train_df)}  Test: {len(test_df)}')

# NEW env params (anti-overtrading)
NEW_KWARGS = dict(
    pair_list=pair_list, window_size=60, step_size=60, initial_capital=100000,
    transaction_cost=0.001, max_episode_steps=100, risk_stop=0.3,
    trade_penalty=5.0, cooldown_steps=6, min_trade_threshold=0.15,
    mean_reversion_bonus=0.2, hedge_method='fixed', holding_reward=0.01,
)

# OLD env params (original)
OLD_KWARGS = dict(
    pair_list=pair_list, window_size=60, step_size=60, initial_capital=100000,
    transaction_cost=0.001, max_episode_steps=100, risk_stop=0.3,
    trade_penalty=1.0, cooldown_steps=0, min_trade_threshold=0.05,
    mean_reversion_bonus=0.5, hedge_method='fixed', holding_reward=0.01,
)

def run_experiment(label, env_kwargs, train_df, test_df):
    def make_env():
        return FinalPairTradingEnv(df_merged=train_df, **env_kwargs)

    print(f'\n  Training PPO ({label})...')
    vec_env = DummyVecEnv([make_env])
    model = PPO("MlpPolicy", vec_env, learning_rate=1e-4, n_steps=512,
                gamma=0.999, ent_coef=0.005, verbose=0,
                policy_kwargs=dict(net_arch=[64, 64]))
    model.learn(total_timesteps=10000)

    test_env = FinalPairTradingEnv(df_merged=test_df, **{**env_kwargs, 'max_episode_steps': 1000})
    obs, _ = test_env.reset()
    done = False
    steps = 0
    while not done and steps < 500:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        steps += 1

    eq = np.array(test_env.equity_curve)
    iv = test_env.initial_capital
    fv = test_env.portfolio_value
    ret = (fv - iv) / iv * 100
    trades = test_env.trades_count
    pk = np.maximum.accumulate(eq)
    dd = (pk - eq) / pk
    maxdd = np.max(dd) * 100 if len(dd) > 0 else 0.0
    r = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
    sr = (r.mean() / r.std()) * np.sqrt(8760) if len(r) > 0 and r.std() > 1e-12 else 0.0
    days = steps / 24.0
    tpd = trades / days if days > 0 else 0.0

    return dict(label=label, fv=fv, ret=ret, trades=trades, maxdd=maxdd, sharpe=sr, tpd=tpd, steps=steps, days=days)

# Run both experiments
print('Running OLD params (baseline)...')
old = run_experiment('OLD', OLD_KWARGS, train_df, test_df)
print('Running NEW params (anti-overtrading)...')
new = run_experiment('NEW', NEW_KWARGS, train_df, test_df)

# Print comparison
print()
print('=' * 65)
print('  BEFORE vs AFTER: Anti-Overtrading Fix Results')
print('=' * 65)
print(f'  {"Metric":<20s} {"OLD (before)":<20s} {"NEW (after)":<20s}')
print(f'  {"-"*20} {"-"*20} {"-"*20}')
print(f'  {"Final Value":<20s} ${old["fv"]:>14,.0f}    ${new["fv"]:>14,.0f}')
print(f'  {"Total Return":<20s} {old["ret"]:>+14.2f}%   {new["ret"]:>+14.2f}%')
print(f'  {"Sharpe Ratio":<20s} {old["sharpe"]:>+14.2f}    {new["sharpe"]:>+14.2f}')
print(f'  {"Max Drawdown":<20s} {old["maxdd"]:>14.2f}%   {new["maxdd"]:>14.2f}%')
print(f'  {"Total Trades":<20s} {old["trades"]:>14d}    {new["trades"]:>14d}')
print(f'  {"Trades/Day":<20s} {old["tpd"]:>14.1f}    {new["tpd"]:>14.1f}')
print(f'  {"Test Steps":<20s} {old["steps"]:>14d}    {new["steps"]:>14d}')
print('=' * 65)

trade_reduction = (1 - new['trades'] / max(old['trades'], 1)) * 100 if old['trades'] > 0 else 0
print(f'\n  Trade reduction:  {trade_reduction:.0f}%')
print(f'  Sharpe change:    {old["sharpe"]:+.2f} -> {new["sharpe"]:+.2f}')
print(f'  DD change:        {old["maxdd"]:.1f}% -> {new["maxdd"]:.1f}%')
print('=' * 65)
