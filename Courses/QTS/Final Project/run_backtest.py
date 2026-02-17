import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
PROJECT_DIR = "/Users/abhay/Git/quantitative-finance-projects/Courses/QTS/Final Project"
sys.path.insert(0, PROJECT_DIR)
from cmds.data_loading import create_merged_df, select_best_pairs
from cmds.env_trading_final import FinalPairTradingEnv
from cmds.ensemble_agent import EnsembleAgent
print("STEP 1: Loading data")
merged_df = create_merged_df()
print("  Shape:", merged_df.shape)
print("STEP 2: Finding pairs")
pair_results = select_best_pairs(merged_df, max_pairs=4, max_half_life=500, p_value_threshold=0.05)
if not pair_results:
    print("No pairs"); sys.exit(1)
pair_list = [p["pair"] for p in pair_results]
half_lives = {p["pair"]: p["half_life"] for p in pair_results}
print("  Pairs:", pair_list)
print("STEP 3: Split")
n = len(merged_df)
split_idx = int(n * 0.7)
train_df = merged_df.iloc[:split_idx].copy().reset_index(drop=True)
test_df = merged_df.iloc[split_idx:].copy().reset_index(drop=True)
print("  Train:", len(train_df), "Test:", len(test_df))
ENV_KWARGS = dict(pair_list=pair_list, window_size=60, step_size=60, initial_capital=100000, max_leverage=1.0, transaction_cost=0.001, reward_scaling=1.0, max_episode_steps=5000, risk_stop=0.3, trade_penalty=5.0, cooldown_steps=6, min_trade_threshold=0.15, mean_reversion_bonus=0.2, hedge_method="kalman", use_dynamic_hedge=True, half_lives=half_lives)
def make_train_env():
    return FinalPairTradingEnv(df_merged=train_df, **ENV_KWARGS)
def make_test_env():
    return FinalPairTradingEnv(df_merged=test_df, **ENV_KWARGS)
print("STEP 4: Training Ensemble (PPO+SAC, 50k each)")
ensemble = EnsembleAgent(make_env_fn=make_train_env, algorithms=["PPO", "SAC"], timesteps=50000, verbose=0)
print("STEP 5: Backtesting")
test_env = make_test_env()
obs, info = test_env.reset()
done = False
step_count = 0
while not done:
    action, _ = ensemble.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    done = terminated or truncated
    step_count += 1
equity_curve = np.array(test_env.equity_curve)
iv = test_env.initial_capital
fv = test_env.portfolio_value
tr = (fv - iv) / iv * 100
tt = test_env.trades_count
pk = np.maximum.accumulate(equity_curve)
dd = (pk - equity_curve) / pk
md = np.max(dd) * 100 if len(dd) > 0 else 0.0
rets = np.diff(equity_curve) / equity_curve[:-1] if len(equity_curve) > 1 else np.array([])
sr = (rets.mean() / rets.std()) * np.sqrt(8760) if len(rets) > 0 and rets.std() > 1e-12 else 0.0
td = step_count / 24.0
tpd = tt / td if td > 0 else 0.0
tim = (test_env.time_in_market_steps / step_count * 100) if step_count > 0 else 0.0
wr = (rets > 0).sum() / len(rets) * 100 if len(rets) > 0 else 0.0
print()
print("=" * 60)
print("  PAIR TRADING RL ENSEMBLE BACKTEST RESULTS")
print("=" * 60)
print("  Pairs:", pair_list)
print("  Hedge: Kalman | Penalty: 5.0 | Cooldown: 6 | Thresh: 0.15 | MR bonus: 0.2")
print("  Training: 50k steps each (PPO + SAC)")
print("  PPO weight:", round(ensemble.weights.get("PPO",0), 3), "Sharpe:", round(ensemble.sharpes.get("PPO",0), 2))
print("  SAC weight:", round(ensemble.weights.get("SAC",0), 3), "Sharpe:", round(ensemble.sharpes.get("SAC",0), 2))
print("  ---")
print("  Initial capital:  $", round(iv, 2))
print("  Final value:      $", round(fv, 2))
print("  Total return:     ", round(tr, 2), "%")
print("  Sharpe ratio:     ", round(sr, 4))
print("  Max drawdown:     ", round(md, 2), "%")
print("  Total trades:     ", tt)
print("  Trades per day:   ", round(tpd, 2))
print("  Steps:", step_count, "Days:", round(td, 1))
print("  Time in market:   ", round(tim, 1), "%")
print("  Win rate:         ", round(wr, 1), "%")
print("=" * 60)
print("Backtest complete.")
