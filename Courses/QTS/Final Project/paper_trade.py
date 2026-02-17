"""Live paper trading with CryptoCompare API.

NO real trades are executed. Fetches live minute-level prices, runs the PPO
model in the same FinalPairTradingEnv used for backtesting, and logs all
decisions to CSV with a terminal dashboard.

Usage:
    python paper_trade.py                     # Train new model, then paper trade
    python paper_trade.py --model path.zip    # Use pre-trained model
    python paper_trade.py --resume            # Resume from saved state
"""
import sys, os, warnings, time, json, argparse, signal
import numpy as np
import pandas as pd
from datetime import datetime, timezone

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))

import torch
np.random.seed(42)
torch.manual_seed(42)

from cmds.data_loading import create_merged_df
from cmds.env_trading_final import FinalPairTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PAIR_LIST = ['btc-eth', 'btc-ltc']
SYMBOLS = ['BTC', 'ETH', 'LTC']
POLL_INTERVAL_SEC = 60    # Fetch new data every 60 seconds
STEP_INTERVAL_MIN = 60    # Environment steps every 60 minutes
BUFFER_SIZE = 500         # Rolling buffer of minute bars
TRAIN_TIMESTEPS = 200_000
RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
STATE_FILE = os.path.join(RESULTS_DIR, 'paper_trade_state.json')
LOG_FILE = os.path.join(RESULTS_DIR, 'paper_trade_log.csv')
VECNORM_FILE = os.path.join(RESULTS_DIR, 'paper_trade_vecnorm.pkl')

ENV_KWARGS = dict(
    pair_list=PAIR_LIST, window_size=60, step_size=1,  # step_size=1 because we control stepping
    initial_capital=100_000, transaction_cost=0.001, max_episode_steps=999999,
    risk_stop=0.3, trade_penalty=5.0, cooldown_steps=6,
    min_trade_threshold=0.15, mean_reversion_bonus=0.2,
    hedge_method='fixed', holding_reward=0.01,
    min_vol_regime=0.3,
    min_zscore_entry=1.0,
    min_correlation=0.5,
)

# Graceful shutdown
_shutdown = False

def _signal_handler(sig, frame):
    global _shutdown
    print('\n  Shutdown signal received, saving state...')
    _shutdown = True

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ---------------------------------------------------------------------------
# PriceFeed: fetch live prices from CryptoCompare
# ---------------------------------------------------------------------------
class PriceFeed:
    """Polls CryptoCompare histominute API for live prices."""

    API_URL = 'https://min-api.cryptocompare.com/data/v2/histominute'

    def __init__(self, symbols=None):
        self.symbols = symbols or SYMBOLS

    def fetch_recent(self, limit=180):
        """Fetch the most recent `limit` minute bars for each symbol.

        Returns dict of {symbol: DataFrame} with columns [time, open, high, low, close, volume].
        """
        import requests

        data = {}
        for sym in self.symbols:
            url = f'{self.API_URL}?fsym={sym}&tsym=USD&limit={limit}'
            try:
                resp = requests.get(url, timeout=30)
                result = resp.json()
            except Exception as e:
                print(f'  [PriceFeed] Error fetching {sym}: {e}')
                continue

            if result.get('Response') != 'Success':
                print(f'  [PriceFeed] API error for {sym}: {result.get("Message", "Unknown")}')
                continue

            rows = result['Data'].get('Data', [])
            if not rows:
                continue

            df = pd.DataFrame(rows)
            df = df[['time', 'open', 'high', 'low', 'close', 'volumeto']].copy()
            df = df.rename(columns={'volumeto': 'volume'})
            df = df.drop_duplicates(subset='time').sort_values('time')
            data[sym] = df

        return data


# ---------------------------------------------------------------------------
# DataBuffer: rolling window of minute-level data
# ---------------------------------------------------------------------------
class DataBuffer:
    """Maintains a rolling buffer of minute bars, merges into env-ready DataFrame."""

    def __init__(self, symbols=None, max_rows=BUFFER_SIZE):
        self.symbols = symbols or SYMBOLS
        self.max_rows = max_rows
        self.buffers = {sym: pd.DataFrame() for sym in self.symbols}

    def update(self, new_data):
        """Merge new data into buffers, dedup by time, trim to max_rows."""
        for sym, df_new in new_data.items():
            if sym not in self.buffers:
                continue
            buf = self.buffers[sym]
            combined = pd.concat([buf, df_new], ignore_index=True)
            combined = combined.drop_duplicates(subset='time').sort_values('time')
            combined = combined.tail(self.max_rows).reset_index(drop=True)
            self.buffers[sym] = combined

    def get_merged_df(self):
        """Build a merged DataFrame like create_merged_df() output."""
        dfs = {}
        for sym in self.symbols:
            buf = self.buffers[sym]
            if buf.empty:
                return None
            prefix = sym.lower()
            df = buf.copy()
            df = df.rename(columns={
                'open': f'open_{prefix}',
                'high': f'high_{prefix}',
                'low': f'low_{prefix}',
                'close': f'close_{prefix}',
                'volume': f'volume_{prefix}',
            })
            dfs[sym] = df

        # Merge on time
        merged = dfs[self.symbols[0]]
        for sym in self.symbols[1:]:
            merged = pd.merge(merged, dfs[sym], on='time', how='inner')

        merged = merged.sort_values('time').reset_index(drop=True)
        merged['time'] = pd.to_datetime(merged['time'], unit='s')
        return merged

    def rows_available(self):
        """Minimum rows across all symbol buffers."""
        if not self.buffers:
            return 0
        counts = [len(buf) for buf in self.buffers.values()]
        return min(counts) if counts else 0

    def load_state(self, state_dict):
        """Restore buffers from saved state."""
        for sym, records in state_dict.items():
            if sym in self.buffers:
                self.buffers[sym] = pd.DataFrame(records)

    def save_state(self):
        """Serialize buffers for JSON persistence."""
        return {sym: buf.to_dict(orient='records') for sym, buf in self.buffers.items()}


# ---------------------------------------------------------------------------
# PaperTradeLogger: CSV + terminal dashboard
# ---------------------------------------------------------------------------
class PaperTradeLogger:
    """Logs trades to CSV and prints a terminal dashboard."""

    def __init__(self, log_file=LOG_FILE):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        if not os.path.exists(log_file):
            with open(log_file, 'w') as f:
                f.write('timestamp,step,portfolio_value,pnl,positions,trades_total,'
                        'trades_this_step,prices\n')

    def log(self, timestamp, step, portfolio_value, pnl, positions, trades_total,
            trades_this_step, prices):
        with open(self.log_file, 'a') as f:
            pos_str = '|'.join(f'{p:.4f}' for p in positions)
            price_str = '|'.join(f'{s}={p:.2f}' for s, p in prices.items())
            f.write(f'{timestamp},{step},{portfolio_value:.2f},{pnl:.2f},'
                    f'{pos_str},{trades_total},{trades_this_step},{price_str}\n')

    def dashboard(self, step, portfolio_value, initial_capital, positions, pair_list,
                  trades_total, prices, pnl):
        """Print a compact terminal dashboard."""
        ret_pct = (portfolio_value - initial_capital) / initial_capital * 100
        now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

        print(f'\n{"="*60}')
        print(f'  PAPER TRADING DASHBOARD  |  {now}')
        print(f'{"="*60}')
        print(f'  Step:           {step}')
        print(f'  Portfolio:      ${portfolio_value:>12,.2f}  ({ret_pct:+.2f}%)')
        print(f'  Step PnL:       ${pnl:>12,.2f}')
        print(f'  Total Trades:   {trades_total}')

        print(f'\n  {"Pair":<12s} {"Position":>10s}')
        print(f'  {"-"*12} {"-"*10}')
        for pair, pos in zip(pair_list, positions):
            direction = 'LONG' if pos > 0.01 else ('SHORT' if pos < -0.01 else 'FLAT')
            print(f'  {pair:<12s} {pos:>+10.4f}  ({direction})')

        print(f'\n  {"Symbol":<8s} {"Price":>12s}')
        print(f'  {"-"*8} {"-"*12}')
        for sym, price in prices.items():
            print(f'  {sym:<8s} ${price:>11,.2f}')
        print(f'{"="*60}')


# ---------------------------------------------------------------------------
# TradingEngine: wraps model + env
# ---------------------------------------------------------------------------
class TradingEngine:
    """Runs the PPO model on live data using FinalPairTradingEnv."""

    def __init__(self, model, env_kwargs, vecnorm_path=None):
        self.model = model
        self.env_kwargs = env_kwargs
        self.vecnorm_path = vecnorm_path
        self.step_count = 0
        self.last_portfolio_value = env_kwargs.get('initial_capital', 100_000)
        self.trades_total = 0

    def step_on_data(self, merged_df):
        """Rebuild env from buffer data, walk to end, take one real action.

        Returns dict with step results.
        """
        # Wrap in VecNormalize if stats are available
        if self.vecnorm_path and os.path.exists(self.vecnorm_path):
            vec_env = DummyVecEnv([lambda: FinalPairTradingEnv(df_merged=merged_df, **self.env_kwargs)])
            vec_env = VecNormalize.load(self.vecnorm_path, vec_env)
            vec_env.training = False
            vec_env.norm_reward = False

            obs = vec_env.reset()
            raw_env = vec_env.venv.envs[0]

            # Walk env forward to the second-to-last point using zero actions
            max_walk = (len(raw_env.df) - raw_env.window_size - 1) // raw_env.step_size
            zero_action = np.zeros((1, raw_env.num_pairs), dtype=np.float32)
            for _ in range(max(0, max_walk - 1)):
                obs, _, done_arr, info = vec_env.step(zero_action)
                if done_arr[0]:
                    break

            # Take the real action at the latest point
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, done_arr, info = vec_env.step(action)

            pnl = raw_env.portfolio_value - self.last_portfolio_value
            self.last_portfolio_value = raw_env.portfolio_value
            self.trades_total = raw_env.trades_count
            self.step_count += 1

            return {
                'portfolio_value': raw_env.portfolio_value,
                'pnl': pnl,
                'positions': raw_env.positions.copy(),
                'trades_total': raw_env.trades_count,
                'trades_this_step': info[0].get('trades_count', 0),
                'reward': reward[0],
            }
        else:
            # Fallback: no VecNormalize
            env = FinalPairTradingEnv(df_merged=merged_df, **self.env_kwargs)
            obs, _ = env.reset()

            max_walk = (len(env.df) - env.window_size - 1) // env.step_size
            zero_action = np.zeros(env.num_pairs, dtype=np.float32)
            for _ in range(max(0, max_walk - 1)):
                obs, _, done, truncated, _ = env.step(zero_action)
                if done or truncated:
                    break

            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)

            pnl = env.portfolio_value - self.last_portfolio_value
            self.last_portfolio_value = env.portfolio_value
            self.trades_total = env.trades_count
            self.step_count += 1

            return {
                'portfolio_value': env.portfolio_value,
                'pnl': pnl,
                'positions': env.positions.copy(),
                'trades_total': env.trades_count,
                'trades_this_step': info.get('trades_count', 0),
                'reward': reward,
            }

    def save_state(self):
        return {
            'step_count': self.step_count,
            'last_portfolio_value': self.last_portfolio_value,
            'trades_total': self.trades_total,
        }

    def load_state(self, state_dict):
        self.step_count = state_dict.get('step_count', 0)
        self.last_portfolio_value = state_dict.get('last_portfolio_value', 100_000)
        self.trades_total = state_dict.get('trades_total', 0)


# ---------------------------------------------------------------------------
# Model training / loading
# ---------------------------------------------------------------------------
def train_model(merged_df=None):
    """Train PPO on last 300 days of historical data with VecNormalize."""
    if merged_df is None:
        print('Loading historical data for training...')
        merged_df = create_merged_df()

    # Use last ~300 days (432k rows)
    n_rows = min(300 * 1440, len(merged_df))
    train_df = merged_df.tail(n_rows).copy().reset_index(drop=True)
    print(f'  Training on {len(train_df)} rows ({n_rows/1440:.0f} days)')

    train_kwargs = dict(ENV_KWARGS)
    train_kwargs['step_size'] = 60  # hourly steps for training
    train_kwargs['max_episode_steps'] = 500

    def make_env():
        return FinalPairTradingEnv(df_merged=train_df, **train_kwargs)

    vec_env = DummyVecEnv([make_env])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = PPO(
        "MlpPolicy", vec_env, learning_rate=1e-4, n_steps=2048,
        batch_size=64, gamma=0.999, ent_coef=0.005, verbose=0,
        policy_kwargs=dict(net_arch=[128, 128]),
    )
    print(f'  Training PPO ({TRAIN_TIMESTEPS} steps)...')
    model.learn(total_timesteps=TRAIN_TIMESTEPS)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_path = os.path.join(RESULTS_DIR, 'paper_trade_model')
    model.save(model_path)
    vec_env.save(VECNORM_FILE)
    print(f'  Model saved to {model_path}.zip')
    print(f'  VecNormalize stats saved to {VECNORM_FILE}')
    return model


def load_model(path):
    """Load a pre-trained PPO model."""
    print(f'Loading model from {path}...')
    model = PPO.load(path)
    return model


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------
def save_state(engine, buffer):
    """Save full state to JSON for resumption."""
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    state = {
        'engine': engine.save_state(),
        'buffer': buffer.save_state(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, default=str)
    print(f'  State saved to {STATE_FILE}')


def load_state(engine, buffer):
    """Restore state from JSON."""
    if not os.path.exists(STATE_FILE):
        print('  No saved state found.')
        return False
    with open(STATE_FILE) as f:
        state = json.load(f)
    engine.load_state(state['engine'])
    buffer.load_state(state['buffer'])
    print(f'  Resumed from {state["timestamp"]}  (step {engine.step_count})')
    return True


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run_paper_trading(model, resume=False):
    """Main paper trading loop."""
    feed = PriceFeed()
    buffer = DataBuffer()
    logger = PaperTradeLogger()

    # Use VecNormalize stats if available
    vecnorm_path = VECNORM_FILE if os.path.exists(VECNORM_FILE) else None
    engine = TradingEngine(model, ENV_KWARGS, vecnorm_path=vecnorm_path)

    if resume:
        load_state(engine, buffer)

    # Initial data fetch
    print('\nFetching initial price data...')
    initial_data = feed.fetch_recent(limit=BUFFER_SIZE)
    if not initial_data:
        print('ERROR: Could not fetch initial data. Check API connectivity.')
        return
    buffer.update(initial_data)
    print(f'  Buffer loaded: {buffer.rows_available()} rows per symbol')

    if buffer.rows_available() < 180:
        print('ERROR: Not enough data in buffer (need >= 180 rows)')
        return

    # Track minutes since last env step
    minutes_since_step = STEP_INTERVAL_MIN  # trigger first step immediately

    print(f'\nStarting paper trading (stepping every {STEP_INTERVAL_MIN} min, Ctrl+C to stop)...')

    while not _shutdown:
        # Fetch latest data
        new_data = feed.fetch_recent(limit=5)
        if new_data:
            buffer.update(new_data)

        minutes_since_step += 1

        if minutes_since_step >= STEP_INTERVAL_MIN:
            minutes_since_step = 0

            merged_df = buffer.get_merged_df()
            if merged_df is None or len(merged_df) < 180:
                print('  [Warn] Not enough merged data, skipping step')
                time.sleep(POLL_INTERVAL_SEC)
                continue

            # Run one step
            result = engine.step_on_data(merged_df)

            # Get current prices
            prices = {}
            for sym in SYMBOLS:
                buf = buffer.buffers.get(sym)
                if buf is not None and len(buf) > 0:
                    prices[sym] = float(buf['close'].iloc[-1])

            # Log
            now = datetime.now(timezone.utc).isoformat()
            logger.log(
                timestamp=now,
                step=engine.step_count,
                portfolio_value=result['portfolio_value'],
                pnl=result['pnl'],
                positions=result['positions'],
                trades_total=result['trades_total'],
                trades_this_step=result['trades_this_step'],
                prices=prices,
            )

            # Dashboard
            logger.dashboard(
                step=engine.step_count,
                portfolio_value=result['portfolio_value'],
                initial_capital=ENV_KWARGS['initial_capital'],
                positions=result['positions'],
                pair_list=PAIR_LIST,
                trades_total=result['trades_total'],
                prices=prices,
                pnl=result['pnl'],
            )

            # Save state every step
            save_state(engine, buffer)

        # Wait for next poll
        time.sleep(POLL_INTERVAL_SEC)

    # Final save on shutdown
    save_state(engine, buffer)
    print('\nPaper trading stopped. State saved.')
    print(f'  Total steps: {engine.step_count}')
    print(f'  Final value: ${engine.last_portfolio_value:,.2f}')
    print(f'  Log file:    {LOG_FILE}')


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Paper trade with PPO model')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to pre-trained model .zip file')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from saved state')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.model:
        model = load_model(args.model)
    else:
        model = train_model()

    run_paper_trading(model, resume=args.resume)


if __name__ == '__main__':
    main()
