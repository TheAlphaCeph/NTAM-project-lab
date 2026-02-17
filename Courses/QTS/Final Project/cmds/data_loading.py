# Import libraries
import os
import time
import itertools
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.simplefilter("ignore")

# Resolve data directory relative to this file's location
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_MODULE_DIR)
_DATA_DIR = os.path.join(_PROJECT_DIR, "data")

# List of file names (expanded with SOL, DOGE, AVAX, MATIC)
files = ["btcusd", "ethusd", "xrpusd", "ltcusd", "ftmusd",
         "solusd", "dogeusd", "avaxusd", "maticusd"]

# Define the start and end timestamps (in milliseconds)
start_ts = 1656633600000  # 1st July 2022
end_ts = 1688169600000  # 1st July 2023


def download_crypto_data(symbols=None, start_ts_sec=None, end_ts_sec=None):
    """
    Download minute-level OHLCV data from CryptoCompare histominute API.

    Parameters
    ----------
    symbols : list of str, optional
        Crypto symbols to download (e.g., ['SOL', 'DOGE']).
        Defaults to the new assets not in the original dataset.
    start_ts_sec : int, optional
        Start timestamp in seconds. Defaults to 1 Jul 2022.
    end_ts_sec : int, optional
        End timestamp in seconds. Defaults to 1 Jul 2023.
    """
    import requests

    if symbols is None:
        symbols = ['SOL', 'DOGE', 'AVAX', 'MATIC']

    if start_ts_sec is None:
        start_ts_sec = 1656633600  # 1 Jul 2022
    if end_ts_sec is None:
        end_ts_sec = 1688169600  # 1 Jul 2023

    os.makedirs(_DATA_DIR, exist_ok=True)

    for symbol in symbols:
        print(f"Downloading {symbol}/USD minute data...")
        all_rows = []
        current_ts = end_ts_sec

        while current_ts > start_ts_sec:
            url = (
                f"https://min-api.cryptocompare.com/data/v2/histominute"
                f"?fsym={symbol}&tsym=USD&limit=2000&toTs={current_ts}"
            )
            try:
                resp = requests.get(url, timeout=30)
                data = resp.json()
            except Exception as e:
                print(f"  Error fetching {symbol} at ts={current_ts}: {e}")
                time.sleep(2)
                continue

            if data.get('Response') != 'Success' or 'Data' not in data:
                print(f"  API error for {symbol}: {data.get('Message', 'Unknown')}")
                break

            rows = data['Data'].get('Data', [])
            if not rows:
                break

            all_rows.extend(rows)

            # Move to the earliest timestamp we received
            earliest = min(r['time'] for r in rows)
            if earliest >= current_ts:
                break
            current_ts = earliest - 1

            # Be polite to the free API
            time.sleep(0.3)

        if not all_rows:
            print(f"  No data downloaded for {symbol}")
            continue

        df = pd.DataFrame(all_rows)
        df = df.drop_duplicates(subset='time')
        df = df.sort_values('time')

        # Filter to date range
        df = df[(df['time'] >= start_ts_sec) & (df['time'] <= end_ts_sec)]

        # Convert to milliseconds timestamp and rename columns to match existing format
        df['time'] = df['time'] * 1000
        df = df.rename(columns={
            'open': 'open', 'high': 'high', 'low': 'low',
            'close': 'close', 'volumeto': 'volume'
        })
        df = df[['time', 'open', 'high', 'low', 'close', 'volume']]

        filename = f"{symbol.lower()}usd.csv"
        filepath = os.path.join(_DATA_DIR, filename)
        df.to_csv(filepath, index=False)
        print(f"  Saved {len(df)} rows to {filepath}")

    print("Download complete!")


def create_preprocessed_data():
    # Loop through each file to process
    for file in files:
        raw_path = os.path.join(_DATA_DIR, f"{file}.csv")
        if not os.path.exists(raw_path):
            print(f"Skipping {file} -- raw CSV not found at {raw_path}")
            continue

        # Read the CSV file
        df = pd.read_csv(raw_path)

        # Convert the 'time' column from milliseconds to datetime
        df["time"] = pd.to_datetime(df["time"], unit="ms")

        # Sort the DataFrame by time
        df = df.sort_values(by="time")

        # Filter the DataFrame to include only data within the desired period
        df = df[(df["time"] >= pd.to_datetime(start_ts, unit="ms")) &
                (df["time"] <= pd.to_datetime(end_ts, unit="ms"))]

        # Set the datetime as the index
        df.set_index("time", inplace=True)

        # Create a complete minute-wise date range for the period
        all_minutes = pd.date_range(start=df.index.min(), end=df.index.max(), freq="T")

        # Reindex the DataFrame so that every minute is represented
        df_full = df.reindex(all_minutes)

        # Forward-fill price columns ('open', 'high', 'low', 'close')
        price_cols = ['open', 'high', 'low', 'close']
        df_full[price_cols] = df_full[price_cols].ffill()

        # Fill missing volume values with 0
        df_full["volume"] = df_full["volume"].fillna(0)

        # Reset index to have 'time' as a column
        df_full.reset_index(inplace=True)
        df_full.rename(columns={"index": "time"}, inplace=True)

        # Save the preprocessed DataFrame to a new CSV file
        output_filename = os.path.join(_DATA_DIR, f"{file}_preprocessed.csv")
        df_full.to_csv(output_filename, index=False)
        print(f"Preprocessed data saved to {output_filename}")

    print("All files have been processed and preprocessed!")

def verify_rows():
    row_counts = {}

    for file in files:
        path = os.path.join(_DATA_DIR, f"{file}_preprocessed.csv")
        if not os.path.exists(path):
            print(f"Skipping {file} -- preprocessed CSV not found")
            continue
        # Read the filtered CSV file
        filtered_df = pd.read_csv(path)

        # Get number of rows
        row_counts[file] = len(filtered_df)

    # Print row counts
    for file, count in row_counts.items():
        print(f"Filtered {file}_preprocessed.csv has {count} rows")

def create_merged_df():
    # Dictionary to store DataFrames
    dfs = {}
    available_files = []

    # Read each CSV file and store in dictionary
    for file in files:
        path = os.path.join(_DATA_DIR, f"{file}_preprocessed.csv")
        if not os.path.exists(path):
            continue

        df = pd.read_csv(path)

        # Extract the crypto prefix (e.g., "btc" from "btcusd")
        prefix = file.replace("usd", "")

        # Create renaming dictionary
        rename_dict = {
            "open": f"open_{prefix}",
            "close": f"close_{prefix}",
            "high": f"high_{prefix}",
            "low": f"low_{prefix}",
            "volume": f"volume_{prefix}"
        }

        # Rename columns
        df.rename(columns=rename_dict, inplace=True)

        # Store in dictionary
        dfs[file] = df
        available_files.append(file)

    if not available_files:
        raise FileNotFoundError("No preprocessed CSV files found in data directory")

    # Merge DataFrames on 'time' using an outer join
    merged_df = dfs[available_files[0]]  # Start with the first DataFrame
    for file in available_files[1:]:  # Merge remaining DataFrames
        merged_df = pd.merge(merged_df, dfs[file], on="time", how="outer")

    # 4. Convert 'time' to datetime
    merged_df["time"] = pd.to_datetime(merged_df["time"])

    # Sort by 'time' and reset the index
    merged_df.sort_values(by="time", inplace=True)
    merged_df.reset_index(drop=True, inplace=True)

    return merged_df

def get_correlation_matrix(merged_df):
    # Define the columns of interest -- dynamically detect available close columns
    price_cols = [c for c in merged_df.columns if c.startswith("close_")]

    # Compute correlation matrix
    corr_matrix = merged_df[price_cols].corr()

    print("Correlation matrix among closing prices:")
    return corr_matrix

def create_heat_map(corr_matrix):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm_r",  # Lighter colors
        vmin=-1, vmax=1,
        linewidths=0.5,  # Adds subtle gridlines
        cbar=True,
        center=0,
        annot_kws={"size": 10},  # Adjust annotation size for clarity
        fmt=".2f"  # Limits decimal places for readability
    )

    plt.gca().set_facecolor("white")
    plt.title("Correlation Heatmap of Closing Prices", fontsize=14)
    plt.show()

def create_plots(merged_df):
    # Define pairs of cryptos for plotting
    pairs = [
        ("btc", "eth"),
        ("btc", "ltc"),
        ("btc", "xrp"),
        ("eth", "ltc"),
        ("eth", "ftm")
    ]

    # Loop through each pair and create a dual y-axis plot
    for base, quote in pairs:
        fig, ax1 = plt.subplots(figsize=(10, 6))

        # Primary Y-Axis (Left)
        ax1.set_xlabel("Time")
        ax1.set_ylabel(f"{base.upper()} Price", color="blue")
        ax1.plot(merged_df["time"], merged_df[f"close_{base}"], label=f"{base.upper()}", color="blue")
        ax1.tick_params(axis="y", labelcolor="blue")

        # Secondary Y-Axis (Right)
        ax2 = ax1.twinx()
        ax2.set_ylabel(f"{quote.upper()} Price", color="brown")
        ax2.plot(merged_df["time"], merged_df[f"close_{quote}"], label=f"{quote.upper()}", color="brown")
        ax2.tick_params(axis="y", labelcolor="brown")

        # Title and Labels
        plt.title(f"{base.upper()} and {quote.upper()} Prices")

        # Legend
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")

        # Show plot
        plt.show()


# ============================================================
# Cointegration Testing & Pair Selection
# ============================================================

def test_cointegration(series_a, series_b):
    """
    Test cointegration between two price series using the Engle-Granger test.

    Parameters
    ----------
    series_a : pd.Series or np.ndarray
        First price series (log prices recommended).
    series_b : pd.Series or np.ndarray
        Second price series.

    Returns
    -------
    dict with keys:
        'coint_stat': float -- test statistic
        'p_value': float -- p-value (< 0.05 means cointegrated)
        'critical_values': dict -- 1%, 5%, 10% critical values
    """
    from statsmodels.tsa.stattools import coint

    stat, pvalue, crit = coint(series_a, series_b)

    return {
        'coint_stat': stat,
        'p_value': pvalue,
        'critical_values': {'1%': crit[0], '5%': crit[1], '10%': crit[2]}
    }


def compute_half_life(spread):
    """
    Compute the half-life of mean reversion for a spread using the OU model.

    Fits: delta_spread = alpha + beta * spread_lag + epsilon
    Half-life = -ln(2) / beta

    Parameters
    ----------
    spread : pd.Series or np.ndarray
        The spread time series.

    Returns
    -------
    half_life : float
        Half-life in number of periods. Returns np.inf if no mean reversion.
    """
    spread = np.asarray(spread, dtype=float)
    spread = spread[np.isfinite(spread)]

    if len(spread) < 10:
        return np.inf

    lag = spread[:-1]
    delta = np.diff(spread)

    # OLS: delta = alpha + beta * lag
    X = np.column_stack([np.ones(len(lag)), lag])
    try:
        beta = np.linalg.lstsq(X, delta, rcond=None)[0][1]
    except np.linalg.LinAlgError:
        return np.inf

    if beta >= 0:
        return np.inf

    half_life = -np.log(2) / beta
    return float(half_life)


def select_best_pairs(merged_df, max_pairs=8, max_half_life=500, p_value_threshold=0.05):
    """
    Select best cointegrated pairs from the merged DataFrame.

    Tests all C(n,2) combinations of available assets, filters by
    cointegration p-value and half-life, then ranks by p-value.

    Parameters
    ----------
    merged_df : pd.DataFrame
        Merged price DataFrame with close_xxx columns.
    max_pairs : int
        Maximum number of pairs to return.
    max_half_life : float
        Maximum acceptable half-life in minutes.
    p_value_threshold : float
        Maximum p-value for cointegration test.

    Returns
    -------
    selected_pairs : list of dict
        Each dict has: 'pair' (str), 'p_value', 'half_life', 'coint_stat'
    """
    # Discover available assets
    close_cols = [c for c in merged_df.columns if c.startswith("close_")]
    assets = [c.replace("close_", "") for c in close_cols]

    results = []

    for a, b in itertools.combinations(assets, 2):
        col_a = f"close_{a}"
        col_b = f"close_{b}"

        # Use log prices for cointegration test
        series_a = np.log(merged_df[col_a].dropna())
        series_b = np.log(merged_df[col_b].dropna())

        # Align indices
        common_idx = series_a.index.intersection(series_b.index)
        if len(common_idx) < 1000:
            continue

        series_a = series_a.loc[common_idx]
        series_b = series_b.loc[common_idx]

        try:
            coint_result = test_cointegration(series_a.values, series_b.values)
        except Exception:
            continue

        if coint_result['p_value'] > p_value_threshold:
            continue

        # Compute spread and half-life
        spread = series_a.values - series_b.values
        hl = compute_half_life(spread)

        if hl > max_half_life or hl <= 0:
            continue

        results.append({
            'pair': f"{a}-{b}",
            'p_value': coint_result['p_value'],
            'half_life': hl,
            'coint_stat': coint_result['coint_stat'],
        })

    # Sort by p-value (most significant first)
    results.sort(key=lambda x: x['p_value'])

    selected = results[:max_pairs]

    if selected:
        print(f"\nSelected {len(selected)} cointegrated pairs:")
        for r in selected:
            print(f"  {r['pair']:12s}  p={r['p_value']:.4f}  HL={r['half_life']:.0f} mins")
    else:
        print("No cointegrated pairs found with given thresholds.")

    return selected
