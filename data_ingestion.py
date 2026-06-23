"""
Stock Analytics Engine - Data Ingestion Pipeline
Author: DataIngestionAgent

This module handles downloading historical stock data, engineering features and targets,
performing asset-specific MinMaxScaler transformations to avoid data leakage, and
generating sequences for training PyTorch LSTMs.
"""

import os
import pickle
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

# Constants and Configuration
BASE_DIR = r"C:\Users\G KUBER\.gemini\antigravity\scratch\stock_analytics_engine"
DATA_DIR = os.path.join(BASE_DIR, "data")
SCALERS_DIR = os.path.join(BASE_DIR, "scalers")

ASSETS = ["AAPL", "MSFT", "GOOGL", "AMZN", "XOM", "JPM", "GE"]
START_DATE = "2001-01-01"
END_DATE = "2026-01-01"
SEQ_LENGTH = 50

FEATURE_COLS = ['Open', 'High', 'Low', 'Close', 'Volume', 'EMA_10', 'EMA_20', 'EMA_50']
TARGET_COL = ['Target_High']


def download_stock_data(ticker, start, end):
    """
    Downloads historical stock data using yfinance and extracts key price/volume metrics.
    Automatically handles flattening of multi-level columns if returned by yfinance.
    
    Parameters:
    -----------
    ticker : str
        Stock symbol (e.g. 'AAPL')
    start : str
        Start date in 'YYYY-MM-DD' format
    end : str
        End date in 'YYYY-MM-DD' format
        
    Returns:
    --------
    pd.DataFrame
        DataFrame containing columns: ['Open', 'High', 'Low', 'Close', 'Volume']
    """
    print(f"Downloading historical data for {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end)
    
    if df.empty:
        raise ValueError(f"Downloaded DataFrame is empty for ticker: {ticker}")
        
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    # Ensure required columns are selected
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    return df


def engineer_features_and_target(df):
    """
    Calculates moving averages and future target variables.
    - Features: 10, 20, 50-day EMAs of the 'Close' price.
    - Target: 'Target_High' represents the maximum 'High' price over the next 5 trading days.
    - Automatically cleanses NaN values resulting from moving window calculations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw stock data DataFrame
        
    Returns:
    --------
    pd.DataFrame
        Engineered DataFrame with features and target columns, without NaNs.
    """
    df = df.copy()
    
    # Feature engineering: EMAs
    df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    # Target engineering: Max High over next 5 trading days
    # The shift(-5) gets future high, and rolling(5) max finds the max of the next 5 days
    df['Target_High'] = df['High'].shift(-5).rolling(window=5).max()
    
    # Cleanly drop NaNs resulting from EMA (50 days lookback) and Target (9 days lookahead/window)
    df = df.dropna()
    return df


def split_and_scale_asset(df, asset_name, scalers_dir):
    """
    Scales the features and target variables independently using MinMaxScaler.
    MinMaxScaler is fitted ONLY on the first 80% (training split) of chronological data 
    to prevent data leakage. The fitted scalers are saved using pickle.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with engineered features and target
    asset_name : str
        Stock ticker name for saving scalers
    scalers_dir : str
        Path to output directory for saving scalers
        
    Returns:
    --------
    features_scaled : np.ndarray
        Scaled features of shape (N, num_features)
    target_scaled : np.ndarray
        Scaled target of shape (N, 1)
    train_end : int
        Chronological index marking end of the training set (80%)
    val_end : int
        Chronological index marking end of the validation set (90%)
    """
    n_samples = len(df)
    train_end = int(0.8 * n_samples)
    val_end = int(0.9 * n_samples)
    
    features = df[FEATURE_COLS].values
    target = df[TARGET_COL].values
    
    # Extract training portions for fitting
    features_train = features[:train_end]
    target_train = target[:train_end]
    
    # Instantiate independent scalers
    scaler_features = MinMaxScaler()
    scaler_target = MinMaxScaler()
    
    # Fit only on training data
    scaler_features.fit(features_train)
    scaler_target.fit(target_train)
    
    # Save scalers to disk
    os.makedirs(scalers_dir, exist_ok=True)
    with open(os.path.join(scalers_dir, f"{asset_name}_scaler_features.pkl"), 'wb') as f:
        pickle.dump(scaler_features, f)
    with open(os.path.join(scalers_dir, f"{asset_name}_scaler_target.pkl"), 'wb') as f:
        pickle.dump(scaler_target, f)
        
    # Scale the full datasets
    features_scaled = scaler_features.transform(features)
    target_scaled = scaler_target.transform(target)
    
    return features_scaled, target_scaled, train_end, val_end


def create_sequences(features, target, seq_length=50):
    """
    Transforms sequential time-series data into rolling windows for PyTorch LSTM models.
    
    Parameters:
    -----------
    features : np.ndarray
        Feature array of shape (N, num_features)
    target : np.ndarray
        Target array of shape (N, 1)
    seq_length : int
        Rolling window length (default: 50)
        
    Returns:
    --------
    X : np.ndarray
        Features shaped as (num_samples, seq_length, num_features)
    y : np.ndarray
        Targets shaped as (num_samples, 1)
    """
    X = []
    y = []
    for i in range(len(features) - seq_length + 1):
        X.append(features[i : i + seq_length])
        # Predict target corresponding to the final day of the sequence
        y.append(target[i + seq_length - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def create_asset_sequences(features_scaled, target_scaled, train_end, val_end, seq_length=50):
    """
    Converts scaled stock data into sequences, respecting train/val/test boundaries
    without losing boundary days by using a historical overlap window.
    
    Parameters:
    -----------
    features_scaled : np.ndarray
    target_scaled : np.ndarray
    train_end : int
    val_end : int
    seq_length : int
    
    Returns:
    --------
    X_train, y_train, X_val, y_val, X_test, y_test as np.ndarrays
    """
    # Train sequences: indices [0 : train_end]
    X_train, y_train = create_sequences(
        features_scaled[:train_end], 
        target_scaled[:train_end], 
        seq_length
    )
    
    # Validation sequences: features require a history window, but targets are strictly validation
    X_val, y_val = create_sequences(
        features_scaled[train_end - seq_length + 1 : val_end],
        target_scaled[train_end - seq_length + 1 : val_end],
        seq_length
    )
    
    # Testing sequences: features require a history window, but targets are strictly testing
    X_test, y_test = create_sequences(
        features_scaled[val_end - seq_length + 1 :],
        target_scaled[val_end - seq_length + 1 :],
        seq_length
    )
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_data(asset=None, split='train'):
    """
    Loads preprocessed numpy arrays for model training and validation.
    
    Parameters:
    -----------
    asset : str or None
        Ticker symbol (e.g. 'AAPL') to load asset-specific data.
        If None, loads combined dataset containing all assets.
    split : str
        Dataset split: 'train', 'val', or 'test'.
        
    Returns:
    --------
    X : np.ndarray
        Input features sequence of shape (num_samples, seq_length, num_features)
    y : np.ndarray
        Prediction target of shape (num_samples, 1)
    """
    if split not in ['train', 'val', 'test']:
        raise ValueError(f"Invalid split '{split}'. Select from: 'train', 'val', 'test'.")
        
    if asset is None:
        X_path = os.path.join(DATA_DIR, f"X_{split}.npy")
        y_path = os.path.join(DATA_DIR, f"y_{split}.npy")
    else:
        X_path = os.path.join(DATA_DIR, f"{asset}_X_{split}.npy")
        y_path = os.path.join(DATA_DIR, f"{asset}_y_{split}.npy")
        
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        raise FileNotFoundError(
            f"Processed data files not found at: {X_path} or {y_path}. "
            "Please execute data_ingestion.py directly to download and generate data."
        )
        
    return np.load(X_path), np.load(y_path)


def main():
    """
    Runs the main data pipeline:
    1. Downloads 25 years of yfinance data for specified tickers.
    2. Performs feature and target engineering.
    3. Handles train/val/test splitting.
    4. Computes independent Scaling per asset.
    5. Saves fitted scalers to scalers/.
    6. Formulates PyTorch rolling sequence shapes.
    7. Saves outputs as .npy files (both per-asset and combined).
    """
    print("=========================================")
    print(" STOCK ANALYTICS ENGINE - DATA INGESTION ")
    print("=========================================\n")
    
    # Initialize directory paths
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(SCALERS_DIR, exist_ok=True)
    
    # Containers to collect splits across all assets for the combined arrays
    all_X_train, all_y_train = [], []
    all_X_val, all_y_val = [], []
    all_X_test, all_y_test = [], []
    
    for asset in ASSETS:
        try:
            print(f"\n--- Processing Asset: {asset} ---")
            df_raw = download_stock_data(asset, START_DATE, END_DATE)
            print(f"  Raw data downloaded: {df_raw.shape[0]} rows")
            
            df_eng = engineer_features_and_target(df_raw)
            print(f"  After EMA calculations & Target lookahead: {df_eng.shape[0]} rows")
            
            feat_scaled, targ_scaled, train_end, val_end = split_and_scale_asset(
                df_eng, asset, SCALERS_DIR
            )
            print(f"  Independent MinMaxScaler applied. Scalers saved for {asset}.")
            
            X_tr, y_tr, X_va, y_va, X_te, y_te = create_asset_sequences(
                feat_scaled, targ_scaled, train_end, val_end, SEQ_LENGTH
            )
            
            print("  Generated Sequences Shapes:")
            print(f"    Train: X={X_tr.shape}, y={y_tr.shape}")
            print(f"    Val:   X={X_va.shape}, y={y_va.shape}")
            print(f"    Test:  X={X_te.shape}, y={y_te.shape}")
            
            # Save individual asset files
            np.save(os.path.join(DATA_DIR, f"{asset}_X_train.npy"), X_tr)
            np.save(os.path.join(DATA_DIR, f"{asset}_y_train.npy"), y_tr)
            np.save(os.path.join(DATA_DIR, f"{asset}_X_val.npy"), X_va)
            np.save(os.path.join(DATA_DIR, f"{asset}_y_val.npy"), y_va)
            np.save(os.path.join(DATA_DIR, f"{asset}_X_test.npy"), X_te)
            np.save(os.path.join(DATA_DIR, f"{asset}_y_test.npy"), y_te)
            
            # Save for combined dataset
            all_X_train.append(X_tr)
            all_y_train.append(y_tr)
            all_X_val.append(X_va)
            all_y_val.append(y_va)
            all_X_test.append(X_te)
            all_y_test.append(y_te)
            
        except Exception as e:
            print(f"CRITICAL ERROR processing ticker '{asset}': {e}")
            raise e
            
    # Combine and save cross-asset datasets
    print("\n--- Generating Combined Datasets ---")
    
    X_train_comb = np.concatenate(all_X_train, axis=0)
    y_train_comb = np.concatenate(all_y_train, axis=0)
    X_val_comb = np.concatenate(all_X_val, axis=0)
    y_val_comb = np.concatenate(all_y_val, axis=0)
    X_test_comb = np.concatenate(all_X_test, axis=0)
    y_test_comb = np.concatenate(all_y_test, axis=0)
    
    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train_comb)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train_comb)
    np.save(os.path.join(DATA_DIR, "X_val.npy"), X_val_comb)
    np.save(os.path.join(DATA_DIR, "y_val.npy"), y_val_comb)
    np.save(os.path.join(DATA_DIR, "X_test.npy"), X_test_comb)
    np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test_comb)
    
    print("Combined Dataset Shapes:")
    print(f"  Train: X={X_train_comb.shape}, y={y_train_comb.shape}")
    print(f"  Val:   X={X_val_comb.shape}, y={y_val_comb.shape}")
    print(f"  Test:  X={X_test_comb.shape}, y={y_test_comb.shape}")
    print("\nData pipeline completed successfully!")


if __name__ == "__main__":
    main()
