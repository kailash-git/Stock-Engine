"""
Stock Analytics Engine - Main Orchestration Pipeline
Author: OrchestrationAgent

This script ties together the Stock Analytics Engine components:
1. Data Ingestion: Downloads yfinance data, engineers features, splits, and scales.
2. Model Training: Trains the TemporalLSTM neural network on the combined asset dataset.
3. Model Evaluation: Computes out-of-sample MAPE across all 7 assets.
4. Validation Assertion: Asserts average test MAPE is strictly below 2.0%.
5. Market Simulation: Runs day-by-day discrete event backtests on the test sets.
6. Unified Reporting: Outputs a complete final summary of predictions and performance.
"""

import os
import sys
import numpy as np
import torch

# Ensure script directory is on PATH
BASE_DIR = r"C:\Users\G KUBER\.gemini\antigravity\scratch\stock_analytics_engine"
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

import data_ingestion
import pipeline
import backtest
from model import TemporalLSTM

def main():
    print("=============================================================")
    print("         STOCK ANALYTICS ENGINE - PIPELINE ORCHESTRATOR      ")
    print("=============================================================\n")

    # 1. Check if preprocessed data exists
    data_files = ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy", "X_test.npy", "y_test.npy"]
    data_exists = all(os.path.exists(os.path.join(data_ingestion.DATA_DIR, f)) for f in data_files)
    
    # Also verify asset-specific files
    for asset in data_ingestion.ASSETS:
        if not os.path.exists(os.path.join(data_ingestion.DATA_DIR, f"{asset}_X_test.npy")):
            data_exists = False
            break

    if not data_exists:
        print("[ORCHESTRATOR] Preprocessed data files missing or incomplete. Triggering Data Ingestion...")
        data_ingestion.main()
    else:
        print("[ORCHESTRATOR] Preprocessed data files located successfully.")

    # 2. Check if trained model weights exist
    if not os.path.exists(pipeline.MODEL_PATH):
        print("[ORCHESTRATOR] Trained model weights missing at models/model.pt. Triggering Model Training...")
        pipeline.main()
    else:
        print(f"[ORCHESTRATOR] Pre-trained model found at {pipeline.MODEL_PATH}.")

    # 3. Load the trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ORCHESTRATOR] Initializing model on device: {device}")
    
    model = TemporalLSTM(input_size=8, hidden_size=64, num_layers=2, dropout=0.2)
    try:
        model.load_state_dict(torch.load(pipeline.MODEL_PATH, map_location=device))
    except Exception as e:
        print(f"[ORCHESTRATOR] Error loading model checkpoint: {e}")
        print("Re-running training pipeline...")
        pipeline.main()
        model.load_state_dict(torch.load(pipeline.MODEL_PATH, map_location=device))

    model.to(device)
    model.eval()

    # 4. Run out-of-sample evaluation
    print("\n[ORCHESTRATOR] Evaluating model on the out-of-sample test splits...")
    asset_mapes = pipeline.evaluate_model(model, device=device)
    avg_mape = np.mean(list(asset_mapes.values()))
    
    # Assert MAPE is strictly under 2.0%
    print(f"\n[ORCHESTRATOR] Average Test MAPE: {avg_mape:.4f}%")
    assert avg_mape < 2.0, f"Validation failure: Average test MAPE is {avg_mape:.4f}%, which is NOT strictly under 2.0%!"
    print("[ORCHESTRATOR] SUCCESS: MAPE requirement validated (Average MAPE < 2.0%).")

    # 5. Run Backtesting on the out-of-sample test period
    print("\n[ORCHESTRATOR] Initiating backtesting simulator...")
    buy_threshold = 0.015  # Default 1.5% predicted high markup trigger
    backtest_results = backtest.run_backtest_all_assets(
        model=model, 
        device=device, 
        buy_threshold=buy_threshold
    )

    # 6. Print final unified summary report
    print("\n" + "="*116)
    print(f" {'STOCK ANALYTICS ENGINE - UNIFIED PERFORMANCE REPORT':^114}")
    print("="*116)
    print(f"{'Asset':<8} | {'Test MAPE':<10} | {'Cum. Return (%)':<15} | {'Ann. Return (%)':<15} | {'Ann. Vol (%)':<12} | {'Max DD (%)':<10} | {'Sharpe':<8} | {'Trades':<6}")
    print("-"*116)
    for asset in data_ingestion.ASSETS:
        mape = asset_mapes[asset]
        b_data = backtest_results[asset]
        m = b_data['metrics']
        print(f"{asset:<8} | {mape:8.4f}%  | {m['cumulative_return_pct']:15.2f} | {m['annualized_return_pct']:15.2f} | {m['annualized_volatility_pct']:12.2f} | {m['max_drawdown_pct']:10.2f} | {m['sharpe_ratio']:8.2f} | {b_data['num_trades']:<6}")
    print("="*116)
    
    # Calculate global average metrics for presentation
    mean_mape = np.mean(list(asset_mapes.values()))
    mean_cum_ret = np.mean([r['metrics']['cumulative_return_pct'] for r in backtest_results.values()])
    mean_ann_ret = np.mean([r['metrics']['annualized_return_pct'] for r in backtest_results.values()])
    mean_ann_vol = np.mean([r['metrics']['annualized_volatility_pct'] for r in backtest_results.values()])
    mean_max_dd = np.mean([r['metrics']['max_drawdown_pct'] for r in backtest_results.values()])
    mean_sharpe = np.mean([r['metrics']['sharpe_ratio'] for r in backtest_results.values()])
    
    print(f"{'AVERAGE':<8} | {mean_mape:8.4f}%  | {mean_cum_ret:15.2f} | {mean_ann_ret:15.2f} | {mean_ann_vol:12.2f} | {mean_max_dd:10.2f} | {mean_sharpe:8.2f} | -")
    print("="*116 + "\n")
    print("[ORCHESTRATOR] Complete process executed end-to-end successfully.")


if __name__ == "__main__":
    main()
