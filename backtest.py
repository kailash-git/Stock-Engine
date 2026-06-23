"""
Stock Analytics Engine - Discrete Event Market Simulator & Backtester
Author: BacktestAgent

This module implements:
1. MarketSimulator: Day-by-day simulator tracking cash, shares, and portfolio value.
2. Signal Generator: Alpha strategy using model's target high predictions vs close.
3. Performance Metrics: Cumulative Return, Annualized Return, Volatility, Max Drawdown, and Sharpe Ratio.
"""

import os
import pickle
import numpy as np
import torch
from model import TemporalLSTM

# Configuration
BASE_DIR = r"C:\Users\G KUBER\.gemini\antigravity\scratch\stock_analytics_engine"
DATA_DIR = os.path.join(BASE_DIR, "data")
SCALERS_DIR = os.path.join(BASE_DIR, "scalers")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pt")

ASSETS = ["AAPL", "MSFT", "GOOGL", "AMZN", "XOM", "JPM", "GE"]


class MarketSimulator:
    def __init__(self, initial_cash=100000.0, transaction_fee=0.0005):
        """
        Market simulator for backtesting.
        
        Parameters:
        -----------
        initial_cash : float
            Starting cash in the account.
        transaction_fee : float
            Transaction friction fee per trade (default is 0.05% or 0.0005).
        """
        self.initial_cash = initial_cash
        self.transaction_fee = transaction_fee
        self.reset()

    def reset(self):
        self.cash = self.initial_cash
        self.shares = 0.0
        self.portfolio_values = []
        self.transaction_history = []
        self.position_held = False

    def run(self, close_prices, predicted_highs, buy_threshold=0.015):
        """
        Runs the simulation day-by-day through the test set.
        
        Parameters:
        -----------
        close_prices : np.ndarray
            1D array of actual Close prices for each day.
        predicted_highs : np.ndarray
            1D array of predicted Target_High prices for each day.
        buy_threshold : float
            Markup threshold to trigger a buy (e.g. 0.015 for 1.5%).
        """
        self.reset()
        n_days = len(close_prices)

        for t in range(n_days):
            close = close_prices[t]
            pred_high = predicted_highs[t]

            # Signal: Buy/Hold Long if predicted Target_High > Close * (1 + buy_threshold)
            # Sell/Hold Cash otherwise
            trigger_price = close * (1.0 + buy_threshold)

            if pred_high > trigger_price:
                # Buy signal
                if not self.position_held:
                    # Execute Buy: spends all cash to buy shares, applying friction fee
                    shares_to_buy = self.cash * (1.0 - self.transaction_fee) / close
                    self.shares = shares_to_buy
                    self.cash = 0.0
                    self.position_held = True
                    self.transaction_history.append({
                        'day': t,
                        'type': 'BUY',
                        'price': close,
                        'shares': shares_to_buy,
                        'cash_after': self.cash
                    })
            else:
                # Sell signal
                if self.position_held:
                    # Execute Sell: sells all shares, applying friction fee
                    shares_sold = self.shares
                    cash_from_sell = shares_sold * close * (1.0 - self.transaction_fee)
                    self.cash = cash_from_sell
                    self.shares = 0.0
                    self.position_held = False
                    self.transaction_history.append({
                        'day': t,
                        'type': 'SELL',
                        'price': close,
                        'shares': shares_sold,
                        'cash_after': self.cash
                    })

            # Track daily portfolio value at end of day t
            portfolio_value = self.cash + (self.shares * close)
            self.portfolio_values.append(portfolio_value)

        return np.array(self.portfolio_values)


def calculate_metrics(portfolio_values, initial_cash=100000.0):
    """
    Computes cumulative return, annualized return, annualized volatility, max drawdown, and Sharpe ratio.
    """
    portfolio_values = np.array(portfolio_values)
    final_value = portfolio_values[-1]
    n_days = len(portfolio_values)

    # Cumulative Return (%)
    cumulative_return = (final_value / initial_cash - 1.0) * 100.0

    # Annualized Return (%) assuming 252 trading days per year
    if n_days > 0:
        annualized_return = ((final_value / initial_cash) ** (252.0 / n_days) - 1.0) * 100.0
    else:
        annualized_return = 0.0

    # Daily Returns
    daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]

    # Annualized Volatility (%)
    if len(daily_returns) > 1:
        daily_vol = np.std(daily_returns, ddof=1)
        annualized_volatility = daily_vol * np.sqrt(252.0) * 100.0
    else:
        daily_vol = 0.0
        annualized_volatility = 0.0

    # Max Drawdown (%)
    running_max = np.maximum.accumulate(portfolio_values)
    drawdowns = (running_max - portfolio_values) / running_max
    max_drawdown = np.max(drawdowns) * 100.0 if len(drawdowns) > 0 else 0.0

    # Annualized Sharpe Ratio (assuming 0% risk-free rate)
    if daily_vol > 0.0:
        sharpe_ratio = (np.mean(daily_returns) / daily_vol) * np.sqrt(252.0)
    else:
        sharpe_ratio = 0.0

    return {
        'cumulative_return_pct': cumulative_return,
        'annualized_return_pct': annualized_return,
        'annualized_volatility_pct': annualized_volatility,
        'max_drawdown_pct': max_drawdown,
        'sharpe_ratio': sharpe_ratio
    }


def run_backtest_all_assets(model=None, device="cpu", buy_threshold=0.015, initial_cash=100000.0, transaction_fee=0.0005):
    """
    Runs the backtest simulator for all 7 assets and returns the results.
    """
    if model is None:
        model = TemporalLSTM(input_size=8, hidden_size=64, num_layers=2, dropout=0.2)
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        else:
            raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATH}")

    model.to(device)
    model.eval()

    results = {}

    for asset in ASSETS:
        # Load test data
        X_test_path = os.path.join(DATA_DIR, f"{asset}_X_test.npy")
        y_test_path = os.path.join(DATA_DIR, f"{asset}_y_test.npy")

        if not os.path.exists(X_test_path) or not os.path.exists(y_test_path):
            raise FileNotFoundError(f"Test data files missing for {asset}")

        X_test = np.load(X_test_path)
        y_test = np.load(y_test_path)

        # Load scalers
        scaler_feat_path = os.path.join(SCALERS_DIR, f"{asset}_scaler_features.pkl")
        scaler_targ_path = os.path.join(SCALERS_DIR, f"{asset}_scaler_target.pkl")

        with open(scaler_feat_path, 'rb') as f:
            scaler_features = pickle.load(f)
        with open(scaler_targ_path, 'rb') as f:
            scaler_target = pickle.load(f)

        # Predict using model
        X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        with torch.no_grad():
            preds_scaled = model(X_tensor).cpu().numpy()

        preds_unscaled = scaler_target.inverse_transform(preds_scaled).flatten()

        # Extract actual Close prices from X_test last step (index 3)
        last_step_features = X_test[:, -1, :]
        last_step_unscaled = scaler_features.inverse_transform(last_step_features)
        close_prices = last_step_unscaled[:, 3]

        # Run MarketSimulator
        sim = MarketSimulator(initial_cash=initial_cash, transaction_fee=transaction_fee)
        portfolio_values = sim.run(close_prices, preds_unscaled, buy_threshold=buy_threshold)

        # Calculate metrics
        metrics = calculate_metrics(portfolio_values, initial_cash=initial_cash)
        num_buys = len([t for t in sim.transaction_history if t['type'] == 'BUY'])
        
        results[asset] = {
            'metrics': metrics,
            'num_trades': num_buys,
            'final_value': portfolio_values[-1]
        }

    # Print formatted summary table
    print("\n" + "="*95)
    header_str = f"STOCK ANALYTICS ENGINE - BACKTEST RESULTS (Buy Threshold: {buy_threshold*100:.1f}%)"
    print(f" {header_str:^93}")
    print("="*95)
    print(f"{'Asset':<8} | {'Cum. Return (%)':<15} | {'Ann. Return (%)':<15} | {'Ann. Vol (%)':<12} | {'Max DD (%)':<10} | {'Sharpe':<8} | {'Trades':<6}")
    print("-"*95)
    for asset, data in results.items():
        m = data['metrics']
        print(f"{asset:<8} | {m['cumulative_return_pct']:15.2f} | {m['annualized_return_pct']:15.2f} | {m['annualized_volatility_pct']:12.2f} | {m['max_drawdown_pct']:10.2f} | {m['sharpe_ratio']:8.2f} | {data['num_trades']:<6}")
    print("="*95 + "\n")

    return results


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running standalone backtest...")
    run_backtest_all_assets(device=device)
