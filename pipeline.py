"""
Stock Analytics Engine - Training & Evaluation Pipeline
Author: ModelTrainingAgent

This module implements the StockDataset, the training loop with early stopping,
the learning rate scheduler, scale inversion, and out-of-sample MAPE calculation.
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import TemporalLSTM

# Configuration
BASE_DIR = r"C:\Users\G KUBER\.gemini\antigravity\scratch\stock_analytics_engine"
DATA_DIR = os.path.join(BASE_DIR, "data")
SCALERS_DIR = os.path.join(BASE_DIR, "scalers")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pt")

ASSETS = ["AAPL", "MSFT", "GOOGL", "AMZN", "XOM", "JPM", "GE"]


class StockDataset(Dataset):
    def __init__(self, X, y):
        """
        PyTorch Dataset for stock sequence data.
        
        Parameters:
        -----------
        X : np.ndarray
            Features sequence of shape (num_samples, seq_len, num_features)
        y : np.ndarray
            Target array of shape (num_samples, 1)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_model(model, train_loader, val_loader, epochs=30, lr=0.001, device="cpu", patience=5):
    """
    Trains the TemporalLSTM model on the combined dataset with early stopping.
    
    Parameters:
    -----------
    model : nn.Module
        The TemporalLSTM model instance
    train_loader : DataLoader
        DataLoader for training set
    val_loader : DataLoader
        DataLoader for validation set
    epochs : int
        Max number of training epochs
    lr : float
        Initial learning rate
    device : str or torch.device
        Hardware device for training
    patience : int
        Patience for early stopping based on validation loss
        
    Returns:
    --------
    nn.Module
        The trained model loaded with the best epoch's weights.
    """
    model = model.to(device)
    # Using Huber Loss as it is robust to outliers
    criterion = nn.HuberLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-5
    )

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    print("\nStarting model training...")
    for epoch in range(epochs):
        # Training Phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
            
        train_loss /= len(train_loader.dataset)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                
        val_loss /= len(val_loader.dataset)

        # Learning rate scheduling
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {current_lr:.6f}")

        # Check early stopping conditions
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered. Best Val Loss: {best_val_loss:.6f}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loaded best model state from validation loss.")

    return model


def evaluate_model(model, device="cpu"):
    """
    Evaluates the trained model on the test dataset split for each asset.
    Performs target scale inversion and calculates out-of-sample MAPE.
    
    Parameters:
    -----------
    model : nn.Module
        The trained model instance
    device : str or torch.device
        Hardware device for evaluation
        
    Returns:
    --------
    dict
        Dictionary mapping asset names to their test MAPE values.
    """
    model.eval()
    model.to(device)
    
    asset_mapes = {}
    
    print("\n=========================================")
    print("        OUT-OF-SAMPLE EVALUATION         ")
    print("=========================================\n")
    
    for asset in ASSETS:
        # Load asset specific test data
        X_test_path = os.path.join(DATA_DIR, f"{asset}_X_test.npy")
        y_test_path = os.path.join(DATA_DIR, f"{asset}_y_test.npy")
        
        if not os.path.exists(X_test_path) or not os.path.exists(y_test_path):
            raise FileNotFoundError(f"Test data for asset {asset} not found.")
            
        X_test = np.load(X_test_path)
        y_test = np.load(y_test_path)
        
        # Load asset specific target scaler
        scaler_path = os.path.join(SCALERS_DIR, f"{asset}_scaler_target.pkl")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Target scaler for asset {asset} not found.")
            
        with open(scaler_path, 'rb') as f:
            scaler_target = pickle.load(f)
            
        # Convert to Tensor and predict
        X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        with torch.no_grad():
            preds_scaled = model(X_tensor).cpu().numpy()
            
        # Inverse transform to original price scale
        preds_unscaled = scaler_target.inverse_transform(preds_scaled)
        y_unscaled = scaler_target.inverse_transform(y_test)
        
        # Compute MAPE
        # MAPE = mean(abs((actual - predicted) / actual)) * 100
        absolute_percentage_errors = np.abs((y_unscaled - preds_unscaled) / y_unscaled) * 100
        mape = np.mean(absolute_percentage_errors)
        
        asset_mapes[asset] = mape
        print(f"Asset: {asset:<6} | Test MAPE: {mape:.4f}%")
        
    # Calculate average MAPE
    avg_mape = np.mean(list(asset_mapes.values()))
    print("-" * 41)
    print(f"Average Out-of-Sample MAPE: {avg_mape:.4f}%")
    
    return asset_mapes


def main():
    # Setup directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load combined dataset splits
    X_train_path = os.path.join(DATA_DIR, "X_train.npy")
    y_train_path = os.path.join(DATA_DIR, "y_train.npy")
    X_val_path = os.path.join(DATA_DIR, "X_val.npy")
    y_val_path = os.path.join(DATA_DIR, "y_val.npy")
    
    if not all(os.path.exists(p) for p in [X_train_path, y_train_path, X_val_path, y_val_path]):
        raise FileNotFoundError("Combined dataset files not found. Make sure data_ingestion.py has run successfully.")
        
    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)
    X_val = np.load(X_val_path)
    y_val = np.load(y_val_path)
    
    print(f"Loaded Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Loaded Val:   X={X_val.shape}, y={y_val.shape}")
    
    # Create datasets and dataloaders
    train_dataset = StockDataset(X_train, y_train)
    val_dataset = StockDataset(X_val, y_val)
    
    # Using larger batch size to speed up CPU training
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
    
    # Instantiate Model
    # input_size = X_train.shape[2] (should be 8)
    input_size = X_train.shape[2]
    model = TemporalLSTM(input_size=input_size, hidden_size=64, num_layers=2, dropout=0.2)
    
    # Train
    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=30,
        lr=0.001,
        device=device,
        patience=5
    )
    
    # Save best model checkpoint
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nSaved best model checkpoint to {MODEL_PATH}")
    
    # Evaluate model
    asset_mapes = evaluate_model(model, device=device)
    
    # Verify MAPE constraint
    avg_mape = np.mean(list(asset_mapes.values()))
    if avg_mape < 2.0:
        print(f"\nSUCCESS: Average out-of-sample MAPE is {avg_mape:.4f}%, which is strictly under 2.0%!")
    else:
        print(f"\nFAILURE: Average out-of-sample MAPE is {avg_mape:.4f}%, which is NOT under 2.0%!")
        raise ValueError(f"MAPE requirement not met: {avg_mape:.4f}% >= 2.0%")


if __name__ == "__main__":
    main()
