"""
Stock Analytics Engine - Model Architecture
Author: ModelTrainingAgent

This module defines the TemporalLSTM PyTorch model for sequence prediction.
It incorporates a residual skip connection from the input sequence's last High price
to stabilize target prediction and avoid extrapolation errors when prices rise.
"""

import torch
import torch.nn as nn

class TemporalLSTM(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_layers=2, dropout=0.2):
        """
        Temporal LSTM architecture with a residual skip connection for stock price forecasting.
        
        Parameters:
        -----------
        input_size : int
            Number of features in the input sequence.
        hidden_size : int
            Dimension of the hidden state.
        num_layers : int
            Number of stacked LSTM layers.
        dropout : float
            Dropout probability for LSTM and post-LSTM dropout layers.
        """
        super(TemporalLSTM, self).__init__()
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # LayerNorm applied to the hidden state dimension
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Dropout layer to prevent overfitting
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected projection layer to map the final step's hidden state to the residual target value
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """
        Forward pass.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
        --------
        torch.Tensor
            Prediction tensor of shape (batch_size, 1)
        """
        # Baseline anchor: use the last step's High price (index 1 of features)
        # shape: (batch_size, 1)
        baseline = x[:, -1, 1].unsqueeze(1)
        
        # LSTM forward pass
        # out shape: (batch_size, seq_len, hidden_size)
        out, _ = self.lstm(x)
        
        # Apply LayerNorm on the hidden dimension (last dimension)
        out = self.layer_norm(out)
        
        # Extract the hidden state of the final time step
        # out_last shape: (batch_size, hidden_size)
        out_last = out[:, -1, :]
        
        # Apply dropout
        out_last = self.dropout(out_last)
        
        # Project to target residual prediction
        residual = self.fc(out_last)
        
        # Final output is the baseline + predicted residual
        preds = baseline + residual
        return preds
