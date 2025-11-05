"""
N-BEATS (Neural Basis Expansion Analysis for Time Series) Model

Production-ready implementation for interpretable time series forecasting
with trend and seasonality decomposition.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class NBeatsBlock(nn.Module):
    """
    Single N-BEATS block with basis expansion.
    """
    
    def __init__(
        self,
        input_size: int,
        theta_size: int,
        basis_function: nn.Module,
        num_layers: int = 4,
        layer_size: int = 512,
        dropout: float = 0.0
    ):
        """
        Initialize N-BEATS block.
        
        Args:
            input_size: Input sequence length
            theta_size: Size of theta parameter
            basis_function: Basis function for expansion
            num_layers: Number of FC layers
            layer_size: Size of FC layers
            dropout: Dropout rate
        """
        super().__init__()
        
        self.input_size = input_size
        self.theta_size = theta_size
        self.basis_function = basis_function
        
        # Fully connected layers
        layers = []
        for i in range(num_layers):
            if i == 0:
                layers.append(nn.Linear(input_size, layer_size))
            else:
                layers.append(nn.Linear(layer_size, layer_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        self.fc_stack = nn.Sequential(*layers)
        
        # Theta layers for backcast and forecast
        self.theta_b = nn.Linear(layer_size, theta_size)
        self.theta_f = nn.Linear(layer_size, theta_size)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, input_size]
            
        Returns:
            backcast, forecast tensors
        """
        # Pass through FC stack
        h = self.fc_stack(x)
        
        # Generate theta parameters
        theta_b = self.theta_b(h)
        theta_f = self.theta_f(h)
        
        # Apply basis functions
        backcast = self.basis_function(theta_b, is_forecast=False)
        forecast = self.basis_function(theta_f, is_forecast=True)
        
        return backcast, forecast


class GenericBasis(nn.Module):
    """
    Generic basis function (learnable).
    """
    
    def __init__(self, backcast_size: int, forecast_size: int, theta_size: int):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.theta_size = theta_size
        
        self.backcast_fc = nn.Linear(theta_size, backcast_size)
        self.forecast_fc = nn.Linear(theta_size, forecast_size)
    
    def forward(self, theta: torch.Tensor, is_forecast: bool = True) -> torch.Tensor:
        if is_forecast:
            return self.forecast_fc(theta)
        else:
            return self.backcast_fc(theta)


class TrendBasis(nn.Module):
    """
    Trend basis function (polynomial).
    """
    
    def __init__(
        self,
        backcast_size: int,
        forecast_size: int,
        polynomial_degree: int = 3
    ):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.polynomial_degree = polynomial_degree
        
        # Create time vectors
        backcast_time = torch.linspace(0, 1, backcast_size)
        forecast_time = torch.linspace(0, 1, forecast_size)
        
        # Create polynomial basis
        self.register_buffer(
            'backcast_basis',
            torch.stack([backcast_time ** i for i in range(polynomial_degree + 1)], dim=1)
        )
        self.register_buffer(
            'forecast_basis',
            torch.stack([forecast_time ** i for i in range(polynomial_degree + 1)], dim=1)
        )
    
    def forward(self, theta: torch.Tensor, is_forecast: bool = True) -> torch.Tensor:
        if is_forecast:
            return torch.matmul(self.forecast_basis, theta.unsqueeze(-1)).squeeze(-1)
        else:
            return torch.matmul(self.backcast_basis, theta.unsqueeze(-1)).squeeze(-1)


class SeasonalityBasis(nn.Module):
    """
    Seasonality basis function (Fourier series).
    """
    
    def __init__(
        self,
        backcast_size: int,
        forecast_size: int,
        num_harmonics: int = 10
    ):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.num_harmonics = num_harmonics
        
        # Create time vectors
        backcast_time = 2 * np.pi * torch.linspace(0, 1, backcast_size)
        forecast_time = 2 * np.pi * torch.linspace(0, 1, forecast_size)
        
        # Create Fourier basis
        backcast_basis = []
        forecast_basis = []
        
        for i in range(1, num_harmonics + 1):
            backcast_basis.extend([
                torch.cos(i * backcast_time),
                torch.sin(i * backcast_time)
            ])
            forecast_basis.extend([
                torch.cos(i * forecast_time),
                torch.sin(i * forecast_time)
            ])
        
        self.register_buffer('backcast_basis', torch.stack(backcast_basis, dim=1))
        self.register_buffer('forecast_basis', torch.stack(forecast_basis, dim=1))
    
    def forward(self, theta: torch.Tensor, is_forecast: bool = True) -> torch.Tensor:
        if is_forecast:
            return torch.matmul(self.forecast_basis, theta.unsqueeze(-1)).squeeze(-1)
        else:
            return torch.matmul(self.backcast_basis, theta.unsqueeze(-1)).squeeze(-1)


class NBeatsStack(nn.Module):
    """
    Stack of N-BEATS blocks.
    """
    
    def __init__(
        self,
        num_blocks: int,
        input_size: int,
        forecast_size: int,
        theta_size: int,
        basis_function_type: str = "generic",
        num_layers: int = 4,
        layer_size: int = 512,
        dropout: float = 0.0,
        **basis_kwargs
    ):
        """
        Initialize N-BEATS stack.
        
        Args:
            num_blocks: Number of blocks in stack
            input_size: Input sequence length
            forecast_size: Forecast horizon
            theta_size: Size of theta parameter
            basis_function_type: Type of basis function (generic, trend, seasonality)
            num_layers: Number of FC layers per block
            layer_size: Size of FC layers
            dropout: Dropout rate
            **basis_kwargs: Additional arguments for basis function
        """
        super().__init__()
        
        self.num_blocks = num_blocks
        self.input_size = input_size
        self.forecast_size = forecast_size
        
        # Create basis function
        if basis_function_type == "generic":
            basis_function = GenericBasis(input_size, forecast_size, theta_size)
        elif basis_function_type == "trend":
            basis_function = TrendBasis(
                input_size,
                forecast_size,
                polynomial_degree=basis_kwargs.get("polynomial_degree", 3)
            )
        elif basis_function_type == "seasonality":
            basis_function = SeasonalityBasis(
                input_size,
                forecast_size,
                num_harmonics=basis_kwargs.get("num_harmonics", 10)
            )
        else:
            raise ValueError(f"Unknown basis function type: {basis_function_type}")
        
        # Create blocks
        self.blocks = nn.ModuleList([
            NBeatsBlock(
                input_size=input_size,
                theta_size=theta_size,
                basis_function=basis_function,
                num_layers=num_layers,
                layer_size=layer_size,
                dropout=dropout
            )
            for _ in range(num_blocks)
        ])
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through stack.
        
        Args:
            x: Input tensor [batch_size, input_size]
            
        Returns:
            residuals, forecast
        """
        residuals = x
        forecast = torch.zeros(x.size(0), self.forecast_size, device=x.device)
        
        for block in self.blocks:
            backcast, block_forecast = block(residuals)
            residuals = residuals - backcast
            forecast = forecast + block_forecast
        
        return residuals, forecast


class NBeatsModel(nn.Module):
    """
    Complete N-BEATS model with multiple stacks.
    """
    
    def __init__(
        self,
        input_size: int = 90,
        forecast_size: int = 30,
        num_stacks: int = 30,
        num_blocks_per_stack: int = 1,
        num_layers: int = 4,
        layer_size: int = 512,
        expansion_coefficient_dim: int = 5,
        trend_polynomial_degree: int = 3,
        num_harmonics: int = 10,
        dropout: float = 0.0
    ):
        """
        Initialize N-BEATS model.
        
        Args:
            input_size: Lookback window size
            forecast_size: Forecast horizon
            num_stacks: Number of stacks
            num_blocks_per_stack: Number of blocks per stack
            num_layers: Number of FC layers per block
            layer_size: Size of FC layers
            expansion_coefficient_dim: Dimension for expansion coefficients
            trend_polynomial_degree: Degree of trend polynomial
            num_harmonics: Number of Fourier harmonics for seasonality
            dropout: Dropout rate
        """
        super().__init__()
        
        self.input_size = input_size
        self.forecast_size = forecast_size
        
        # Create stacks
        self.stacks = nn.ModuleList()
        
        # Trend stack
        self.stacks.append(
            NBeatsStack(
                num_blocks=num_blocks_per_stack,
                input_size=input_size,
                forecast_size=forecast_size,
                theta_size=trend_polynomial_degree + 1,
                basis_function_type="trend",
                num_layers=num_layers,
                layer_size=layer_size,
                dropout=dropout,
                polynomial_degree=trend_polynomial_degree
            )
        )
        
        # Seasonality stack
        self.stacks.append(
            NBeatsStack(
                num_blocks=num_blocks_per_stack,
                input_size=input_size,
                forecast_size=forecast_size,
                theta_size=2 * num_harmonics,
                basis_function_type="seasonality",
                num_layers=num_layers,
                layer_size=layer_size,
                dropout=dropout,
                num_harmonics=num_harmonics
            )
        )
        
        # Generic stacks
        for _ in range(num_stacks - 2):
            self.stacks.append(
                NBeatsStack(
                    num_blocks=num_blocks_per_stack,
                    input_size=input_size,
                    forecast_size=forecast_size,
                    theta_size=expansion_coefficient_dim,
                    basis_function_type="generic",
                    num_layers=num_layers,
                    layer_size=layer_size,
                    dropout=dropout
                )
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, input_size]
            
        Returns:
            Forecast tensor [batch_size, forecast_size]
        """
        residuals = x
        forecast = torch.zeros(x.size(0), self.forecast_size, device=x.device)
        
        for stack in self.stacks:
            residuals, stack_forecast = stack(residuals)
            forecast = forecast + stack_forecast
        
        return forecast


class NBeatsForecaster:
    """
    High-level forecaster class with training and inference utilities.
    """
    
    def __init__(
        self,
        input_size: int = 90,
        forecast_size: int = 30,
        num_stacks: int = 30,
        num_blocks_per_stack: int = 1,
        num_layers: int = 4,
        layer_size: int = 512,
        expansion_coefficient_dim: int = 5,
        trend_polynomial_degree: int = 3,
        num_harmonics: int = 10,
        dropout: float = 0.0,
        learning_rate: float = 0.001,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """Initialize forecaster."""
        self.model = NBeatsModel(
            input_size=input_size,
            forecast_size=forecast_size,
            num_stacks=num_stacks,
            num_blocks_per_stack=num_blocks_per_stack,
            num_layers=num_layers,
            layer_size=layer_size,
            expansion_coefficient_dim=expansion_coefficient_dim,
            trend_polynomial_degree=trend_polynomial_degree,
            num_harmonics=num_harmonics,
            dropout=dropout
        )
        
        self.device = device
        self.model.to(device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        self.input_size = input_size
        self.forecast_size = forecast_size
    
    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(batch_x)
            loss = self.criterion(predictions, batch_y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(
        self,
        val_loader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """Evaluate model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                
                total_loss += loss.item()
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())
        
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # Calculate metrics
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        mape = np.mean(np.abs((predictions - targets) / (targets + 1e-8))) * 100
        
        return {
            "loss": total_loss / len(val_loader),
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape)
        }
    
    def predict(
        self,
        x: np.ndarray
    ) -> np.ndarray:
        """Generate predictions."""
        self.model.eval()
        
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(self.device)
            predictions = self.model(x_tensor)
            return predictions.cpu().numpy()
    
    def save_model(self, path: Path):
        """Save model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'input_size': self.input_size,
                'forecast_size': self.forecast_size
            }
        }, path / "nbeats_model.pt")
        
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: Path):
        """Load model."""
        checkpoint = torch.load(path / "nbeats_model.pt", map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        logger.info(f"Model loaded from {path}")


if __name__ == "__main__":
    # Example usage
    print("Initializing N-BEATS model...")
    forecaster = NBeatsForecaster(
        input_size=90,
        forecast_size=30,
        num_stacks=30,
        num_blocks_per_stack=1,
        num_layers=4,
        layer_size=512
    )
    
    print(f"Model parameters: {sum(p.numel() for p in forecaster.model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(32, 90)
    y = forecaster.model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("N-BEATS model initialized successfully!")
