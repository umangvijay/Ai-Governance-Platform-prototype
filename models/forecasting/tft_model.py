"""
Temporal Fusion Transformer (TFT) for Multi-Horizon Time Series Forecasting

This module implements a production-ready TFT model for forecasting citizen service demand
across multiple regions and service types with uncertainty quantification.
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TFTForecaster(pl.LightningModule):
    """
    Temporal Fusion Transformer for multi-horizon forecasting with interpretability.
    
    Features:
    - Multi-horizon probabilistic forecasting
    - Attention-based interpretability
    - Handles multiple time series simultaneously
    - Quantile predictions for uncertainty estimation
    """
    
    def __init__(
        self,
        hidden_size: int = 160,
        lstm_layers: int = 2,
        attention_head_size: int = 4,
        dropout: float = 0.1,
        learning_rate: float = 0.001,
        max_encoder_length: int = 90,
        max_prediction_length: int = 30,
        quantiles: List[float] = [0.1, 0.5, 0.9],
        static_categoricals: Optional[List[str]] = None,
        static_reals: Optional[List[str]] = None,
        time_varying_known_categoricals: Optional[List[str]] = None,
        time_varying_known_reals: Optional[List[str]] = None,
        time_varying_unknown_categoricals: Optional[List[str]] = None,
        time_varying_unknown_reals: Optional[List[str]] = None,
        target: str = "demand",
        **kwargs
    ):
        """
        Initialize TFT model.
        
        Args:
            hidden_size: Hidden layer size
            lstm_layers: Number of LSTM layers
            attention_head_size: Number of attention heads
            dropout: Dropout rate
            learning_rate: Learning rate
            max_encoder_length: Maximum lookback period
            max_prediction_length: Forecast horizon
            quantiles: Quantiles for probabilistic forecasting
            static_categoricals: Static categorical features (e.g., ward_id)
            static_reals: Static real-valued features (e.g., population)
            time_varying_known_categoricals: Known future categorical features
            time_varying_known_reals: Known future real features (e.g., holidays)
            time_varying_unknown_categoricals: Unknown future categorical features
            time_varying_unknown_reals: Unknown future real features (e.g., demand)
            target: Target variable name
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.attention_head_size = attention_head_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.max_encoder_length = max_encoder_length
        self.max_prediction_length = max_prediction_length
        self.quantiles = quantiles
        self.target = target
        
        # Feature definitions
        self.static_categoricals = static_categoricals or ["ward_id", "service_type"]
        self.static_reals = static_reals or ["population_density", "socioeconomic_index"]
        self.time_varying_known_categoricals = time_varying_known_categoricals or [
            "hour_of_day", "day_of_week", "month", "is_holiday", "is_weekend"
        ]
        self.time_varying_known_reals = time_varying_known_reals or [
            "temperature", "rainfall", "public_event_flag"
        ]
        self.time_varying_unknown_categoricals = time_varying_unknown_categoricals or []
        self.time_varying_unknown_reals = time_varying_unknown_reals or [
            "demand", "resource_availability", "response_time"
        ]
        
        self.model = None
        
    def create_dataset(
        self,
        data: pd.DataFrame,
        training: bool = True
    ) -> TimeSeriesDataSet:
        """
        Create TimeSeriesDataSet for training or inference.
        
        Args:
            data: Input dataframe with time series data
            training: Whether this is for training
            
        Returns:
            TimeSeriesDataSet object
        """
        dataset = TimeSeriesDataSet(
            data,
            time_idx="time_idx",
            target=self.target,
            group_ids=["ward_id", "service_type"],
            min_encoder_length=self.max_encoder_length // 2,
            max_encoder_length=self.max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=self.max_prediction_length,
            static_categoricals=self.static_categoricals,
            static_reals=self.static_reals,
            time_varying_known_categoricals=self.time_varying_known_categoricals,
            time_varying_known_reals=self.time_varying_known_reals,
            time_varying_unknown_categoricals=self.time_varying_unknown_categoricals,
            time_varying_unknown_reals=self.time_varying_unknown_reals,
            target_normalizer=GroupNormalizer(
                groups=["ward_id", "service_type"],
                transformation="softplus"
            ),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True
        )
        
        return dataset
    
    def build_model(self, training_dataset: TimeSeriesDataSet) -> TemporalFusionTransformer:
        """
        Build TFT model from dataset.
        
        Args:
            training_dataset: Training dataset
            
        Returns:
            TFT model
        """
        model = TemporalFusionTransformer.from_dataset(
            training_dataset,
            learning_rate=self.learning_rate,
            hidden_size=self.hidden_size,
            attention_head_size=self.attention_head_size,
            dropout=self.dropout,
            hidden_continuous_size=self.hidden_size // 4,
            output_size=len(self.quantiles),
            loss=QuantileLoss(quantiles=self.quantiles),
            lstm_layers=self.lstm_layers,
            reduce_on_plateau_patience=4,
            log_interval=10,
            log_val_interval=1
        )
        
        return model
    
    def forward(self, x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        return self.model(x)
    
    def training_step(self, batch: Tuple, batch_idx: int) -> torch.Tensor:
        """Training step."""
        x, y = batch
        y_hat = self(x)
        loss = self.model.loss(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch: Tuple, batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x, y = batch
        y_hat = self(x)
        loss = self.model.loss(y_hat, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer."""
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
    
    def predict(
        self,
        data: pd.DataFrame,
        return_index: bool = True,
        return_decoder_lengths: bool = False,
        mode: str = "prediction"
    ) -> Dict[str, Any]:
        """
        Generate predictions with uncertainty quantification.
        
        Args:
            data: Input data
            return_index: Whether to return time index
            return_decoder_lengths: Whether to return decoder lengths
            mode: Prediction mode
            
        Returns:
            Dictionary with predictions and metadata
        """
        self.eval()
        
        # Create dataset
        dataset = self.create_dataset(data, training=False)
        
        # Generate predictions
        with torch.no_grad():
            predictions = self.model.predict(
                dataset,
                mode=mode,
                return_index=return_index,
                return_decoder_lengths=return_decoder_lengths
            )
        
        # Extract quantile predictions
        quantile_predictions = {}
        for i, q in enumerate(self.quantiles):
            quantile_predictions[f"q{int(q*100)}"] = predictions[:, :, i].numpy()
        
        # Calculate point forecast (median)
        point_forecast = quantile_predictions["q50"]
        
        # Calculate prediction intervals
        lower_bound = quantile_predictions["q10"]
        upper_bound = quantile_predictions["q90"]
        
        result = {
            "point_forecast": point_forecast,
            "quantile_predictions": quantile_predictions,
            "prediction_intervals": {
                "lower": lower_bound,
                "upper": upper_bound,
                "coverage": 0.8  # 80% prediction interval
            },
            "metadata": {
                "model": "TFT",
                "horizon": self.max_prediction_length,
                "quantiles": self.quantiles
            }
        }
        
        if return_index:
            result["time_index"] = dataset.get_parameters()["time_idx"]
        
        return result
    
    def interpret_predictions(
        self,
        data: pd.DataFrame,
        idx: int = 0
    ) -> Dict[str, np.ndarray]:
        """
        Interpret model predictions using attention weights.
        
        Args:
            data: Input data
            idx: Index of prediction to interpret
            
        Returns:
            Dictionary with interpretation results
        """
        self.eval()
        
        dataset = self.create_dataset(data, training=False)
        
        with torch.no_grad():
            interpretation = self.model.interpret_output(
                dataset[idx:idx+1],
                reduction="sum"
            )
        
        return {
            "attention_weights": interpretation["attention"].numpy(),
            "variable_importance": interpretation["static_variables"].numpy(),
            "encoder_variables": interpretation["encoder_variables"].numpy(),
            "decoder_variables": interpretation["decoder_variables"].numpy()
        }
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate forecasting metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        # Calculate coverage for prediction intervals
        if hasattr(self, 'last_prediction_intervals'):
            lower = self.last_prediction_intervals['lower']
            upper = self.last_prediction_intervals['upper']
            coverage = np.mean((y_true >= lower) & (y_true <= upper))
        else:
            coverage = None
        
        metrics = {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "r2": float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        }
        
        if coverage is not None:
            metrics["coverage"] = float(coverage)
        
        return metrics
    
    def save_model(self, path: Path):
        """Save model to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save PyTorch Lightning checkpoint
        checkpoint_path = path / "model.ckpt"
        self.trainer.save_checkpoint(checkpoint_path)
        
        # Save model configuration
        config_path = path / "config.yaml"
        import yaml
        with open(config_path, 'w') as f:
            yaml.dump(self.hparams, f)
        
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load_model(cls, path: Path) -> "TFTForecaster":
        """Load model from disk."""
        path = Path(path)
        checkpoint_path = path / "model.ckpt"
        
        model = cls.load_from_checkpoint(checkpoint_path)
        logger.info(f"Model loaded from {path}")
        
        return model


class TFTTrainer:
    """
    Trainer class for TFT model with best practices.
    """
    
    def __init__(
        self,
        max_epochs: int = 100,
        gpus: int = 1,
        gradient_clip_val: float = 0.1,
        early_stopping_patience: int = 10,
        checkpoint_dir: str = "./checkpoints"
    ):
        """
        Initialize trainer.
        
        Args:
            max_epochs: Maximum training epochs
            gpus: Number of GPUs to use
            gradient_clip_val: Gradient clipping value
            early_stopping_patience: Early stopping patience
            checkpoint_dir: Directory for checkpoints
        """
        self.max_epochs = max_epochs
        self.gpus = gpus
        self.gradient_clip_val = gradient_clip_val
        self.early_stopping_patience = early_stopping_patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train(
        self,
        model: TFTForecaster,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: torch.utils.data.DataLoader
    ) -> TFTForecaster:
        """
        Train TFT model.
        
        Args:
            model: TFT model
            train_dataloader: Training dataloader
            val_dataloader: Validation dataloader
            
        Returns:
            Trained model
        """
        from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
        from pytorch_lightning.loggers import TensorBoardLogger
        
        # Callbacks
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            patience=self.early_stopping_patience,
            mode="min"
        )
        
        checkpoint_callback = ModelCheckpoint(
            dirpath=self.checkpoint_dir,
            filename="tft-{epoch:02d}-{val_loss:.2f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3
        )
        
        # Logger
        logger = TensorBoardLogger("tb_logs", name="tft_model")
        
        # Trainer
        trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            gpus=self.gpus,
            gradient_clip_val=self.gradient_clip_val,
            callbacks=[early_stop_callback, checkpoint_callback],
            logger=logger,
            accelerator="auto"
        )
        
        # Train
        trainer.fit(model, train_dataloader, val_dataloader)
        
        # Load best model
        best_model_path = checkpoint_callback.best_model_path
        model = TFTForecaster.load_from_checkpoint(best_model_path)
        
        logger.info(f"Training completed. Best model: {best_model_path}")
        
        return model


def create_sample_data(num_samples: int = 10000) -> pd.DataFrame:
    """
    Create sample data for testing.
    
    Args:
        num_samples: Number of samples
        
    Returns:
        Sample dataframe
    """
    np.random.seed(42)
    
    data = {
        "time_idx": np.repeat(np.arange(365), num_samples // 365),
        "ward_id": np.random.choice([f"ward_{i}" for i in range(10)], num_samples),
        "service_type": np.random.choice(["health", "infrastructure", "safety"], num_samples),
        "demand": np.random.poisson(50, num_samples),
        "population_density": np.random.uniform(100, 10000, num_samples),
        "socioeconomic_index": np.random.uniform(0, 1, num_samples),
        "hour_of_day": np.random.randint(0, 24, num_samples),
        "day_of_week": np.random.randint(0, 7, num_samples),
        "month": np.random.randint(1, 13, num_samples),
        "is_holiday": np.random.choice([0, 1], num_samples, p=[0.9, 0.1]),
        "is_weekend": np.random.choice([0, 1], num_samples, p=[0.7, 0.3]),
        "temperature": np.random.uniform(15, 40, num_samples),
        "rainfall": np.random.exponential(5, num_samples),
        "public_event_flag": np.random.choice([0, 1], num_samples, p=[0.95, 0.05]),
        "resource_availability": np.random.uniform(0.5, 1.0, num_samples),
        "response_time": np.random.gamma(2, 15, num_samples)
    }
    
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Example usage
    print("Creating sample data...")
    data = create_sample_data()
    
    print("Initializing TFT model...")
    model = TFTForecaster(
        hidden_size=160,
        lstm_layers=2,
        attention_head_size=4,
        dropout=0.1,
        learning_rate=0.001,
        max_encoder_length=90,
        max_prediction_length=30
    )
    
    print("Creating dataset...")
    dataset = model.create_dataset(data, training=True)
    
    print("Building model...")
    model.model = model.build_model(dataset)
    
    print("TFT model initialized successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
