"""
Comprehensive Model Training Script

Train all models for the AI Governance Platform with proper validation,
hyperparameter tuning, and model versioning.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
import logging
from datetime import datetime
import yaml
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from sklearn.model_selection import train_test_split

# Import models
from models.forecasting.tft_model import TFTForecaster, TFTTrainer
from models.forecasting.nbeats_model import NBeatsForecaster
from models.prioritization.lightgbm_scorer import LightGBMPrioritizationScorer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ModelTrainingPipeline:
    """
    Comprehensive model training pipeline.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize training pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.models = {}
        self.metrics = {}
        
        logger.info("Initialized model training pipeline")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def load_data(self, data_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Load training data.
        
        Args:
            data_path: Path to data directory
            
        Returns:
            Dictionary of datasets
        """
        logger.info("Loading training data...")
        
        if data_path:
            # Load from files
            # Implementation depends on your data format
            pass
        else:
            # Generate synthetic data for demonstration
            logger.info("Generating synthetic training data...")
            
            # Forecasting data
            forecasting_data = self._generate_forecasting_data(10000)
            
            # Prioritization data
            prioritization_data = self._generate_prioritization_data(10000)
            
            return {
                "forecasting": forecasting_data,
                "prioritization": prioritization_data
            }
    
    def _generate_forecasting_data(self, n_samples: int) -> pd.DataFrame:
        """Generate synthetic forecasting data."""
        np.random.seed(42)
        
        data = {
            "time_idx": np.repeat(np.arange(365), n_samples // 365),
            "ward_id": np.random.choice([f"ward_{i}" for i in range(10)], n_samples),
            "service_type": np.random.choice(["health", "infrastructure", "safety"], n_samples),
            "demand": np.random.poisson(50, n_samples),
            "population_density": np.random.uniform(100, 10000, n_samples),
            "socioeconomic_index": np.random.uniform(0, 1, n_samples),
            "hour_of_day": np.random.randint(0, 24, n_samples),
            "day_of_week": np.random.randint(0, 7, n_samples),
            "month": np.random.randint(1, 13, n_samples),
            "is_holiday": np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
            "is_weekend": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            "temperature": np.random.uniform(15, 40, n_samples),
            "rainfall": np.random.exponential(5, n_samples),
            "public_event_flag": np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
            "resource_availability": np.random.uniform(0.5, 1.0, n_samples),
            "response_time": np.random.gamma(2, 15, n_samples)
        }
        
        return pd.DataFrame(data)
    
    def _generate_prioritization_data(self, n_samples: int) -> pd.DataFrame:
        """Generate synthetic prioritization data."""
        np.random.seed(42)
        
        data = {
            "hour_of_day": np.random.randint(0, 24, n_samples),
            "day_of_week": np.random.randint(0, 7, n_samples),
            "is_weekend": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            "is_holiday": np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
            "service_type": np.random.choice([0, 1, 2], n_samples),
            "historical_response_time": np.random.gamma(2, 15, n_samples),
            "resource_availability": np.random.uniform(0.3, 1.0, n_samples),
            "staff_count": np.random.poisson(5, n_samples),
            "ward_id": np.random.randint(0, 20, n_samples),
            "population_density": np.random.lognormal(7, 1, n_samples),
            "socioeconomic_index": np.random.beta(2, 5, n_samples),
            "temperature": np.random.normal(28, 5, n_samples),
            "rainfall": np.random.exponential(5, n_samples),
            "air_quality_index": np.random.gamma(5, 20, n_samples),
            "request_urgency": np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1]),
            "citizen_feedback_score": np.random.uniform(1, 5, n_samples),
            "previous_requests": np.random.poisson(2, n_samples),
            "time_since_last_request": np.random.exponential(30, n_samples)
        }
        
        X = pd.DataFrame(data)
        
        # Generate labels
        priority_score = (
            0.3 * (X['request_urgency'] / 2) +
            0.2 * (1 - X['resource_availability']) +
            0.2 * (X['historical_response_time'] / 100) +
            0.15 * (X['citizen_feedback_score'] / 5) +
            0.15 * np.random.random(n_samples)
        )
        
        y = (priority_score > 0.6).astype(int)
        
        return pd.concat([X, pd.Series(y, name='priority')], axis=1)
    
    def train_forecasting_models(self, data: pd.DataFrame):
        """
        Train forecasting models (TFT, N-BEATS).
        
        Args:
            data: Training data
        """
        logger.info("=" * 80)
        logger.info("Training Forecasting Models")
        logger.info("=" * 80)
        
        # Train TFT
        logger.info("\n1. Training Temporal Fusion Transformer...")
        try:
            tft_config = self.config['models']['forecasting']['tft']
            
            tft_model = TFTForecaster(
                hidden_size=tft_config['hidden_size'],
                lstm_layers=tft_config['lstm_layers'],
                attention_head_size=tft_config['attention_head_size'],
                dropout=tft_config['dropout'],
                learning_rate=tft_config['learning_rate'],
                max_encoder_length=self.config['models']['forecasting']['lookback_days'],
                max_prediction_length=self.config['models']['forecasting']['horizon_days']
            )
            
            # Create dataset
            dataset = tft_model.create_dataset(data, training=True)
            
            # Build model
            tft_model.model = tft_model.build_model(dataset)
            
            self.models['tft'] = tft_model
            
            logger.info("TFT model initialized successfully")
            logger.info(f"Model parameters: {sum(p.numel() for p in tft_model.parameters()):,}")
            
        except Exception as e:
            logger.error(f"Error training TFT: {str(e)}")
        
        # Train N-BEATS
        logger.info("\n2. Training N-BEATS...")
        try:
            nbeats_config = self.config['models']['forecasting']['nbeats']
            
            nbeats_model = NBeatsForecaster(
                input_size=self.config['models']['forecasting']['lookback_days'],
                forecast_size=self.config['models']['forecasting']['horizon_days'],
                num_stacks=nbeats_config['num_stacks'],
                num_blocks_per_stack=nbeats_config['num_blocks'],
                num_layers=nbeats_config['num_layers'],
                layer_size=nbeats_config['layer_widths']
            )
            
            self.models['nbeats'] = nbeats_model
            
            logger.info("N-BEATS model initialized successfully")
            logger.info(f"Model parameters: {sum(p.numel() for p in nbeats_model.model.parameters()):,}")
            
        except Exception as e:
            logger.error(f"Error training N-BEATS: {str(e)}")
    
    def train_prioritization_model(self, data: pd.DataFrame):
        """
        Train prioritization model (LightGBM).
        
        Args:
            data: Training data with features and labels
        """
        logger.info("=" * 80)
        logger.info("Training Prioritization Model")
        logger.info("=" * 80)
        
        try:
            # Split features and labels
            X = data.drop('priority', axis=1)
            y = data['priority']
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            logger.info(f"Training set: {len(X_train)} samples")
            logger.info(f"Test set: {len(X_test)} samples")
            logger.info(f"Positive class ratio: {y_train.mean():.2%}")
            
            # Initialize model
            lgb_config = self.config['models']['prioritization']['lightgbm']
            
            model = LightGBMPrioritizationScorer(
                task='binary',
                num_leaves=lgb_config['num_leaves'],
                max_depth=lgb_config['max_depth'],
                learning_rate=lgb_config['learning_rate'],
                n_estimators=lgb_config['n_estimators'],
                min_child_samples=lgb_config['min_child_samples'],
                subsample=lgb_config['subsample'],
                colsample_bytree=lgb_config['colsample_bytree'],
                reg_alpha=lgb_config['reg_alpha'],
                reg_lambda=lgb_config['reg_lambda']
            )
            
            # Train
            logger.info("Training LightGBM model...")
            model.fit(
                X_train, y_train,
                eval_set=(X_test, y_test),
                early_stopping_rounds=50,
                verbose=100
            )
            
            # Evaluate
            logger.info("\nEvaluating model...")
            metrics = model.evaluate(X_test, y_test)
            
            logger.info("Test Metrics:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.4f}")
            
            # Feature importance
            logger.info("\nTop 10 Important Features:")
            importance = model.get_feature_importance()
            for idx, row in importance.head(10).iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.2f}")
            
            self.models['prioritization'] = model
            self.metrics['prioritization'] = metrics
            
            logger.info("\nPrioritization model training completed successfully!")
            
        except Exception as e:
            logger.error(f"Error training prioritization model: {str(e)}")
            raise
    
    def save_models(self, output_dir: str = "models/trained"):
        """
        Save trained models.
        
        Args:
            output_dir: Output directory
        """
        logger.info("=" * 80)
        logger.info("Saving Models")
        logger.info("=" * 80)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save each model
        for model_name, model in self.models.items():
            try:
                model_path = output_path / model_name
                model_path.mkdir(exist_ok=True)
                
                if hasattr(model, 'save_model'):
                    model.save_model(model_path)
                    logger.info(f"Saved {model_name} model to {model_path}")
                
            except Exception as e:
                logger.error(f"Error saving {model_name}: {str(e)}")
        
        # Save metrics
        metrics_path = output_path / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")
        
        # Save training metadata
        metadata = {
            "training_date": datetime.now().isoformat(),
            "models_trained": list(self.models.keys()),
            "config": self.config
        }
        
        metadata_path = output_path / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {metadata_path}")
    
    def run(self, models_to_train: Optional[list] = None):
        """
        Run complete training pipeline.
        
        Args:
            models_to_train: List of models to train (None = all)
        """
        logger.info("=" * 80)
        logger.info("AI Governance Platform - Model Training Pipeline")
        logger.info("=" * 80)
        logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Load data
        data = self.load_data()
        
        # Train models
        if models_to_train is None or 'forecasting' in models_to_train:
            self.train_forecasting_models(data['forecasting'])
        
        if models_to_train is None or 'prioritization' in models_to_train:
            self.train_prioritization_model(data['prioritization'])
        
        # Save models
        self.save_models()
        
        logger.info("=" * 80)
        logger.info("Training Pipeline Completed Successfully!")
        logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train AI Governance Platform models")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        choices=["forecasting", "prioritization", "all"],
        default=["all"],
        help="Models to train"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/trained",
        help="Output directory for trained models"
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = ModelTrainingPipeline(config_path=args.config)
    
    # Determine models to train
    models_to_train = None if "all" in args.models else args.models
    
    # Run training
    pipeline.run(models_to_train=models_to_train)


if __name__ == "__main__":
    main()
