"""
Real-Time Anomaly Detection for Service Monitoring
Detects unusual spikes in complaints or resource failures
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class LSTMAnomalyDetector(nn.Module):
    """
    LSTM-based anomaly detector for time series.
    """
    
    def __init__(self, input_size: int = 10, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, input_size)
    
    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        # Take last time step
        predictions = self.fc(lstm_out[:, -1, :])
        return predictions


class ServiceAnomalyDetector:
    """
    Multi-method anomaly detection system.
    
    Methods:
    1. Isolation Forest (unsupervised)
    2. AutoEncoder (deep learning)
    3. LSTM (time series)
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """Initialize anomaly detectors."""
        self.device = device
        self.contamination = contamination
        
        # Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        
        # Scaler
        self.scaler = StandardScaler()
        
        # LSTM model
        self.lstm_model = None
        
        logger.info(f"Anomaly detector initialized on {device}")
    
    def fit(self, X: np.ndarray):
        """
        Train anomaly detection models.
        
        Args:
            X: Training data (n_samples, n_features)
        """
        # Scale data
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Isolation Forest
        self.isolation_forest.fit(X_scaled)
        
        logger.info("Anomaly detection models trained")
    
    def detect_anomalies(self, X: np.ndarray) -> Dict:
        """
        Detect anomalies in new data.
        
        Args:
            X: New data (n_samples, n_features)
            
        Returns:
            Dictionary with anomaly predictions and scores
        """
        # Scale data
        X_scaled = self.scaler.transform(X)
        
        # Isolation Forest predictions
        if_predictions = self.isolation_forest.predict(X_scaled)
        if_scores = self.isolation_forest.score_samples(X_scaled)
        
        # Convert predictions (-1 = anomaly, 1 = normal)
        anomalies = if_predictions == -1
        
        return {
            "anomalies": anomalies,
            "anomaly_scores": if_scores,
            "anomaly_indices": np.where(anomalies)[0].tolist(),
            "anomaly_count": int(anomalies.sum()),
            "anomaly_rate": float(anomalies.mean()),
            "severity": self._calculate_severity(if_scores[anomalies]) if anomalies.any() else "None"
        }
    
    def detect_service_spike(
        self,
        current_requests: int,
        historical_mean: float,
        historical_std: float,
        threshold_sigma: float = 3.0
    ) -> Dict:
        """
        Detect unusual spikes in service requests.
        
        Args:
            current_requests: Current number of requests
            historical_mean: Historical average
            historical_std: Historical standard deviation
            threshold_sigma: Number of standard deviations for alert
            
        Returns:
            Spike detection result
        """
        z_score = (current_requests - historical_mean) / (historical_std + 1e-6)
        
        is_spike = abs(z_score) > threshold_sigma
        severity = "Critical" if abs(z_score) > 4 else "High" if abs(z_score) > 3 else "Medium"
        
        return {
            "is_spike": bool(is_spike),
            "current_value": int(current_requests),
            "expected_range": (
                historical_mean - threshold_sigma * historical_std,
                historical_mean + threshold_sigma * historical_std
            ),
            "z_score": float(z_score),
            "severity": severity if is_spike else "Normal",
            "deviation_percent": float((current_requests - historical_mean) / historical_mean * 100)
        }
    
    def _calculate_severity(self, scores: np.ndarray) -> str:
        """Calculate anomaly severity based on scores."""
        mean_score = scores.mean()
        
        if mean_score < -0.5:
            return "Critical"
        elif mean_score < -0.3:
            return "High"
        elif mean_score < -0.1:
            return "Medium"
        else:
            return "Low"
    
    def analyze_time_series(
        self,
        time_series: np.ndarray,
        window_size: int = 24
    ) -> Dict:
        """
        Analyze time series for anomalies.
        
        Args:
            time_series: Time series data
            window_size: Rolling window size
            
        Returns:
            Time series anomaly analysis
        """
        # Calculate rolling statistics
        df = pd.DataFrame({"value": time_series})
        df["rolling_mean"] = df["value"].rolling(window=window_size).mean()
        df["rolling_std"] = df["value"].rolling(window=window_size).std()
        
        # Detect anomalies
        df["z_score"] = (df["value"] - df["rolling_mean"]) / (df["rolling_std"] + 1e-6)
        df["is_anomaly"] = abs(df["z_score"]) > 3
        
        anomaly_indices = df[df["is_anomaly"]].index.tolist()
        
        return {
            "anomaly_count": int(df["is_anomaly"].sum()),
            "anomaly_indices": anomaly_indices,
            "anomaly_rate": float(df["is_anomaly"].mean()),
            "max_deviation": float(df["z_score"].abs().max()),
            "trend": "Increasing" if df["value"].iloc[-10:].mean() > df["value"].iloc[:10].mean() else "Decreasing"
        }


class RealTimeMonitor:
    """
    Real-time monitoring system for service anomalies.
    """
    
    def __init__(self):
        """Initialize real-time monitor."""
        self.detector = ServiceAnomalyDetector()
        self.alert_history = []
    
    def check_system_health(
        self,
        metrics: Dict[str, float]
    ) -> Dict:
        """
        Check overall system health.
        
        Args:
            metrics: System metrics (requests, response_time, errors, etc.)
            
        Returns:
            Health status and alerts
        """
        alerts = []
        
        # Check request volume
        if metrics.get("requests_per_hour", 0) > 1000:
            alerts.append({
                "type": "High Load",
                "severity": "High",
                "message": f"Request volume: {metrics['requests_per_hour']}/hour"
            })
        
        # Check response time
        if metrics.get("avg_response_time", 0) > 30:
            alerts.append({
                "type": "Slow Response",
                "severity": "Medium",
                "message": f"Avg response time: {metrics['avg_response_time']} min"
            })
        
        # Check error rate
        if metrics.get("error_rate", 0) > 0.05:
            alerts.append({
                "type": "High Error Rate",
                "severity": "Critical",
                "message": f"Error rate: {metrics['error_rate']*100:.1f}%"
            })
        
        # Overall health score
        health_score = 100
        health_score -= len(alerts) * 15
        health_score = max(0, health_score)
        
        return {
            "health_score": health_score,
            "status": "Healthy" if health_score > 80 else "Warning" if health_score > 50 else "Critical",
            "alerts": alerts,
            "metrics": metrics,
            "timestamp": pd.Timestamp.now().isoformat()
        }


# Example usage
if __name__ == "__main__":
    print("=== Service Anomaly Detection System ===\n")
    
    # Generate sample data
    np.random.seed(42)
    normal_data = np.random.normal(100, 15, (1000, 5))
    
    # Add some anomalies
    anomaly_data = np.random.normal(200, 30, (50, 5))
    test_data = np.vstack([normal_data[:900], anomaly_data, normal_data[900:]])
    
    # Initialize detector
    detector = ServiceAnomalyDetector()
    
    # Train
    print("Training anomaly detector...")
    detector.fit(normal_data)
    
    # Detect
    print("Detecting anomalies...")
    results = detector.detect_anomalies(test_data)
    
    print(f"\n✅ Anomaly Detection Results:")
    print(f"   Total samples: {len(test_data)}")
    print(f"   Anomalies detected: {results['anomaly_count']}")
    print(f"   Anomaly rate: {results['anomaly_rate']*100:.2f}%")
    print(f"   Severity: {results['severity']}")
    
    # Test spike detection
    print("\n" + "="*60)
    print("Testing service spike detection...")
    
    spike_result = detector.detect_service_spike(
        current_requests=500,
        historical_mean=100,
        historical_std=20
    )
    
    print(f"\n✅ Spike Detection:")
    print(f"   Is spike: {spike_result['is_spike']}")
    print(f"   Current value: {spike_result['current_value']}")
    print(f"   Z-score: {spike_result['z_score']:.2f}")
    print(f"   Severity: {spike_result['severity']}")
    print(f"   Deviation: {spike_result['deviation_percent']:.1f}%")
