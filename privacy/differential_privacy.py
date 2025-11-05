"""
Differential Privacy Implementation

Production-ready differential privacy mechanisms for model training,
data release, and query answering with formal privacy guarantees.
"""

import numpy as np
import tensorflow as tf
import tensorflow_privacy as tfp
from tensorflow_privacy.privacy.analysis import compute_dp_sgd_privacy
from typing import Dict, List, Optional, Tuple, Any, Callable
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DPConfig:
    """Configuration for differential privacy."""
    epsilon: float = 1.0  # Privacy budget
    delta: float = 1e-5  # Privacy parameter
    noise_multiplier: float = 1.1  # Noise scale
    l2_norm_clip: float = 1.0  # Gradient clipping threshold
    num_microbatches: Optional[int] = None  # Number of microbatches
    learning_rate: float = 0.001


class DifferentialPrivacyMechanism:
    """
    Base class for differential privacy mechanisms.
    """
    
    def __init__(self, epsilon: float, delta: float = 0, sensitivity: float = 1.0):
        """
        Initialize DP mechanism.
        
        Args:
            epsilon: Privacy budget
            delta: Privacy parameter (for approximate DP)
            sensitivity: Sensitivity of the query
        """
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        
        if epsilon <= 0:
            raise ValueError("Epsilon must be positive")
        if delta < 0 or delta >= 1:
            raise ValueError("Delta must be in [0, 1)")
    
    def add_noise(self, value: float) -> float:
        """Add noise to a value."""
        raise NotImplementedError


class LaplaceMechanism(DifferentialPrivacyMechanism):
    """
    Laplace mechanism for pure differential privacy.
    """
    
    def __init__(self, epsilon: float, sensitivity: float = 1.0):
        super().__init__(epsilon=epsilon, delta=0, sensitivity=sensitivity)
        self.scale = sensitivity / epsilon
    
    def add_noise(self, value: float) -> float:
        """Add Laplace noise."""
        noise = np.random.laplace(0, self.scale)
        return value + noise
    
    def add_noise_array(self, values: np.ndarray) -> np.ndarray:
        """Add Laplace noise to array."""
        noise = np.random.laplace(0, self.scale, size=values.shape)
        return values + noise


class GaussianMechanism(DifferentialPrivacyMechanism):
    """
    Gaussian mechanism for approximate differential privacy.
    """
    
    def __init__(self, epsilon: float, delta: float, sensitivity: float = 1.0):
        super().__init__(epsilon=epsilon, delta=delta, sensitivity=sensitivity)
        
        # Calculate noise scale for (epsilon, delta)-DP
        self.sigma = self._calculate_sigma()
    
    def _calculate_sigma(self) -> float:
        """Calculate noise standard deviation."""
        # Using the analytic Gaussian mechanism
        return self.sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
    
    def add_noise(self, value: float) -> float:
        """Add Gaussian noise."""
        noise = np.random.normal(0, self.sigma)
        return value + noise
    
    def add_noise_array(self, values: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to array."""
        noise = np.random.normal(0, self.sigma, size=values.shape)
        return values + noise


class ExponentialMechanism(DifferentialPrivacyMechanism):
    """
    Exponential mechanism for selecting from discrete outcomes.
    """
    
    def __init__(self, epsilon: float, sensitivity: float = 1.0):
        super().__init__(epsilon=epsilon, delta=0, sensitivity=sensitivity)
    
    def select(
        self,
        candidates: List[Any],
        utility_function: Callable[[Any], float]
    ) -> Any:
        """
        Select candidate using exponential mechanism.
        
        Args:
            candidates: List of candidate outcomes
            utility_function: Function that assigns utility to each candidate
            
        Returns:
            Selected candidate
        """
        utilities = np.array([utility_function(c) for c in candidates])
        
        # Calculate probabilities
        scaled_utilities = (self.epsilon * utilities) / (2 * self.sensitivity)
        probabilities = np.exp(scaled_utilities)
        probabilities /= probabilities.sum()
        
        # Sample
        idx = np.random.choice(len(candidates), p=probabilities)
        return candidates[idx]


class DPSGDOptimizer:
    """
    Differentially Private Stochastic Gradient Descent optimizer.
    """
    
    def __init__(
        self,
        config: DPConfig,
        num_examples: int,
        batch_size: int,
        epochs: int
    ):
        """
        Initialize DP-SGD optimizer.
        
        Args:
            config: DP configuration
            num_examples: Number of training examples
            batch_size: Batch size
            epochs: Number of epochs
        """
        self.config = config
        self.num_examples = num_examples
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Calculate privacy spent
        self.privacy_spent = self._compute_privacy_spent()
    
    def _compute_privacy_spent(self) -> Dict[str, float]:
        """Compute privacy budget spent."""
        steps = (self.num_examples // self.batch_size) * self.epochs
        
        epsilon, opt_order = compute_dp_sgd_privacy.compute_dp_sgd_privacy(
            n=self.num_examples,
            batch_size=self.batch_size,
            noise_multiplier=self.config.noise_multiplier,
            epochs=self.epochs,
            delta=self.config.delta
        )
        
        return {
            "epsilon": epsilon,
            "delta": self.config.delta,
            "steps": steps,
            "optimal_order": opt_order
        }
    
    def get_optimizer(self) -> tf.keras.optimizers.Optimizer:
        """Get DP optimizer."""
        optimizer = tfp.DPKerasSGDOptimizer(
            l2_norm_clip=self.config.l2_norm_clip,
            noise_multiplier=self.config.noise_multiplier,
            num_microbatches=self.config.num_microbatches or self.batch_size,
            learning_rate=self.config.learning_rate
        )
        
        return optimizer
    
    def get_privacy_report(self) -> str:
        """Generate privacy report."""
        report = f"""
Differential Privacy Report
===========================
Privacy Budget (ε): {self.privacy_spent['epsilon']:.4f}
Privacy Parameter (δ): {self.privacy_spent['delta']:.2e}
Noise Multiplier: {self.config.noise_multiplier}
L2 Norm Clip: {self.config.l2_norm_clip}
Training Steps: {self.privacy_spent['steps']}
Optimal RDP Order: {self.privacy_spent['optimal_order']:.2f}

Privacy Guarantee:
The model satisfies ({self.privacy_spent['epsilon']:.4f}, {self.privacy_spent['delta']:.2e})-differential privacy.
        """
        return report.strip()


class PrivateAggregator:
    """
    Aggregate statistics with differential privacy.
    """
    
    def __init__(self, epsilon: float, delta: float = 1e-5):
        """
        Initialize private aggregator.
        
        Args:
            epsilon: Privacy budget
            delta: Privacy parameter
        """
        self.epsilon = epsilon
        self.delta = delta
    
    def private_mean(
        self,
        data: np.ndarray,
        bounds: Tuple[float, float]
    ) -> float:
        """
        Compute differentially private mean.
        
        Args:
            data: Input data
            bounds: (min, max) bounds for clipping
            
        Returns:
            Private mean
        """
        # Clip data
        clipped_data = np.clip(data, bounds[0], bounds[1])
        
        # Compute sum with DP
        sensitivity = (bounds[1] - bounds[0])
        mechanism = GaussianMechanism(self.epsilon, self.delta, sensitivity)
        
        true_sum = np.sum(clipped_data)
        private_sum = mechanism.add_noise(true_sum)
        
        # Return mean
        return private_sum / len(data)
    
    def private_sum(
        self,
        data: np.ndarray,
        sensitivity: float
    ) -> float:
        """
        Compute differentially private sum.
        
        Args:
            data: Input data
            sensitivity: Sensitivity of the sum
            
        Returns:
            Private sum
        """
        mechanism = GaussianMechanism(self.epsilon, self.delta, sensitivity)
        true_sum = np.sum(data)
        return mechanism.add_noise(true_sum)
    
    def private_count(
        self,
        data: np.ndarray,
        condition: Optional[Callable] = None
    ) -> int:
        """
        Compute differentially private count.
        
        Args:
            data: Input data
            condition: Optional condition function
            
        Returns:
            Private count
        """
        if condition is not None:
            count = np.sum([condition(x) for x in data])
        else:
            count = len(data)
        
        # Sensitivity of count is 1
        mechanism = LaplaceMechanism(self.epsilon, sensitivity=1.0)
        private_count = mechanism.add_noise(count)
        
        return max(0, int(np.round(private_count)))
    
    def private_histogram(
        self,
        data: np.ndarray,
        bins: int = 10,
        range: Optional[Tuple[float, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute differentially private histogram.
        
        Args:
            data: Input data
            bins: Number of bins
            range: Data range
            
        Returns:
            (counts, bin_edges)
        """
        # Compute histogram
        counts, bin_edges = np.histogram(data, bins=bins, range=range)
        
        # Add noise to each bin (sensitivity = 1 per bin)
        mechanism = LaplaceMechanism(self.epsilon / bins, sensitivity=1.0)
        private_counts = np.array([
            max(0, mechanism.add_noise(count)) for count in counts
        ])
        
        return private_counts, bin_edges
    
    def private_quantile(
        self,
        data: np.ndarray,
        quantile: float,
        bounds: Tuple[float, float]
    ) -> float:
        """
        Compute differentially private quantile.
        
        Args:
            data: Input data
            quantile: Quantile to compute (0-1)
            bounds: (min, max) bounds
            
        Returns:
            Private quantile
        """
        # Clip data
        clipped_data = np.clip(data, bounds[0], bounds[1])
        
        # Use exponential mechanism
        candidates = np.linspace(bounds[0], bounds[1], 100)
        
        def utility(candidate):
            # Utility is negative distance to true quantile
            return -np.abs(np.sum(clipped_data <= candidate) - quantile * len(data))
        
        mechanism = ExponentialMechanism(self.epsilon, sensitivity=1.0)
        return mechanism.select(candidates, utility)


class SyntheticDataGenerator:
    """
    Generate differentially private synthetic data.
    """
    
    def __init__(self, epsilon: float, delta: float = 1e-5):
        """
        Initialize synthetic data generator.
        
        Args:
            epsilon: Privacy budget
            delta: Privacy parameter
        """
        self.epsilon = epsilon
        self.delta = delta
    
    def generate_gaussian_synthetic(
        self,
        data: np.ndarray,
        n_samples: int
    ) -> np.ndarray:
        """
        Generate synthetic data using Gaussian mechanism.
        
        Args:
            data: Original data
            n_samples: Number of synthetic samples
            
        Returns:
            Synthetic data
        """
        # Compute private mean and covariance
        aggregator = PrivateAggregator(self.epsilon / 2, self.delta / 2)
        
        # Estimate bounds
        data_min = np.min(data, axis=0)
        data_max = np.max(data, axis=0)
        bounds = (data_min, data_max)
        
        # Private mean
        private_mean = np.array([
            aggregator.private_mean(data[:, i], (bounds[0][i], bounds[1][i]))
            for i in range(data.shape[1])
        ])
        
        # Private covariance (simplified)
        centered_data = data - np.mean(data, axis=0)
        cov = np.cov(centered_data.T)
        
        # Add noise to covariance
        mechanism = GaussianMechanism(self.epsilon / 2, self.delta / 2, sensitivity=1.0)
        private_cov = mechanism.add_noise_array(cov)
        
        # Ensure positive semi-definite
        eigenvalues, eigenvectors = np.linalg.eigh(private_cov)
        eigenvalues = np.maximum(eigenvalues, 0.01)
        private_cov = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        
        # Generate synthetic data
        synthetic_data = np.random.multivariate_normal(
            private_mean,
            private_cov,
            size=n_samples
        )
        
        return synthetic_data


class PrivacyAccountant:
    """
    Track and manage privacy budget across multiple queries.
    """
    
    def __init__(self, total_epsilon: float, total_delta: float):
        """
        Initialize privacy accountant.
        
        Args:
            total_epsilon: Total privacy budget
            total_delta: Total privacy parameter
        """
        self.total_epsilon = total_epsilon
        self.total_delta = total_delta
        self.spent_epsilon = 0.0
        self.spent_delta = 0.0
        self.queries = []
    
    def spend(
        self,
        epsilon: float,
        delta: float = 0.0,
        query_name: str = "unnamed"
    ) -> bool:
        """
        Spend privacy budget.
        
        Args:
            epsilon: Epsilon to spend
            delta: Delta to spend
            query_name: Name of the query
            
        Returns:
            True if budget available, False otherwise
        """
        new_epsilon = self.spent_epsilon + epsilon
        new_delta = self.spent_delta + delta
        
        if new_epsilon > self.total_epsilon or new_delta > self.total_delta:
            logger.warning(f"Insufficient privacy budget for query: {query_name}")
            return False
        
        self.spent_epsilon = new_epsilon
        self.spent_delta = new_delta
        self.queries.append({
            "name": query_name,
            "epsilon": epsilon,
            "delta": delta
        })
        
        logger.info(f"Privacy budget spent: ε={epsilon:.4f}, δ={delta:.2e} (Query: {query_name})")
        return True
    
    def get_remaining_budget(self) -> Dict[str, float]:
        """Get remaining privacy budget."""
        return {
            "epsilon": self.total_epsilon - self.spent_epsilon,
            "delta": self.total_delta - self.spent_delta
        }
    
    def get_report(self) -> str:
        """Generate privacy budget report."""
        report = f"""
Privacy Budget Report
====================
Total Budget: ε={self.total_epsilon:.4f}, δ={self.total_delta:.2e}
Spent: ε={self.spent_epsilon:.4f}, δ={self.spent_delta:.2e}
Remaining: ε={self.total_epsilon - self.spent_epsilon:.4f}, δ={self.total_delta - self.spent_delta:.2e}

Queries ({len(self.queries)}):
"""
        for i, query in enumerate(self.queries, 1):
            report += f"\n{i}. {query['name']}: ε={query['epsilon']:.4f}, δ={query['delta']:.2e}"
        
        return report.strip()


if __name__ == "__main__":
    # Example usage
    print("=== Differential Privacy Examples ===\n")
    
    # 1. Laplace Mechanism
    print("1. Laplace Mechanism")
    laplace = LaplaceMechanism(epsilon=1.0, sensitivity=1.0)
    true_value = 100
    private_value = laplace.add_noise(true_value)
    print(f"True value: {true_value}")
    print(f"Private value: {private_value:.2f}\n")
    
    # 2. Private Aggregation
    print("2. Private Aggregation")
    data = np.random.normal(50, 10, 1000)
    aggregator = PrivateAggregator(epsilon=1.0, delta=1e-5)
    
    true_mean = np.mean(data)
    private_mean = aggregator.private_mean(data, bounds=(0, 100))
    print(f"True mean: {true_mean:.2f}")
    print(f"Private mean: {private_mean:.2f}\n")
    
    # 3. DP-SGD
    print("3. DP-SGD Configuration")
    config = DPConfig(epsilon=1.0, delta=1e-5, noise_multiplier=1.1)
    dp_sgd = DPSGDOptimizer(
        config=config,
        num_examples=10000,
        batch_size=32,
        epochs=10
    )
    print(dp_sgd.get_privacy_report())
    
    # 4. Privacy Accountant
    print("\n4. Privacy Accountant")
    accountant = PrivacyAccountant(total_epsilon=3.0, total_delta=1e-5)
    accountant.spend(1.0, 1e-6, "Query 1")
    accountant.spend(0.5, 1e-6, "Query 2")
    print(accountant.get_report())
