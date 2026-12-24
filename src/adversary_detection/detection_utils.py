"""
Detection utilities for adversary and malfunction detection.
Core detection algorithms and models for adversary detection.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
from utils.logging_config import get_logger

logger = get_logger('DetectionUtils')


class LightweightDetectionHelper:
    """Helper for lightweight real-time detection."""
    
    @staticmethod
    def sigmoid_normalize_lightweight(values: np.ndarray, threshold: float, 
                                     scale: float, invert: bool = False) -> np.ndarray:
        """Lightweight sigmoid normalization for real-time detection."""
        if scale < 1e-6:
            return np.zeros_like(values)
        normalized = (values - threshold) / scale
        sigmoid = 1.0 / (1.0 + np.exp(-normalized))
        return 1.0 - sigmoid if invert else sigmoid
    
    @staticmethod
    def calculate_lightweight_isolation(trust_values: np.ndarray) -> np.ndarray:
        """Lightweight peer isolation calculation."""
        num_devices = len(trust_values)
        isolation_scores = np.zeros(num_devices)
        
        for i in range(num_devices):
            # Count devices with similar trust (within 0.15 threshold)
            similar_count = np.sum(np.abs(trust_values - trust_values[i]) < 0.15)
            # Isolation = 1 - (similar devices / total devices) + trust penalty
            isolation_ratio = similar_count / max(1, num_devices - 1)
            isolation_scores[i] = (1.0 - isolation_ratio) + (1.0 - trust_values[i]) * 0.2
        
        return isolation_scores


class DetectionPenaltyHelper:
    """Helper for applying detection-based penalties."""
    
    @staticmethod
    def compute_penalty_from_anomaly(anomaly_score: float) -> float:
        """
        Compute penalty magnitude from anomaly score.
        
        Args:
            anomaly_score: Anomaly score [0, 1] where higher = more anomalous
            
        Returns:
            Penalty magnitude [0, 1]
        """
        base_penalty = 0.15
        max_penalty = 0.50
        # Use squared relationship for stronger penalties at higher anomaly scores
        penalty = base_penalty + (max_penalty - base_penalty) * (anomaly_score ** 2)
        return np.clip(penalty, 0.0, 0.50)  # Cap at 50% per step
    
    @staticmethod
    def apply_detection_based_penalties(current_trust: np.ndarray,
                                       detected_indices: np.ndarray,
                                       anomaly_scores: np.ndarray) -> np.ndarray:
        """
        Apply penalties based on detection results.
        
        Args:
            current_trust: Current trust values
            detected_indices: Indices of detected devices
            anomaly_scores: Anomaly scores for all devices
            
        Returns:
            Updated trust values with penalties applied
        """
        penalized_trust = current_trust.copy()
        
        if len(detected_indices) == 0:
            return penalized_trust
        
        # Apply penalties to detected devices based on anomaly scores
        for device_idx in detected_indices:
            if device_idx >= len(penalized_trust):
                continue
            
            # Compute penalty magnitude based on anomaly score
            anomaly_score = anomaly_scores[device_idx]
            penalty_magnitude = DetectionPenaltyHelper.compute_penalty_from_anomaly(anomaly_score)
            
            # Apply penalty
            penalized_trust[device_idx] *= (1.0 - penalty_magnitude)
        
        return np.clip(penalized_trust, 0, 1)

