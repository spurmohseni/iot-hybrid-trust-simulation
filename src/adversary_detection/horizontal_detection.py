"""
Horizontal adversary detection implementation.
Core detection logic for horizontal (peer-to-peer) trust scenarios.
"""

import numpy as np
import os
from typing import Dict, Any, Optional
from utils.logging_config import get_logger

logger = get_logger('HorizontalAdversaryDetection')


class HorizontalAdversaryDetection:
    """Detect adversaries in horizontal trust scenarios using formal model."""
    
    def __init__(self, config, num_devices: int):
        """
        Initialize horizontal adversary detection.
        
        Args:
            config: Simulation configuration
            num_devices: Number of devices
        """
        self.config = config
        self.num_devices = num_devices
    
    def detect_adversaries(self, trust_evolution: np.ndarray,
                          adversary_indices: np.ndarray,
                          results: Dict[str, Any]) -> Dict[str, Any]:
        """
        FORMAL MODEL: Enhanced adversary detection with sigmoid normalization.
        
        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            adversary_indices: Ground truth adversary indices
            results: Results dictionary to update
            
        Returns:
            Detection results dictionary
        """
        logger.info("Running formal model adversary detection with sigmoid normalization...")
        
        # Calculate multiple trust metrics
        avg_trust = np.mean(trust_evolution, axis=0)
        trust_variance = np.var(trust_evolution, axis=0)
        final_trust = trust_evolution[-1]
        
        # Calculate trust trends (slope over time)
        trust_trends = []
        for device_idx in range(self.num_devices):
            device_trust_series = trust_evolution[:, device_idx]
            time_steps = np.arange(len(device_trust_series))
            slope = np.polyfit(time_steps, device_trust_series, 1)[0]
            trust_trends.append(slope)
        trust_trends = np.array(trust_trends)
        
        # Formal model sigmoid normalization function
        def sigmoid_normalization(x, mu, sigma, is_positive_indicator=True):
            """Sigmoid normalization: φ_k(x) = 1/(1+e^(-(x-μ_k)/σ_k))"""
            if is_positive_indicator:
                return 1.0 / (1.0 + np.exp(-(x - mu) / sigma))
            else:
                return 1.0 - (1.0 / (1.0 + np.exp(-(x - mu) / sigma)))
        
        # SOPHISTICATED: Less sensitive detection criteria for realistic detection
        # 1. Trust Deviation (M_{i,1}): T̄ - 3σ_T (more conservative negative indicator)
        mu_1 = np.mean(final_trust) - 3 * np.std(final_trust)  # More conservative
        sigma_1 = np.std(final_trust) * 1.5  # Wider sigma for less sensitivity
        C_1 = sigmoid_normalization(final_trust, mu_1, sigma_1, is_positive_indicator=False)
        
        # 2. Variance Anomaly (M_{i,2}): V̄ + 2.5σ_V (more conservative positive indicator)
        mu_2 = np.mean(trust_variance) + 2.5 * np.std(trust_variance)  # More conservative
        sigma_2 = np.std(trust_variance) * 1.5  # Wider sigma for less sensitivity
        C_2 = sigmoid_normalization(trust_variance, mu_2, sigma_2, is_positive_indicator=True)
        
        # 3. Trust Trend Decline (M_{i,3}): 5th percentile (more conservative negative indicator)
        mu_3 = np.percentile(trust_trends, 5)  # More conservative
        sigma_3 = np.std(trust_trends) * 1.5  # Wider sigma for less sensitivity
        C_3 = sigmoid_normalization(trust_trends, mu_3, sigma_3, is_positive_indicator=False)
        
        # 4. Peer Isolation (M_{i,4}): Calculate trusted peers ratio (more conservative)
        peer_isolation = 1.0 - avg_trust  # Higher isolation = lower average trust
        mu_4 = np.mean(peer_isolation) + 2 * np.std(peer_isolation)  # More conservative
        sigma_4 = np.std(peer_isolation) * 1.5  # Wider sigma for less sensitivity
        C_4 = sigmoid_normalization(peer_isolation, mu_4, sigma_4, is_positive_indicator=True)
        
        # Formal model combined anomaly score with correct weights
        # A_i = 0.35 * C_1(i) + 0.25 * C_2(i) + 0.25 * C_3(i) + 0.15 * C_4(i)
        detection_scores = (
            0.35 * C_1 +  # Trust Deviation Weight
            0.25 * C_2 +  # Variance Anomaly Weight
            0.25 * C_3 +  # Trend Decline Weight
            0.15 * C_4    # Peer Isolation Weight
        )
        
        # Define threshold variables for reporting
        low_trust_threshold = mu_1
        high_variance_threshold = mu_2
        declining_threshold = mu_3
        low_avg_threshold = np.percentile(avg_trust, 20)  # 20th percentile of average trust
        
        # SOPHISTICATED: Much more conservative threshold determination
        # θ = percentile(A, 100 * (1 - r_target)) where r_target from Tier 1 config
        # Priority: Environment variable > Scenario override > Tier 1 default
        scenario_params = self.config.get_scenario_params('S1')
        target_detection_rate = float(os.environ.get('TARGET_DETECTION_RATE', 
                                                     str(scenario_params.get('target_detection_rate', 
                                                                          self.config.deployment_params.get('target_detection_rate', 0.05)))))
        detection_threshold = np.percentile(detection_scores, 100 * (1 - target_detection_rate))
        detected_adversaries = detection_scores >= detection_threshold
        
        # Calculate detection performance metrics
        true_adversaries = np.zeros(self.num_devices, dtype=bool)
        true_adversaries[adversary_indices] = True
        
        # True positives, false positives, etc.
        tp = np.sum(detected_adversaries & true_adversaries)
        fp = np.sum(detected_adversaries & ~true_adversaries)
        tn = np.sum(~detected_adversaries & ~true_adversaries)
        fn = np.sum(~detected_adversaries & true_adversaries)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / self.num_devices
        
        detection_results = {
            'detected_indices': np.where(detected_adversaries)[0],
            'true_adversaries': adversary_indices,
            'detection_scores': detection_scores,
            'avg_trust': avg_trust,
            'trust_variance': trust_variance,
            'trust_trends': trust_trends,
            'final_trust': final_trust,
            'performance_metrics': {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'accuracy': accuracy,
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn
            },
            'thresholds': {
                'low_trust_threshold': low_trust_threshold,
                'high_variance_threshold': high_variance_threshold,
                'declining_threshold': declining_threshold,
                'low_avg_threshold': low_avg_threshold,
                'detection_threshold': detection_threshold
            }
        }
        
        logger.info(f"Improved adversary detection completed:")
        logger.info(f"  - True adversaries: {len(adversary_indices)}")
        logger.info(f"  - Detected: {np.sum(detected_adversaries)}")
        logger.info(f"  - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1_score:.3f}")
        logger.info(f"  - Accuracy: {accuracy:.3f}")
        
        return detection_results

