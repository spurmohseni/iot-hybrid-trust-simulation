"""
Trust computation utilities.
Shared trust update and computation logic extracted from scenario files.
"""

import numpy as np
from typing import Optional, Tuple, Dict
from utils.logging_config import get_logger

logger = get_logger('TrustComputation')


class TrustConvergenceHelper:
    """Helper class for trust convergence logic."""
    
    @staticmethod
    def apply_qos_based_convergence(current_trust: np.ndarray,
                                    overall_qos: np.ndarray,
                                    device_indices: np.ndarray,
                                    target_trust_range: Tuple[float, float] = (0.6, 0.8),
                                    convergence_rate: float = 0.003) -> np.ndarray:
        """
        Apply QoS-based trust convergence for normal devices.
        
        Args:
            current_trust: Current trust values
            overall_qos: Overall QoS metrics for each device
            device_indices: Indices of devices to update
            target_trust_range: Target trust range (min, max)
            convergence_rate: Rate of convergence
            
        Returns:
            Updated trust values
        """
        updated_trust = current_trust.copy()
        
        for device_id in device_indices:
            qos = overall_qos[device_id]
            
            if qos > 0.75:  # Good QoS
                if updated_trust[device_id] < target_trust_range[0]:
                    convergence_factor = convergence_rate * (target_trust_range[0] - updated_trust[device_id])
                    updated_trust[device_id] += convergence_factor
                elif updated_trust[device_id] > target_trust_range[1]:
                    convergence_factor = convergence_rate * (updated_trust[device_id] - target_trust_range[1])
                    updated_trust[device_id] -= convergence_factor
                else:
                    # Within target range - boost toward center
                    target_center = 0.7
                    if abs(updated_trust[device_id] - target_center) > 0.05:
                        convergence_factor = 0.015 * np.sign(target_center - updated_trust[device_id])
                        updated_trust[device_id] += convergence_factor
            elif qos > 0.70:  # Moderate QoS
                if updated_trust[device_id] < 0.6:
                    convergence_factor = 0.020 * (0.6 - updated_trust[device_id])
                    updated_trust[device_id] += convergence_factor
        
        return np.clip(updated_trust, 0, 1)
    
    @staticmethod
    def apply_adversary_trust_cap(current_trust: np.ndarray,
                                 overall_qos: np.ndarray,
                                 device_indices: np.ndarray,
                                 max_trust: float = 0.6) -> np.ndarray:
        """
        Cap adversary trust based on QoS.
        
        Args:
            current_trust: Current trust values
            overall_qos: Overall QoS metrics
            device_indices: Adversary device indices
            max_trust: Maximum trust for adversaries
            
        Returns:
            Updated trust values with caps applied
        """
        updated_trust = current_trust.copy()
        
        for device_id in device_indices:
            qos = overall_qos[device_id]
            
            if qos < 0.65:  # Poor QoS (adversary behavior)
                # Adversaries should not exceed trust = QoS * 1.2
                max_trust_for_adv = min(qos * 1.2, max_trust)
                if updated_trust[device_id] > max_trust_for_adv:
                    convergence_factor = 0.005 * (updated_trust[device_id] - max_trust_for_adv)
                    updated_trust[device_id] -= convergence_factor
                
                # Hard cap: adversaries should not exceed max_trust
                if updated_trust[device_id] > max_trust:
                    updated_trust[device_id] = max_trust
        
        return np.clip(updated_trust, 0, 1)


class TrustInterdependenceAnalyzer:
    """Analyze interdependence between horizontal and vertical trust."""
    
    @staticmethod
    def analyze_correlation(horizontal_trust: np.ndarray,
                           vertical_trust: np.ndarray,
                           num_time_steps: int,
                           num_devices: int) -> Dict[str, np.ndarray]:
        """
        Analyze correlation between horizontal and vertical trust.
        
        Args:
            horizontal_trust: Horizontal trust evolution (time_steps, devices)
            vertical_trust: Vertical trust evolution (time_steps, devices)
            num_time_steps: Number of time steps
            num_devices: Number of devices
            
        Returns:
            Dictionary with correlation metrics
        """
        import logging
        logger = logging.getLogger('TrustInterdependenceAnalyzer')
        
        # Check array shapes
        h_shape = horizontal_trust.shape
        v_shape = vertical_trust.shape
        logger.info(f"Trust array shapes - Horizontal: {h_shape}, Vertical: {v_shape}, Expected: ({num_time_steps}, {num_devices})")
        
        # Use actual array length, not num_time_steps (in case arrays are shorter)
        actual_time_steps = min(h_shape[0], v_shape[0], num_time_steps)
        if actual_time_steps < num_time_steps:
            logger.warning(f"Trust arrays have {actual_time_steps} steps, expected {num_time_steps}. "
                          f"Computing correlations for available {actual_time_steps} steps.")
            logger.warning(f"  Horizontal trust shape: {h_shape}")
            logger.warning(f"  Vertical trust shape: {v_shape}")
        
        # Calculate correlation over time
        time_correlations = []
        for t in range(actual_time_steps):
            try:
                correlation = np.corrcoef(horizontal_trust[t], vertical_trust[t])[0, 1]
                if np.isnan(correlation):
                    logger.warning(f"NaN correlation at time step {t}, using 0.0")
                    correlation = 0.0
                time_correlations.append(correlation)
            except Exception as e:
                logger.error(f"Error computing correlation at time step {t}: {e}")
                time_correlations.append(0.0)
        
        logger.info(f"Computed {len(time_correlations)} time correlations (expected {num_time_steps})")
        
        # Calculate device-wise correlations
        device_correlations = []
        for d in range(num_devices):
            try:
                correlation = np.corrcoef(horizontal_trust[:, d], vertical_trust[:, d])[0, 1]
                if np.isnan(correlation):
                    correlation = 0.0
                device_correlations.append(correlation)
            except Exception as e:
                logger.warning(f"Error computing device correlation for device {d}: {e}")
                device_correlations.append(0.0)
        
        return {
            'time_correlations': np.array(time_correlations),
            'device_correlations': np.array(device_correlations),
            'mean_correlation': np.mean(time_correlations),
            'correlation_stability': np.std(time_correlations),
            'strong_correlation_ratio': np.sum(np.abs(np.array(time_correlations)) > 0.5) / len(time_correlations)
        }

