"""
Service quality data generation.
Classes for generating service quality metrics for devices.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from utils.logging_config import get_logger

logger = get_logger('ServiceQualityGeneration')


class ServiceQualityGenerator:
    """Generate service quality metrics for devices."""
    
    def __init__(self, config, num_devices: int):
        self.config = config
        self.num_devices = num_devices
    
    def generate_base_service_quality(self) -> Dict[str, np.ndarray]:
        """
        Generate base service quality metrics.
        
        Returns:
            Dictionary with latency, availability, and throughput arrays
        """
        service_quality = {
            'latency': np.random.exponential(50, self.num_devices) + 10,  # 10-200ms
            'availability': np.random.beta(2, 0.5, self.num_devices),     # High availability
            'throughput': np.random.gamma(2, 50, self.num_devices)        # Variable throughput
        }
        return service_quality
    
    def apply_adversary_qos_degradation(self, service_quality: Dict[str, np.ndarray],
                                       adversary_indices: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Apply QoS degradation for adversaries.
        
        Args:
            service_quality: Service quality dictionary
            adversary_indices: Array of adversary device indices
            
        Returns:
            Updated service quality dictionary
        """
        if len(adversary_indices) == 0:
            return service_quality
        
        for adv_idx in adversary_indices:
            # Adversaries have degraded QoS due to attack behavior
            service_quality['latency'][adv_idx] += np.random.uniform(50, 100)
            service_quality['availability'][adv_idx] *= np.random.uniform(0.80, 0.90)
            service_quality['throughput'][adv_idx] *= np.random.uniform(0.70, 0.85)
            
            # Ensure QoS is degraded but not as severe as malfunctioning
            service_quality['latency'][adv_idx] = min(200, service_quality['latency'][adv_idx])
            service_quality['availability'][adv_idx] = max(0.5, service_quality['availability'][adv_idx])
            service_quality['throughput'][adv_idx] = max(30, service_quality['throughput'][adv_idx])
        
        return service_quality
    
    def apply_malfunctioning_qos_degradation(self, service_quality: Dict[str, np.ndarray],
                                            malfunctioning_indices: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Apply QoS degradation for malfunctioning devices.
        
        Args:
            service_quality: Service quality dictionary
            malfunctioning_indices: Array of malfunctioning device indices
            
        Returns:
            Updated service quality dictionary
        """
        if len(malfunctioning_indices) == 0:
            return service_quality
        
        malf_config = getattr(self.config, 'malfunctioning_device_config', {})
        malf_modes = malf_config.get('malfunction_modes', {})
        
        for malf_idx in malfunctioning_indices:
            mode_choice = np.random.rand()
            if mode_choice < malf_modes.get('dropout', {}).get('probability', 0.3):
                severity = np.random.uniform(*malf_modes.get('dropout', {}).get('severity_range', (0.1, 0.4)))
                service_quality['availability'][malf_idx] *= (1 - severity)
            elif mode_choice < 0.7:
                latency_cfg = malf_modes.get('noisy_latency', {})
                latency_increase = np.random.uniform(*latency_cfg.get('latency_increase_range', (50, 200)))
                service_quality['latency'][malf_idx] += latency_increase
            else:
                throughput_cfg = malf_modes.get('throughput_sag', {})
                degradation = np.random.uniform(*throughput_cfg.get('throughput_degradation_range', (0.2, 0.6)))
                service_quality['throughput'][malf_idx] *= (1 - degradation)
        
        # Clip values to realistic ranges
        service_quality['latency'] = np.clip(service_quality['latency'], 10, 200)
        service_quality['availability'] = np.clip(service_quality['availability'], 0.5, 1.0)
        service_quality['throughput'] = np.clip(service_quality['throughput'], 10, 500)
        
        return service_quality

