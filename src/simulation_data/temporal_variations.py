"""
Temporal variation generation for trust evolution.
Methods for generating copula-based temporal variations.
"""

import numpy as np
from typing import Optional, List, Dict, Any
from utils.logging_config import get_logger

logger = get_logger('TemporalVariations')


class TemporalVariationGenerator:
    """Generate realistic temporal variations using copula-based synthesis."""
    
    def __init__(self, config, device_data: Optional[List[Dict[str, Any]]] = None):
        """
        Initialize temporal variation generator.
        
        Args:
            config: Simulation configuration
            device_data: Optional device data for variation scaling
        """
        self.config = config
        self.device_data = device_data
    
    def generate_copula_based_temporal_variation(self, time_step: int,
                                                 component_type: str,
                                                 num_components: int) -> np.ndarray:
        """
        Generate realistic temporal variations using copula-based synthesis.
        
        Args:
            time_step: Current time step
            component_type: Type of component ('device', 'mec', 'cloud', 'radio', 'wan')
            num_components: Number of components
            
        Returns:
            Array of temporal variations
        """
        # Get copula configuration
        copula_config = self.config.copula_config
        trust_evolution = copula_config['trust_evolution']
        
        # Get base temporal variation standard deviation
        base_std = trust_evolution['temporal_variation_std']
        
        # Get component-specific variation factor
        component_factors = trust_evolution['component_variation_factors']
        component_factor = component_factors.get(component_type, 1.0)
        
        # Calculate component-specific standard deviation
        component_std = base_std * component_factor * 1.5
        
        # Generate realistic temporal variation based on copula parameters
        if self.device_data:
            reliability_factors = np.array([
                device['reliability'] for device in self.device_data
            ])
            variation_scale = 1.0 - (reliability_factors - 0.5) * 0.5
        else:
            variation_scale = np.ones(num_components)
        
        # Add time-dependent patterns
        time_factor = 1.0 + 0.05 * np.sin(time_step * 0.1)
        load_factor = 1.0 + 0.02 * np.random.randn()
        
        # Generate variations with enhanced temporal dynamics
        if component_type == 'device':
            variations = np.random.normal(0, component_std, num_components)
            return variations * variation_scale * time_factor * load_factor
        elif component_type == 'mec':
            variations = np.random.normal(0, component_std, num_components)
            return variations * time_factor * load_factor
        elif component_type == 'cloud':
            variations = np.random.normal(0, component_std, num_components)
            return variations * time_factor * load_factor * 0.5  # Clouds are more stable
        elif component_type == 'radio':
            variations = np.random.normal(0, component_std, num_components)
            return variations * time_factor * load_factor * 1.5  # Radio has more variation
        elif component_type == 'wan':
            variations = np.random.normal(0, component_std, num_components)
            return variations * time_factor * load_factor
        else:
            return np.array([np.random.normal(0, component_std)]) * time_factor * load_factor
    
    def generate_copula_based_variation(self, time_step: int,
                                       device_data: List[Dict[str, Any]],
                                       num_devices: int) -> np.ndarray:
        """
        Generate copula-based variations for vertical trust (S3).
        
        Args:
            time_step: Current time step
            device_data: Device data list
            num_devices: Number of devices
            
        Returns:
            Array of variations
        """
        variations = np.zeros(num_devices)
        for i, device in enumerate(device_data):
            # Use device characteristics to generate realistic variations
            reliability_factor = device['reliability']
            latency_factor = 1 - (device['latency_ms'] - 10) / 190
            
            # Generate variation based on device performance
            base_variation = np.random.normal(0, 0.01)
            performance_factor = (reliability_factor + latency_factor) / 2
            
            # Scale variation by device performance
            variations[i] = base_variation * performance_factor
        
        return variations

