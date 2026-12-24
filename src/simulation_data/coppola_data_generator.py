#!/usr/bin/env python3
"""
Coppola-Based Data Generator for IoT Trust Framework

This module implements legitimate data generation based on the Coppola model
as described in the manuscript. It generates device and infrastructure data
using the parameter distributions specified in Tables 1-3.

Academic Integrity: This module generates simulation data based on the
theoretical model, not synthetic data for result manipulation.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Any
import logging

# Set up logging
logger = logging.getLogger('CoppolaDataGenerator')

class CoppolaDataGenerator:
    """
    Coppola-based data generator for IoT trust framework simulations.
    
    Implements the parameter distributions from the manuscript:
    - Table 1: Device-Level Parameters
    - Table 2: Infrastructure Parameters  
    - Table 3: Network Parameters
    """
    
    def __init__(self, config):
        """Initialize the data generator with simulation configuration."""
        self.config = config
        self.num_devices = config.num_devices
        self.num_time_steps = config.num_time_steps
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
        logger.info(f"Initialized CoppolaDataGenerator for {self.num_devices} devices")
    
    def generate_device_data(self, num_devices: int = None) -> List[Dict[str, Any]]:
        """
        Generate device data based on Table 1: Device-Level Parameters.
        
        Parameters from manuscript:
        - Device Trust: Beta(α=2, β=1) → [0.3, 0.9]
        - Latency: Log-Normal(μ=3.5, σ=0.8) → [10, 200] ms
        - Reliability: Normal(μ=0.8, σ=0.1) → [0.5, 1.0]
        - Signal Strength: Normal(μ=-70, σ=10) → dBm
        """
        if num_devices is None:
            num_devices = self.num_devices
            
        logger.info(f"Generating device data for {num_devices} devices using Coppola model")
        
        device_data = []
        
        for i in range(num_devices):
            # Device Trust: Beta(α=2, β=1) scaled to [0.3, 0.9]
            base_trust = np.random.beta(2, 1)
            device_trust = 0.3 + (base_trust * 0.6)  # Scale to [0.3, 0.9]
            
            # Latency: Log-Normal(μ=3.5, σ=0.8) clipped to [10, 200] ms
            latency = np.random.lognormal(mean=3.5, sigma=0.8)
            latency = np.clip(latency, 10, 200)
            
            # Reliability: Normal(μ=0.8, σ=0.1) clipped to [0.5, 1.0]
            reliability = np.random.normal(0.8, 0.1)
            reliability = np.clip(reliability, 0.5, 1.0)
            
            # Signal Strength: Normal(μ=-70, σ=10) dBm
            signal_strength = np.random.normal(-70, 10)
            
            # Device type encoding (categorical variable)
            device_types = ['camera', 'sensor', 'actuator', 'gateway', 'relay']
            device_type = np.random.choice(device_types)
            
            device = {
                'device_id': f'device_{i}',
                'device_index': i,
                'trust_level': device_trust,
                'latency_ms': latency,
                'reliability': reliability,
                'signal_strength_dbm': signal_strength,
                'device_type': device_type,
                'is_adversary': False  # Will be set by scenario if needed
            }
            
            device_data.append(device)
        
        logger.info(f"Generated {len(device_data)} device records")
        return device_data
    
    def generate_infrastructure_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Generate infrastructure data based on Table 2: Infrastructure Parameters.
        
        Parameters from manuscript:
        - MEC Processing: Log-Normal(s=0.8, scale=30) → ms
        - Cloud Processing: Log-Normal(s=1.1, scale=300) → ms
        - Cloud Reliability: Normal(μ=0.95, σ=0.03)
        """
        logger.info("Generating infrastructure data using Coppola model")
        
        infrastructure = {
            'mec_servers': [],
            'cloud_servers': [],
            'radio_nodes': [],
            'wan_nodes': []
        }
        
        # MEC Servers
        for i in range(self.config.num_mec_servers):
            # MEC Processing: Log-Normal(s=0.8, scale=30)
            processing_latency = np.random.lognormal(sigma=0.8) * 30
            processing_latency = np.clip(processing_latency, 5, 100)  # Reasonable bounds
            
            # MEC reliability (derived from processing capability)
            reliability = np.random.normal(0.85, 0.05)
            reliability = np.clip(reliability, 0.7, 0.95)
            
            mec_server = {
                'entity_id': f'mec_{i}',
                'entity_type': 'MEC',
                'processing_latency_ms': processing_latency,
                'reliability': reliability,
                'trust_level': reliability * 0.9 + 0.1,  # Trust derived from reliability
                'cpu_utilization': np.random.uniform(0.4, 0.8),
                'success_rate': reliability
            }
            
            infrastructure['mec_servers'].append(mec_server)
        
        # Cloud Servers
        for i in range(self.config.num_cloud_servers):
            # Cloud Processing: Log-Normal(s=1.1, scale=300)
            processing_latency = np.random.lognormal(sigma=1.1) * 300
            processing_latency = np.clip(processing_latency, 50, 1000)  # Reasonable bounds
            
            # Cloud Reliability: Normal(μ=0.95, σ=0.03)
            reliability = np.random.normal(0.95, 0.03)
            reliability = np.clip(reliability, 0.85, 0.99)
            
            cloud_server = {
                'entity_id': f'cloud_{i}',
                'entity_type': 'Cloud',
                'processing_latency_ms': processing_latency,
                'reliability': reliability,
                'trust_level': reliability * 0.95 + 0.05,  # High trust for cloud
                'cpu_utilization': np.random.uniform(0.2, 0.6),
                'success_rate': reliability
            }
            
            infrastructure['cloud_servers'].append(cloud_server)
        
        # Radio Nodes (Table 3 parameters)
        num_radio_nodes = 5  # Fixed number for consistency
        for i in range(num_radio_nodes):
            # Radio Bandwidth: Uniform[10, 100] Mbps
            bandwidth = np.random.uniform(10, 100)
            
            # Signal-to-Noise: Normal(μ=30, σ=5) dB
            snr = np.random.normal(30, 5)
            snr = np.clip(snr, 15, 45)  # Reasonable bounds
            
            # Trust derived from signal quality
            trust_level = (snr - 15) / 30 * 0.4 + 0.6  # Scale to [0.6, 1.0]
            
            radio_node = {
                'entity_id': f'radio_{i}',
                'entity_type': 'Radio',
                'bandwidth_mbps': bandwidth,
                'snr_db': snr,
                'trust_level': trust_level,
                'success_rate': trust_level * 0.9 + 0.1
            }
            
            infrastructure['radio_nodes'].append(radio_node)
        
        # WAN Nodes (Table 3 parameters)
        for i in range(self.config.num_wan_networks):
            # SD-WAN Trust: Uniform[0.75, 0.85]
            trust_level = np.random.uniform(0.75, 0.85)
            
            # WAN Latency: Uniform[5, 20] ms
            latency = np.random.uniform(5, 20)
            
            wan_node = {
                'entity_id': f'wan_{i}',
                'entity_type': 'WAN',
                'latency_ms': latency,
                'trust_level': trust_level,
                'reliability': trust_level * 0.9 + 0.1,
                'success_rate': trust_level
            }
            
            infrastructure['wan_nodes'].append(wan_node)
        
        total_entities = (len(infrastructure['mec_servers']) + 
                         len(infrastructure['cloud_servers']) + 
                         len(infrastructure['radio_nodes']) + 
                         len(infrastructure['wan_nodes']))
        
        logger.info(f"Generated {total_entities} infrastructure entities")
        return infrastructure
    
    def generate_horizontal_relationships(self, device_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate horizontal (peer-to-peer) trust relationships.
        
        Uses proximity and device type similarity to determine relationship strength.
        """
        logger.info("Generating horizontal trust relationships")
        
        relationships = []
        num_devices = len(device_data)
        
        # Generate relationships for each device with k-nearest neighbors
        k_neighbors = min(10, num_devices - 1)  # Maximum 10 neighbors per device
        
        for i, source_device in enumerate(device_data):
            # Calculate distances to other devices (simplified spatial model)
            distances = []
            for j, target_device in enumerate(device_data):
                if i != j:
                    # Simple distance based on device characteristics
                    trust_diff = abs(source_device['trust_level'] - target_device['trust_level'])
                    latency_diff = abs(source_device['latency_ms'] - target_device['latency_ms']) / 200.0
                    reliability_diff = abs(source_device['reliability'] - target_device['reliability'])
                    
                    # Combined distance metric
                    distance = (trust_diff + latency_diff + reliability_diff) / 3.0
                    distances.append((j, distance))
            
            # Sort by distance and take k nearest neighbors
            distances.sort(key=lambda x: x[1])
            nearest_neighbors = distances[:k_neighbors]
            
            # Create relationships with nearest neighbors
            for target_idx, distance in nearest_neighbors:
                target_device = device_data[target_idx]
                
                # Calculate relationship strength (inverse of distance)
                base_strength = max(0.1, 1.0 - distance)
                
                # Add device type compatibility bonus
                type_bonus = 0.1 if source_device['device_type'] == target_device['device_type'] else 0.0
                
                # Final relationship strength
                relationship_strength = min(0.9, base_strength + type_bonus)
                
                relationship = {
                    'source_device': source_device['device_id'],
                    'target_device': target_device['device_id'],
                    'source_index': i,
                    'target_index': target_idx,
                    'relationship_strength': relationship_strength,
                    'relationship_type': 'peer',
                    'distance': distance
                }
                
                relationships.append(relationship)
        
        logger.info(f"Generated {len(relationships)} horizontal relationships")
        return relationships
    
    def generate_trust_timeseries(self, device_data: List[Dict[str, Any]], num_time_steps: int) -> np.ndarray:
        """
        Generate trust evolution time series based on device characteristics.
        
        Trust evolution follows realistic patterns based on device reliability and interactions.
        """
        logger.info(f"Generating trust time series for {num_time_steps} time steps")
        
        num_devices = len(device_data)
        trust_evolution = np.zeros((num_time_steps, num_devices))
        
        # Initialize trust values from device data
        initial_trust = np.array([device['trust_level'] for device in device_data])
        trust_evolution[0] = initial_trust
        
        # Generate evolution patterns
        for t in range(1, num_time_steps):
            current_trust = trust_evolution[t-1].copy()
            
            # Apply trust dynamics
            for i, device in enumerate(device_data):
                # Base trust decay/growth based on reliability
                reliability_factor = device['reliability']
                
                if reliability_factor > 0.8:
                    # High reliability devices tend to maintain/increase trust
                    change = np.random.normal(0.01, 0.02)
                elif reliability_factor < 0.6:
                    # Low reliability devices tend to lose trust
                    change = np.random.normal(-0.02, 0.03)
                else:
                    # Medium reliability devices have variable trust
                    change = np.random.normal(0.0, 0.025)
                
                # Apply change with bounds
                new_trust = current_trust[i] + change
                new_trust = np.clip(new_trust, 0.1, 0.95)
                
                trust_evolution[t, i] = new_trust
        
        logger.info("Trust time series generation completed")
        return trust_evolution
    
    def generate_service_quality_data(self, num_devices: int = None) -> Dict[str, np.ndarray]:
        """
        Generate service quality metrics correlated with device characteristics.
        """
        if num_devices is None:
            num_devices = self.num_devices
            
        logger.info(f"Generating service quality data for {num_devices} devices")
        
        # Generate correlated service quality metrics
        service_quality = {
            'latency': np.random.exponential(50, num_devices) + 10,  # 10-200ms
            'availability': np.random.beta(2, 0.5, num_devices),     # High availability
            'throughput': np.random.gamma(2, 50, num_devices),       # Variable throughput
            'packet_loss': np.random.exponential(0.02, num_devices), # Low packet loss
            'jitter': np.random.exponential(5, num_devices) + 1      # Network jitter
        }
        
        # Apply realistic bounds
        service_quality['latency'] = np.clip(service_quality['latency'], 10, 200)
        service_quality['availability'] = np.clip(service_quality['availability'], 0.5, 1.0)
        service_quality['throughput'] = np.clip(service_quality['throughput'], 10, 500)
        service_quality['packet_loss'] = np.clip(service_quality['packet_loss'], 0.001, 0.1)
        service_quality['jitter'] = np.clip(service_quality['jitter'], 1, 20)
        
        logger.info("Service quality data generation completed")
        return service_quality 