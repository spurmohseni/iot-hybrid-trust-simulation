"""
Network analysis utilities.
Extracted from scenario files for network topology and centrality analysis.
"""

import numpy as np
from typing import List
from utils.logging_config import get_logger

logger = get_logger('NetworkAnalysis')


def create_infrastructure_clusters(num_devices: int) -> List[List[int]]:
    """
    Create infrastructure-based device clusters for spatial effects.
    
    Args:
        num_devices: Total number of devices
        
    Returns:
        List of device clusters, where each cluster is a list of device indices
    """
    # Simple clustering - divide devices into infrastructure groups
    num_clusters = max(3, num_devices // 10)  # ~10 devices per cluster
    clusters = []
    
    devices_per_cluster = num_devices // num_clusters
    for i in range(num_clusters):
        start_idx = i * devices_per_cluster
        end_idx = start_idx + devices_per_cluster if i < num_clusters - 1 else num_devices
        clusters.append(list(range(start_idx, end_idx)))
    
    return clusters


def calculate_device_centrality(device_id: int, current_trust: np.ndarray) -> float:
    """
    Calculate simplified network centrality for a device.
    
    Args:
        device_id: Device index
        current_trust: Array of trust values for all devices
        
    Returns:
        Centrality score (0.0 to 1.0)
    """
    # Simplified centrality based on trust values of connected devices
    # In a real implementation, this would use actual network topology
    trust_threshold = 0.5
    connected_devices = np.sum(current_trust > trust_threshold)
    total_devices = len(current_trust)
    return connected_devices / total_devices if total_devices > 0 else 0.0


def calculate_network_stress(current_trust: np.ndarray) -> float:
    """
    Calculate network stress level based on trust distribution.
    
    Args:
        current_trust: Array of trust values for all devices
        
    Returns:
        Network stress score (0.0 to 1.0)
    """
    # Network stress is higher when trust values are more dispersed
    trust_std = np.std(current_trust)
    trust_mean = np.mean(current_trust)
    return min(1.0, trust_std / trust_mean) if trust_mean > 0 else 0.0


def get_peer_neighbors(device_id: int, num_devices: int, k: int = 5) -> List[int]:
    """
    Get k nearest peer neighbors for a device.
    
    Args:
        device_id: Device index
        num_devices: Total number of devices
        k: Number of neighbors to return
        
    Returns:
        List of neighbor device indices
    """
    # Simple implementation - return k random peers (can be enhanced with similarity)
    all_peers = [i for i in range(num_devices) if i != device_id]
    if len(all_peers) <= k:
        return all_peers
    return np.random.choice(all_peers, k, replace=False).tolist()

