#!/usr/bin/env python3
"""
Graph-Based Attack Propagation Analysis (Enhancement 7)

This module implements graph-based detection methods for identifying attack sources
and propagation patterns using NetworkX.
"""

import numpy as np
from typing import Dict, List, Optional
import logging

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

logger = logging.getLogger(__name__)

class GraphBasedDetection:
    """Graph-based attack propagation analysis"""
    
    def __init__(self):
        """Initialize graph-based detection calculator"""
        if not HAS_NETWORKX:
            logger.warning("NetworkX not available. Graph-based analysis will be disabled.")
        
        # Attack severity mapping
        self.severity_map = {
            'bad_mouthing': 0.8,
            'collusion': 0.6,
            'on_off': 0.4,
            'selective': 0.3,
            'sybil': 0.2
        }
        self.lambda_decay = 0.1  # Temporal decay factor
    
    def build_attack_graph(self, attack_events: List[List[Dict]], num_devices: int, 
                          current_time: Optional[int] = None) -> Optional['nx.DiGraph']:
        """
        Build weighted attack propagation graph (Enhancement 7)
        
        Args:
            attack_events: List of attack events per time step
            num_devices: Number of devices
            current_time: Current time step for temporal decay (None = use all events)
            
        Returns:
            NetworkX DiGraph with weighted edges, or None if NetworkX unavailable
        """
        if not HAS_NETWORKX:
            return None
        
        if not attack_events or len(attack_events) == 0:
            return None
        
        G = nx.DiGraph()
        G.add_nodes_from(range(num_devices))
        
        # Aggregate attack events into edges
        edge_weights = {}  # (attacker, target) -> weight
        
        for t, events_at_t in enumerate(attack_events):
            # Calculate temporal decay
            if current_time is not None:
                delta_t = current_time - t
                decay = np.exp(-self.lambda_decay * delta_t) if delta_t >= 0 else 1.0
            else:
                decay = 1.0
            
            for event in events_at_t:
                attacker = event.get('attacker')
                target = event.get('target')
                attack_type = event.get('type', 'bad_mouthing')
                severity = event.get('severity', self.severity_map.get(attack_type, 0.5))
                
                if attacker is not None and target is not None:
                    edge_key = (attacker, target)
                    if edge_key not in edge_weights:
                        edge_weights[edge_key] = 0.0
                    edge_weights[edge_key] += severity * decay
        
        # Add edges to graph
        for (attacker, target), weight in edge_weights.items():
            if 0 <= attacker < num_devices and 0 <= target < num_devices:
                if G.has_edge(attacker, target):
                    G[attacker][target]['weight'] += weight
                else:
                    G.add_edge(attacker, target, weight=weight)
        
        return G
    
    def calculate_source_scores(self, attack_graph: 'nx.DiGraph', num_devices: int) -> np.ndarray:
        """
        Calculate attack source scores S_i^source (Enhancement 7)
        
        Formula: S_i^source = d_out(i) / (d_out(i) + d_in(i) + ε) · w̄_out(i) / (w̄_out(i) + w̄_in(i) + ε)
        
        Args:
            attack_graph: NetworkX DiGraph of attack propagation
            num_devices: Number of devices
            
        Returns:
            Source scores for each device
        """
        source_scores = np.zeros(num_devices)
        epsilon = 1e-3
        
        for i in range(num_devices):
            if i not in attack_graph:
                continue
            
            # Calculate degrees
            out_degree = attack_graph.out_degree(i, weight='weight')
            in_degree = attack_graph.in_degree(i, weight='weight')
            
            # Calculate average edge weights
            out_edges = list(attack_graph.out_edges(i, data='weight'))
            in_edges = list(attack_graph.in_edges(i, data='weight'))
            
            avg_out_weight = np.mean([w for _, _, w in out_edges]) if out_edges else 0.0
            avg_in_weight = np.mean([w for _, _, w in in_edges]) if in_edges else 0.0
            
            # Calculate source score
            degree_ratio = out_degree / (out_degree + in_degree + epsilon) if (out_degree + in_degree) > 0 else 0.0
            weight_ratio = avg_out_weight / (avg_out_weight + avg_in_weight + epsilon) if (avg_out_weight + avg_in_weight) > 0 else 0.0
            
            source_scores[i] = degree_ratio * weight_ratio
        
        # Normalize to [0, 1]
        if np.max(source_scores) > 0:
            source_scores = source_scores / np.max(source_scores)
        
        return source_scores
    
    def calculate_propagation_scores(self, attack_graph: 'nx.DiGraph', num_devices: int) -> np.ndarray:
        """
        Calculate attack propagation scores P_i (Enhancement 7)
        
        Formula: P_i = (1/|N_attack(i)|) Σ_j w(i,j) · (1 + γ·distance(i,j)) · reachability(i,j)
        
        Args:
            attack_graph: NetworkX DiGraph of attack propagation
            num_devices: Number of devices
            
        Returns:
            Propagation scores for each device
        """
        propagation_scores = np.zeros(num_devices)
        gamma = 0.2  # Distance penalty factor
        max_distance = 4  # Limit path search depth
        
        for i in range(num_devices):
            if i not in attack_graph:
                continue
            
            # Get direct neighbors (attacked devices)
            neighbors = list(attack_graph.successors(i))
            if len(neighbors) == 0:
                continue
            
            total_propagation = 0.0
            
            for neighbor in neighbors:
                edge_weight = attack_graph[i][neighbor].get('weight', 1.0)
                
                # Calculate shortest path distance (for indirect propagation)
                try:
                    if nx.has_path(attack_graph, i, neighbor):
                        distance = nx.shortest_path_length(attack_graph, i, neighbor)
                        if distance > max_distance:
                            continue
                    else:
                        distance = 1  # Direct edge
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    distance = 1
                
                # Propagation score with distance penalty
                propagation = edge_weight * (1 + gamma * distance)
                total_propagation += propagation
            
            # Average propagation score
            propagation_scores[i] = total_propagation / len(neighbors) if len(neighbors) > 0 else 0.0
        
        # Normalize to [0, 1]
        if np.max(propagation_scores) > 0:
            propagation_scores = propagation_scores / np.max(propagation_scores)
        
        return propagation_scores
    
    def calculate_graph_based_scores(self, attack_events: List[List[Dict]], num_devices: int,
                                     source_weight: float = 0.75) -> Optional[np.ndarray]:
        """
        Calculate combined graph-based anomaly scores (Enhancement 7)
        
        Formula: A_i^graph = β·S_i^source + (1-β)·P_i
        
        Note: This method returns only the graph component. The trust component
        is combined in the main detection algorithm.
        
        Args:
            attack_events: List of attack events per time step
            num_devices: Number of devices
            source_weight: Weight for source scores vs propagation scores (β)
            
        Returns:
            Graph-based scores for each device, or None if unavailable
        """
        if not HAS_NETWORKX:
            return None
        
        # Build attack graph
        attack_graph = self.build_attack_graph(attack_events, num_devices)
        if attack_graph is None or attack_graph.number_of_edges() == 0:
            return None
        
        # Calculate source and propagation scores
        source_scores = self.calculate_source_scores(attack_graph, num_devices)
        propagation_scores = self.calculate_propagation_scores(attack_graph, num_devices)
        
        # Combine source and propagation scores
        graph_scores = source_weight * source_scores + (1 - source_weight) * propagation_scores
        
        logger.info(f"Graph-based scores: mean={graph_scores.mean():.3f}, "
                   f"std={graph_scores.std():.3f}, range=[{graph_scores.min():.3f}, {graph_scores.max():.3f}]")
        
        return graph_scores

