#!/usr/bin/env python3
"""
Attack-Aware Detection Features (M_11, M_12, M_13, M_14)

This module implements the four short-term attack-aware features for adversary detection:
- M_11: Attack Victim Detection
- M_12: Temporal Correlation
- M_13: Source Attribution
- M_14: Behavioral Intent Analysis
"""

import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class AttackAwareFeatures:
    """Calculate attack-aware detection features"""
    
    def __init__(self):
        """Initialize attack-aware feature calculator"""
        # Attack severity mapping
        self.severity_map = {
            'bad_mouthing': 0.8,
            'collusion': 0.6,
            'on_off': 0.4,
            'selective': 0.3,
            'sybil': 0.2
        }
    
    def calculate_attack_victim_scores(self, attack_events: List[List[Dict]], num_devices: int) -> Optional[np.ndarray]:
        """
        Calculate attack victim scores (M_11): Quantifies extent to which device is targeted by attacks
        
        Formula: M_{i,11} = (1/|A_t|) * Σ_{t in T_attack} Σ_{a in A_t} I[attacked(i,a,t)] * severity(a,t)
        
        Args:
            attack_events: List of attack events per time step
            num_devices: Number of devices
            
        Returns:
            Attack victim scores for each device, or None if no attacks
        """
        if not attack_events or len(attack_events) == 0:
            return None
        
        victim_scores = np.zeros(num_devices)
        total_attacks = 0
        
        for t, events in enumerate(attack_events):
            if not events:
                continue
            for event in events:
                if 'target' in event:
                    target = event['target']
                    if 0 <= target < num_devices:
                        attack_type = event.get('type', 'bad_mouthing')
                        severity = self.severity_map.get(attack_type, 0.5)
                        victim_scores[target] += severity
                        total_attacks += 1
        
        if total_attacks > 0:
            victim_scores = victim_scores / total_attacks
        
        return victim_scores
    
    def calculate_temporal_correlation(self, trust_evolution: np.ndarray, attack_events: List[List[Dict]]) -> Optional[np.ndarray]:
        """
        Calculate temporal correlation scores (M_12): Correlates trust drops with attack periods
        
        Formula: M_{i,12} = (T_i^(pre-attack) - T_i^(attack)) / (T_i^(pre-attack) + ε)
        
        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            attack_events: List of attack events per time step
            
        Returns:
            Temporal correlation scores, or None if no attacks
        """
        if not attack_events or len(attack_events) == 0:
            return None
        
        num_devices = trust_evolution.shape[1]
        num_time_steps = trust_evolution.shape[0]
        
        # Identify attack period
        attack_period_mask = np.array([len(events) > 0 for events in attack_events])
        if not np.any(attack_period_mask):
            return None
        
        attack_start = np.where(attack_period_mask)[0][0] if np.any(attack_period_mask) else num_time_steps // 2
        attack_end = np.where(attack_period_mask)[0][-1] + 1 if np.any(attack_period_mask) else num_time_steps
        
        temporal_scores = np.zeros(num_devices)
        epsilon = 1e-3
        
        for i in range(num_devices):
            # Pre-attack mean trust
            if attack_start > 0:
                pre_attack_trust = np.mean(trust_evolution[:attack_start, i])
            else:
                pre_attack_trust = trust_evolution[0, i]
            
            # Attack period mean trust
            if attack_end > attack_start:
                attack_trust = np.mean(trust_evolution[attack_start:attack_end, i])
            else:
                attack_trust = pre_attack_trust
            
            # Trust drop normalized by pre-attack trust
            if pre_attack_trust > epsilon:
                temporal_scores[i] = (pre_attack_trust - attack_trust) / (pre_attack_trust + epsilon)
            else:
                temporal_scores[i] = 0.0
        
        return temporal_scores
    
    def calculate_source_attribution(self, attack_events: List[List[Dict]], num_devices: int) -> Optional[np.ndarray]:
        """
        Calculate source attribution scores (M_13): Distinguishes attackers from victims
        
        Formula: M_{i,13} = M_{i,13}^(adversary) - α * M_{i,13}^(victim)
        where M_{i,13}^(adversary) = (1/(N-1)) * Σ_j I[attacks(i,j)] * frequency(i,j)
        and M_{i,13}^(victim) = (1/|A|) * Σ_a I[attacks(a,i)] * frequency(a,i)
        
        Args:
            attack_events: List of attack events per time step
            num_devices: Number of devices
            
        Returns:
            Source attribution scores, or None if no attacks
        """
        if not attack_events or len(attack_events) == 0:
            return None
        
        # Build attack frequency matrices
        out_degree = np.zeros(num_devices)  # How many devices this device attacks
        in_degree = np.zeros(num_devices)   # How many devices attack this device
        
        for t, events in enumerate(attack_events):
            if not events:
                continue
            for event in events:
                attacker = event.get('attacker', -1)
                target = event.get('target', -1)
                
                if 0 <= attacker < num_devices and 0 <= target < num_devices:
                    out_degree[attacker] += 1
                    in_degree[target] += 1
        
        # Normalize
        total_attacks = np.sum(out_degree)
        if total_attacks > 0:
            out_degree = out_degree / total_attacks
            in_degree = in_degree / total_attacks
        
        # Combined attribution score: adversary behavior weighted more than victim status
        alpha = 0.5
        attribution_scores = out_degree - alpha * in_degree
        
        return attribution_scores
    
    def calculate_behavioral_intent(self, trust_evolution: np.ndarray, attack_events: List[List[Dict]]) -> Optional[np.ndarray]:
        """
        Calculate behavioral intent scores (M_14): Distinguishes malicious intent from collateral damage
        
        Formula: M_{i,14} = β_1 * I_malicious(i) + β_2 * I_collateral(i) + β_3 * I_strategic(i)
        
        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            attack_events: List of attack events per time step
            
        Returns:
            Behavioral intent scores, or None if insufficient data
        """
        if trust_evolution.shape[0] < 5:  # Need sufficient time steps
            return None
        
        num_devices = trust_evolution.shape[1]
        intent_scores = np.zeros(num_devices)
        
        # Calculate trust deltas
        trust_deltas = np.diff(trust_evolution, axis=0)
        
        # For each device, calculate behavioral indicators
        for i in range(num_devices):
            device_series = trust_evolution[:, i]
            device_deltas = trust_deltas[:, i]
            
            # Strategic behavior: autocorrelation and predictability
            if len(device_series) > 1 and np.std(device_series) > 1e-6:
                # Autocorrelation (lag 1)
                autocorr = np.corrcoef(device_series[:-1], device_series[1:])[0, 1] if len(device_series) > 1 else 0.0
                if np.isnan(autocorr):
                    autocorr = 0.0
                
                # Predictability: inverse of variance in deltas
                delta_variance = np.var(device_deltas) if len(device_deltas) > 0 else 1.0
                series_variance = np.var(device_series)
                randomness = delta_variance / (series_variance + 1e-6)
                predictability = 1.0 - min(1.0, randomness)
                
                strategic = abs(autocorr) * predictability * (1.0 - min(1.0, randomness))
            else:
                strategic = 0.0
            
            # Malicious intent: based on attack events (if available)
            malicious = 0.0
            if attack_events:
                for events in attack_events:
                    for event in events:
                        if event.get('attacker') == i:
                            malicious += 0.1  # Increment for each attack performed
                malicious = min(1.0, malicious)
            
            # Collateral damage: based on being targeted (inverse of malicious)
            collateral = 0.0
            if attack_events:
                for events in attack_events:
                    for event in events:
                        if event.get('target') == i:
                            collateral += 0.1  # Increment for each attack received
                collateral = min(1.0, collateral)
            
            # Combined intent score
            beta_1, beta_2, beta_3 = 0.5, 0.2, 0.3
            intent_scores[i] = beta_1 * malicious + beta_2 * collateral + beta_3 * strategic
        
        return intent_scores
    
    def calculate_attack_intensity(self, attack_events: List[List[Dict]]) -> float:
        """
        Calculate attack intensity I_attack(t) for adaptive thresholding (Enhancement 6)
        
        Formula: I_attack(t) = |{a ∈ A : active(a, t)}| / |A| · Σ_a severity(a, t) / |A|
        
        Args:
            attack_events: List of attack events per time step
            
        Returns:
            Attack intensity in [0, 1]
        """
        if not attack_events or len(attack_events) == 0:
            return 0.0
        
        # Flatten all attack events
        all_events = []
        for events_at_t in attack_events:
            all_events.extend(events_at_t)
        
        if len(all_events) == 0:
            return 0.0
        
        # Get unique attackers
        attackers = set()
        total_severity = 0.0
        for event in all_events:
            attacker = event.get('attacker')
            if attacker is not None:
                attackers.add(attacker)
            severity = event.get('severity', 0.5)
            total_severity += severity
        
        num_attackers = len(attackers)
        if num_attackers == 0:
            return 0.0
        
        # Estimate total number of adversaries (if not available, use heuristic)
        # For calculation, we use the number of unique attackers we've seen
        avg_severity = total_severity / len(all_events) if len(all_events) > 0 else 0.5
        
        # Normalize: I_attack = (active_attackers / total_attackers) * avg_severity
        # Since we don't know total_attackers, we use a heuristic based on network size
        # For now, assume attackers are a subset of devices, use num_attackers as proxy
        intensity = (num_attackers / max(num_attackers * 2, 1)) * avg_severity
        
        return min(1.0, max(0.0, intensity))

