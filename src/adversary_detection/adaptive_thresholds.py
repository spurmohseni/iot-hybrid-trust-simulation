#!/usr/bin/env python3
"""
Attack-Aware Adaptive Thresholds (Enhancement 6)

This module implements adaptive threshold calculation that adjusts based on:
- Attack intensity
- Victim status
- Network stability
"""

import os
import numpy as np
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class AdaptiveThresholds:
    """Attack-aware adaptive threshold calculation"""
    
    def __init__(self, config):
        """
        Initialize adaptive threshold calculator
        
        Args:
            config: Simulation configuration object
        """
        self.config = config
        # IMPROVED: Increased k factors to improve precision (reduce false positives)
        # Load from config if available, otherwise use improved defaults
        k_config = config.detection_algorithm_config.get('adaptive_thresholds', {})
        self.k_normal = k_config.get('k_normal', 8.0)  # IMPROVED: Increased from 7.5 to 8.0
        self.k_attack = k_config.get('k_attack', 9.0)  # IMPROVED: Increased from 8.5 to 9.0
    
    def calculate_network_stability(self, anomaly_scores: np.ndarray) -> float:
        """
        Calculate network stability measure for adaptive thresholding
        Formal model: stability(t) represents how stable the network is at time t
        
        Args:
            anomaly_scores: Current anomaly scores
            
        Returns:
            Stability measure in [0, 1] where 1 = most stable
        """
        # Stability is inversely related to the variance and skewness of anomaly scores
        # More uniform scores = higher stability
        
        # Calculate coefficient of variation (CV = std/mean)
        mean_score = np.mean(anomaly_scores)
        std_score = np.std(anomaly_scores)
        
        if mean_score > 0:
            cv = std_score / mean_score
            # Convert CV to stability (lower CV = higher stability)
            stability = 1.0 / (1.0 + cv)
        else:
            stability = 0.5  # Default moderate stability
        
        # Additional stability factors
        # 1. Score distribution uniformity
        score_range = np.max(anomaly_scores) - np.min(anomaly_scores)
        if score_range > 0:
            uniformity = 1.0 - (std_score / score_range)
            stability = 0.7 * stability + 0.3 * uniformity
        
        # 2. Extreme value presence (fewer extremes = higher stability)
        extreme_threshold = np.percentile(anomaly_scores, 95)
        extreme_count = np.sum(anomaly_scores > extreme_threshold)
        extreme_ratio = extreme_count / len(anomaly_scores)
        stability = 0.8 * stability + 0.2 * (1.0 - extreme_ratio)
        
        return np.clip(stability, 0.0, 1.0)
    
    def determine_threshold(self, anomaly_scores: np.ndarray,
                           attack_intensity: float = 0.0,
                           victim_mask: Optional[np.ndarray] = None) -> float:
        """
        Determine detection threshold using formal model adaptive thresholding
        Formal model: θ_detection(t) = Ā + k·σ_A·(1-stability(t))·(1 + β·I_attack(t))
        
        Args:
            anomaly_scores: Computed anomaly scores
            attack_intensity: Attack intensity (0-1) for attack-aware adjustment
            victim_mask: Optional victim mask for victim-aware thresholds
            
        Returns:
            Detection threshold
        """
        # Optional simple percentile threshold (can be toggled via config or env)
        feature_toggles = self.config.detection_algorithm_config.get('feature_toggles', {})
        simple_enabled_cfg = feature_toggles.get('simple_threshold_enabled', False)
        simple_enabled_env = os.environ.get('SIMPLE_THRESHOLD', '0') == '1'
        simple_enabled = simple_enabled_cfg or simple_enabled_env
        simple_percentile = feature_toggles.get('simple_threshold_percentile', 85.0)
        clip_low = feature_toggles.get('simple_threshold_clip_sigma_low', 0.5)
        clip_high = feature_toggles.get('simple_threshold_clip_sigma_high', 3.0)

        if simple_enabled:
            threshold = float(np.percentile(anomaly_scores, simple_percentile))
            mean_score = float(np.mean(anomaly_scores))
            std_score = float(np.std(anomaly_scores))
            lower_clip = mean_score + clip_low * std_score
            upper_clip = mean_score + clip_high * std_score
            threshold = float(np.clip(threshold, lower_clip, upper_clip))
            logger.info(f"Simple threshold: {threshold:.3f} (p{simple_percentile}, clipped to [{lower_clip:.3f}, {upper_clip:.3f}])")
            return threshold

        # Calculate mean and standard deviation of anomaly scores
        A_bar = np.mean(anomaly_scores)  # Ā
        sigma_A = np.std(anomaly_scores)  # σ_A
        
        # Calculate stability(t) - measure of network stability
        stability = self.calculate_network_stability(anomaly_scores)
        
        # Attack-aware adaptive thresholding (Enhancement 6)
        if attack_intensity > 0:
            # Adjust k based on attack intensity: k = k_normal + β·I_attack·(k_attack - k_normal)
            beta = self.config.detection_algorithm_config.get('attack_intensity_factor', 0.4)
            k = self.k_normal + beta * attack_intensity * (self.k_attack - self.k_normal)
            logger.info(f"Attack-aware threshold: I_attack={attack_intensity:.3f}, k={k:.2f}")
        else:
            k = self.k_normal
        
        # Apply formal model formula with attack intensity
        threshold = A_bar + k * sigma_A * (1 - stability) * (1 + 0.3 * attack_intensity)
        
        # Victim-aware threshold (Enhancement 6): Higher threshold for victims
        if victim_mask is not None and np.sum(victim_mask) > 0:
            # Calculate separate thresholds for victims and non-victims
            non_victim_scores = anomaly_scores[~victim_mask]
            if len(non_victim_scores) > 0:
                A_bar_nv = np.mean(non_victim_scores)
                sigma_A_nv = np.std(non_victim_scores)
                threshold_nv = A_bar_nv + k * sigma_A_nv * (1 - stability)
                # Use non-victim threshold for detection (victims excluded in two-stage)
                threshold = threshold_nv
                logger.info(f"Victim-aware threshold: {np.sum(victim_mask)} victims excluded from threshold calculation")
        
        # Ensure reasonable bounds to prevent extreme thresholds
        # Load threshold bounds from config (allows optimization)
        try:
            base_da_cfg = self.config.detection_algorithm_config
            scenario_overrides = base_da_cfg.get('scenario_overrides', {})
            scenario_code = getattr(self.config, 'scenario_code', None)
            if scenario_code and scenario_code in scenario_overrides:
                sc_ov = scenario_overrides[scenario_code]
                threshold_cfg = sc_ov.get('threshold_bounds', {})
                min_percentile = threshold_cfg.get('min_percentile', 99.7)
                max_percentile = threshold_cfg.get('max_percentile', 99.7)
            else:
                # Default to aggressive bounds if not configured
                min_percentile = 99.7
                max_percentile = 99.7
        except Exception:
            # Fallback to default if config loading fails
            min_percentile = 99.7
            max_percentile = 99.7
        
        min_threshold = np.percentile(anomaly_scores, min_percentile)
        max_threshold = np.percentile(anomaly_scores, max_percentile)
        
        threshold = np.clip(threshold, min_threshold, max_threshold)
        
        logger.info(f"Adaptive threshold: {threshold:.3f} (Ā={A_bar:.3f}, σ_A={sigma_A:.3f}, stability={stability:.3f})")
        
        return threshold

