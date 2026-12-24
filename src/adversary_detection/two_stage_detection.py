#!/usr/bin/env python3
"""
Two-Stage Detection Pipeline (Enhancement 5)

This module implements the two-stage detection approach:
- Stage 1: Identify attack victims
- Stage 2: Detect adversaries among non-victims
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class TwoStageDetection:
    """Two-stage detection pipeline for separating victims from adversaries"""
    
    def __init__(self, config=None):
        """Initialize two-stage detection with configurable thresholds."""
        self.config = config
        # Default thresholds (can be overridden by config)
        self.victim_percentile = 75  # Top 25% for attack_victim
        self.temporal_percentile = 70  # Top 30% for temporal_correlation
        self.attribution_percentile = 20  # Bottom 20% for source_attribution
        
        if config is not None:
            two_stage_config = config.detection_algorithm_config.get('two_stage_detection', {})
            self.victim_percentile = two_stage_config.get('victim_percentile', self.victim_percentile)
            self.temporal_percentile = two_stage_config.get('temporal_percentile', self.temporal_percentile)
            self.attribution_percentile = two_stage_config.get('attribution_percentile', self.attribution_percentile)
    
    def identify_victims(self, criteria_scores: Dict[str, np.ndarray], num_devices: int, 
                        ground_truth: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Stage 1 of two-stage detection: identify ADVERSE-IMPACT devices.

        Per P20 Feedback (doc 40 §7) the features are AMBIGUOUS evidence; this
        stage must NOT claim intent. It flags devices showing observable adverse
        impact (neighborhood trust drop, self change-point) using ONLY runtime
        observable M' features. The intent decision is left to Stage 2 fusion.

        IMPORTANT: this method never reads privileged labels. `ground_truth` is
        used solely for optional evaluation logging.

        Args:
            criteria_scores: Dictionary of criteria scores (must contain mprime11..mprime14)
            num_devices: Number of devices
            ground_truth: Optional ground truth (evaluation logging only, NOT used in logic)

        Returns:
            Boolean mask (True = adverse-impact / reduced-in-score, False = otherwise)
        """
        impact_mask = np.zeros(num_devices, dtype=bool)

        has_m11 = 'mprime11' in criteria_scores
        has_m12 = 'mprime12' in criteria_scores
        has_m13 = 'mprime13' in criteria_scores
        has_m14 = 'mprime14' in criteria_scores

        if not (has_m11 or has_m12 or has_m13 or has_m14):
            # No observable M' features available: do not flag any device
            return impact_mask

        # Stage 1: adverse-impact evidence (trust deterioration among neighbors / self / asymmetry)
        # P24-0 audit: M′11, M′12, M′14 are all adverse-impact features. M′14 is victim-skewed
        # (P23 confirmed) and must NOT exclude devices from score reduction.
        potential_impact = np.zeros(num_devices, dtype=bool)
        if has_m11:
            theta = np.percentile(criteria_scores['mprime11'], self.victim_percentile)
            potential_impact |= criteria_scores['mprime11'] > theta
        if has_m12:
            theta = np.percentile(criteria_scores['mprime12'], self.temporal_percentile)
            potential_impact |= criteria_scores['mprime12'] > theta
        if has_m14:
            theta = np.percentile(criteria_scores['mprime14'], self.victim_percentile)
            potential_impact |= criteria_scores['mprime14'] > theta

        # Stage 2 input: devices with strong structural/intent-oriented pattern are NOT merely
        # impacted; exclude them from the reduced-score (victim) set so the fused score retains
        # their adversarial signal. P24-0 audit: only M′13 (interaction concentration) is
        # plausibly intent-oriented. M′14 is NOT — it is victim-skewed adverse-outcome evidence.
        intent_mask = np.zeros(num_devices, dtype=bool)
        if has_m13:
            theta = np.percentile(criteria_scores['mprime13'], 85)
            intent_mask |= criteria_scores['mprime13'] > theta

        impact_mask = potential_impact & ~intent_mask

        if ground_truth is not None:
            adversary_mask = ground_truth.astype(bool)
            false_impact = np.sum(impact_mask & adversary_mask)
            logger.info(f"Adverse-impact identification: {np.sum(impact_mask)} impacted, "
                        f"{false_impact} false positives (adversaries)")

        return impact_mask

