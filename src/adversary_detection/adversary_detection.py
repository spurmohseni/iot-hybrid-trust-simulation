#!/usr/bin/env python3
"""
Corrected Adversary Detection for IoT Trust Networks

This module implements mathematically correct adversary detection with proper
multi-criteria analysis, normalized scoring, and adaptive thresholds.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import os
import sys
# NetworkX import is handled by its own optional-dependency module

# Add project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import configuration and logging utilities
from config import SimulationConfig
try:
    from utils.logging_config import get_trust_logger
    logger = get_trust_logger()
except ImportError:
    import logging
    from utils.logging_config import get_logger
    logger = get_logger('AdversaryDetection')

# Import enhancement modules
# NOTE: the pre-repair privileged feature/graph modules are intentionally NOT imported
# here. They contain the PRE-REPAIR privileged implementation and must not participate
# in the production detector path (D22.1 quarantine).
from .two_stage_detection import TwoStageDetection
from .adaptive_thresholds import AdaptiveThresholds
from .runtime_observable_features import compute_observable_features

@dataclass
class DetectionResult:
    """Results of adversary detection analysis"""
    detected_indices: np.ndarray
    anomaly_scores: np.ndarray
    criteria_scores: Dict[str, np.ndarray]
    detection_threshold: float
    detection_rate: float
    performance_metrics: Dict[str, float] = None
    roc_curves: Dict[str, any] = None

class AdversaryDetection:
    """
    Mathematically correct implementation of adversary detection using
    multi-criteria analysis with normalized scoring:
    
    A_i = Σ_k w_k · φ_k(M_{i,k})
    where φ_k(x) = sigmoid((x - μ_k)/σ_k) for metric k
    """
    
    CROSS_LAYER_CRITERIA = (
        'hv_divergence_level',
        'hv_divergence_trend',
        'hv_slope_mismatch',
        'hv_correlation_gap',
        'layer_weighted_isolation',
    )
    
    def __init__(self, config: SimulationConfig, scenario_code: Optional[str] = None):
        """
        Initialize corrected adversary detection
        
        Args:
            config: Simulation configuration
        """
        self.config = config
        self.scenario_code = scenario_code
        self.target_rate = 0.25  # Target 25% detection rate
        self.adaptive_threshold = True
        
        # Criteria weights based on importance for adversary detection
        default_weights = {
            'trust_deviation': 0.35,
            'variance_anomaly': 0.25,
            'trend_decline': 0.25,
            'peer_isolation': 0.15
        }
        try:
            base_da_cfg = config.detection_algorithm_config
            # Start from base weights
            self.criteria_weights = dict(base_da_cfg.get('detection_weights', default_weights))
            # Apply scenario-specific overrides when available
            scenario_overrides = base_da_cfg.get('scenario_overrides', {})
            if self.scenario_code and self.scenario_code in scenario_overrides:
                sc_ov = scenario_overrides[self.scenario_code]
                if 'detection_weights' in sc_ov:
                    self.criteria_weights.update(sc_ov['detection_weights'])
        except Exception:
            self.criteria_weights = default_weights
        
        # Ensure cross-layer features exist in weight dictionary (default to zero when unused)
        for feature_name in self.CROSS_LAYER_CRITERIA:
            self.criteria_weights.setdefault(feature_name, 0.0)
        
        # Detection parameters
        self.min_detection_rate = 0.05  # Minimum 5% detection
        self.max_detection_rate = 0.4   # Maximum 40% detection
        
        # Initialize enhancement modules
        # D22.1: the pre-repair privileged modules are NOT instantiated here
        # (quarantined pre-repair privileged implementation).
        self.two_stage_detection = TwoStageDetection(config)
        self.adaptive_thresholds = AdaptiveThresholds(config)
        
        logger.info(f"Initialized AdversaryDetection with target rate {self.target_rate:.1%}")
    
    def detect_adversaries(self, 
                          trust_evolution: np.ndarray, 
                          device_relationships: Optional[np.ndarray] = None,
                          ground_truth: Optional[np.ndarray] = None,
                          horizontal_trust: Optional[np.ndarray] = None,
                          vertical_trust: Optional[np.ndarray] = None,
                          attack_events: Optional[List[List[Dict]]] = None,
                          interaction_events: Optional[List[Dict]] = None,
                          random_state: Optional[int] = None) -> DetectionResult:
        """
        Detect adversaries using multi-criteria analysis.

        PROVENANCE CONTRACT (D22): detection logic must use ONLY runtime-observable
        quantities (trust T, observable interaction graph G, QoS Q). The
        `attack_events` / `ground_truth` arguments are accepted only for *evaluation*
        (computing AUC/precision/recall after detection) and MUST NOT influence
        criteria scores, thresholds, or the two-stage split.

        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            device_relationships: Optional relationship matrix [num_devices x num_devices]
            ground_truth: Optional ground truth adversary labels for validation ONLY
            horizontal_trust: Optional horizontal trust evolution for cross-layer metrics
            vertical_trust: Optional vertical trust evolution for cross-layer metrics
            attack_events: Accepted for backward compatibility; MUST NOT be used in
                           detection logic (privileged ground truth). Ignored here.
            interaction_events: Ordinary observed peer interactions
                                [{"time", "source", "target"}, ...] for M'11-M'14.
            random_state: Optional seed for stochastic calibration steps

        Returns:
            DetectionResult with detected adversaries and analysis
        """
        if attack_events is not None:
            logger.warning(
                "detect_adversaries received attack_events; per D22 these are "
                "privileged ground truth and are IGNORED by detection logic."
            )
        num_devices = trust_evolution.shape[1]
        logger.info(f"Starting adversary detection for {num_devices} devices")

        # Calculate detection criteria (observable features only)
        criteria_scores = self._calculate_detection_criteria(
            trust_evolution,
            device_relationships,
            ground_truth,
            horizontal_trust,
            vertical_trust,
            interaction_events
        )
        
        # Two-stage detection: Stage 1 - Identify victims
        victim_mask = None
        # Two-stage detection can be toggled off via config or environment
        two_stage_cfg = self.config.detection_algorithm_config.get('two_stage_detection', {})
        two_stage_enabled_cfg = two_stage_cfg.get('enabled', True)
        two_stage_enabled_env = os.environ.get('DISABLE_TWO_STAGE', '0') != '1'
        two_stage_enabled = two_stage_enabled_cfg and two_stage_enabled_env

        if two_stage_enabled and interaction_events is not None and len(interaction_events) > 0:
            # Stage 1 (adverse-impact evidence) uses ONLY observable M' features.
            # ground_truth is only passed for evaluation/comparison logging, not used
            # in detection logic.
            victim_mask = self.two_stage_detection.identify_victims(criteria_scores, num_devices, ground_truth=ground_truth)
            logger.info(f"Stage 1: Identified {np.sum(victim_mask)} impacted devices out of {num_devices} devices (two-stage enabled)")
        else:
            if not two_stage_enabled:
                logger.info("Two-stage detection disabled (config or env DISABLE_TWO_STAGE=1)")
        
        # Compute combined anomaly scores (with victim exclusion if two-stage enabled)
        anomaly_scores = self._compute_anomaly_scores(criteria_scores, victim_mask)
        
        # Enable calibration either via config flag or environment variable
        cfg_calibrate = bool(self.config.detection_algorithm_config.get('calibrate_thresholds', False))
        env_calibrate = bool(os.environ.get('CALIBRATE_THRESHOLDS') == '1')
        calibrate = (cfg_calibrate or env_calibrate) and (ground_truth is not None)
        rng = np.random.default_rng(random_state)
        if calibrate:
            # Validation/Test split calibration using Youden's J
            indices = rng.permutation(num_devices)
            split = num_devices // 2
            val_idx, test_idx = indices[:split], indices[split:]
            thr = self._threshold_by_youden(anomaly_scores[val_idx], ground_truth[val_idx])
            detection_threshold = float(thr)
            detected_full = anomaly_scores > detection_threshold
            detection_rate = np.sum(detected_full) / num_devices
            # Evaluate on test subset only
            detected_test = anomaly_scores[test_idx] > detection_threshold
            performance_metrics = self._calculate_performance_metrics(detected_test, ground_truth[test_idx])
            roc_curves = self.generate_roc_curves(anomaly_scores[test_idx], ground_truth[test_idx])
            detected_adversaries = detected_full
        else:
            # Determine detection threshold from the score distribution only (D22: no
            # privileged attack_intensity). The adaptive module falls back to a
            # leakage-free quantile/stability-based threshold when attack_intensity=0.
            detection_threshold = self.adaptive_thresholds.determine_threshold(
                anomaly_scores,
                attack_intensity=0.0,
                victim_mask=victim_mask
            )

            detected_adversaries = anomaly_scores > detection_threshold
            detection_rate = np.sum(detected_adversaries) / num_devices
            performance_metrics = None
            roc_curves = None
            if ground_truth is not None:
                performance_metrics = self._calculate_performance_metrics(detected_adversaries, ground_truth)
                roc_curves = self.generate_roc_curves(anomaly_scores, ground_truth)
        
        result = DetectionResult(
            detected_indices=np.where(detected_adversaries)[0],
            anomaly_scores=anomaly_scores,
            criteria_scores=criteria_scores,
            detection_threshold=detection_threshold,
            detection_rate=detection_rate,
            performance_metrics=performance_metrics
        )
        
        # Add ROC curves to result if available
        if roc_curves is not None:
            result.roc_curves = roc_curves
        
        logger.info(f"Detection completed: {len(result.detected_indices)} adversaries detected "
                   f"({detection_rate:.1%})")
        
        return result
    
    def _calculate_detection_criteria(self, 
                                    trust_evolution: np.ndarray,
                                    device_relationships: Optional[np.ndarray],
                                    ground_truth: Optional[np.ndarray] = None,
                                    horizontal_trust: Optional[np.ndarray] = None,
                                    vertical_trust: Optional[np.ndarray] = None,
                                    interaction_events: Optional[List[Dict]] = None) -> Dict[str, np.ndarray]:
        """Calculate normalized detection criteria scores"""
        num_devices = trust_evolution.shape[1]
        criteria_scores = {}
        
        # 1. Trust Deviation Analysis
        logger.info("Calculating trust deviation scores...")
        final_trust = trust_evolution[-1]
        trust_mean, trust_std = np.mean(final_trust), np.std(final_trust)
        
        # Devices with significantly lower trust are suspicious
        deviation_threshold = trust_mean - 2 * trust_std
        criteria_scores['trust_deviation'] = self._sigmoid_normalize(
            final_trust, deviation_threshold, trust_std, invert=True
        )
        
        # 2. Variance Anomaly Analysis
        logger.info("Calculating variance anomaly scores...")
        trust_variance = np.var(trust_evolution, axis=0)
        var_mean, var_std = np.mean(trust_variance), np.std(trust_variance)
        
        # High variance indicates unstable/adversarial behavior
        variance_threshold = var_mean + 1.5 * var_std
        criteria_scores['variance_anomaly'] = self._sigmoid_normalize(
            trust_variance, variance_threshold, var_std
        )
        
        # 3. Trust Trend Analysis
        logger.info("Calculating trust trend scores...")
        trust_trends = np.array([
            np.polyfit(range(len(trust_evolution)), trust_evolution[:, i], 1)[0]
            for i in range(num_devices)
        ])
        
        # Declining trust trends are suspicious
        trend_threshold = np.percentile(trust_trends, 10)  # Bottom 10%
        criteria_scores['trend_decline'] = self._sigmoid_normalize(
            trust_trends, trend_threshold, np.std(trust_trends), invert=True
        )
        
        # 4. Peer Isolation Analysis
        logger.info("Calculating peer isolation scores...")
        if device_relationships is not None:
            isolation_scores = self._calculate_peer_isolation(final_trust, device_relationships)
        else:
            # Use trust-based relationships if no explicit relationships provided
            isolation_scores = self._calculate_trust_based_isolation(final_trust)
        
        # Store raw peer isolation for analysis
        criteria_scores['peer_isolation_raw'] = isolation_scores
        
        isolation_mean, isolation_std = np.mean(isolation_scores), np.std(isolation_scores)
        criteria_scores['peer_isolation'] = self._sigmoid_normalize(
            isolation_scores, isolation_mean + isolation_std, isolation_std
        )
        
        # 4b. Layer-conditional isolation (requires vertical trust)
        cross_layer_inputs_available = (
            horizontal_trust is not None and
            vertical_trust is not None and
            horizontal_trust.shape == trust_evolution.shape and
            vertical_trust.shape == trust_evolution.shape
        )
        
        if cross_layer_inputs_available:
            logger.info("Computing cross-layer divergence and inconsistency metrics...")
            # FIX: Use normalized divergence instead of absolute divergence
            # This accounts for the fact that normal devices operate in higher trust ranges
            # Normalized divergence = |H - V| / (avg_trust + epsilon)
            hv_divergence_absolute = np.abs(horizontal_trust - vertical_trust)
            avg_trust = (horizontal_trust + vertical_trust) / 2.0
            # Add small epsilon to avoid division by zero, but use small value to preserve sensitivity
            epsilon = 1e-3
            hv_divergence_normalized = hv_divergence_absolute / (avg_trust + epsilon)
            divergence_level = np.mean(hv_divergence_normalized, axis=0)
            level_threshold = np.percentile(divergence_level, 75)
            criteria_scores['hv_divergence_level'] = self._sigmoid_normalize(
                divergence_level,
                np.median(divergence_level),
                np.std(divergence_level),
                invert=True
            )
            
            # Use normalized divergence for trend calculation as well
            divergence_trend = np.array([
                self._linear_slope(hv_divergence_normalized[:, i])
                for i in range(num_devices)
            ])
            # Scale by number of time steps to get total change over simulation (more interpretable)
            num_time_steps = hv_divergence_normalized.shape[0]
            divergence_trend_scaled = divergence_trend * num_time_steps
            
            # Store raw divergence trend for analysis (positive = increasing divergence = suspicious)
            # For criteria score, use sigmoid normalization where higher trend = higher suspicion
            trend_threshold = np.percentile(divergence_trend_scaled, 75)  # Use 75th percentile as threshold
            criteria_scores['hv_divergence_trend'] = self._sigmoid_normalize(
                divergence_trend_scaled,
                trend_threshold,
                np.std(divergence_trend_scaled),
                invert=False  # Higher trend = more suspicious, so don't invert
            )
            # Store scaled values for analysis (more interpretable than per-step slopes)
            criteria_scores['hv_divergence_trend_raw'] = divergence_trend_scaled
            
            horizontal_slopes = np.array([
                self._linear_slope(horizontal_trust[:, i])
                for i in range(num_devices)
            ])
            vertical_slopes = np.array([
                self._linear_slope(vertical_trust[:, i])
                for i in range(num_devices)
            ])
            slope_difference = np.abs(horizontal_slopes - vertical_slopes)
            # Scale by number of time steps to get total difference over simulation (more interpretable)
            num_time_steps = horizontal_trust.shape[0]
            slope_difference_scaled = slope_difference * num_time_steps
            
            # Store raw slope mismatch for analysis
            # For criteria score, use sigmoid normalization where higher mismatch = higher suspicion
            slope_threshold = np.percentile(slope_difference_scaled, 75)  # Use 75th percentile as threshold
            criteria_scores['hv_slope_mismatch'] = self._sigmoid_normalize(
                slope_difference_scaled,
                slope_threshold,
                np.std(slope_difference_scaled),
                invert=False  # Higher mismatch = more suspicious, so don't invert
            )
            # Store scaled values for analysis (more interpretable than per-step differences)
            criteria_scores['hv_slope_mismatch_raw'] = slope_difference_scaled
            
            hv_correlations = []
            for i in range(num_devices):
                series_h = horizontal_trust[:, i]
                series_v = vertical_trust[:, i]
                if np.std(series_h) < 1e-6 or np.std(series_v) < 1e-6:
                    corr = 1.0
                else:
                    corr = np.corrcoef(series_h, series_v)[0, 1]
                    if np.isnan(corr):
                        corr = 1.0
                hv_correlations.append(corr)
            hv_correlations = np.clip(np.array(hv_correlations), -1.0, 1.0)
            correlation_gap = 1.0 - ((hv_correlations + 1.0) / 2.0)
            correlation_threshold = np.median(correlation_gap)
            criteria_scores['hv_correlation_gap'] = self._sigmoid_normalize(
                correlation_gap,
                correlation_threshold,
                np.std(correlation_gap),
                invert=True
            )
            
            vertical_final = np.clip(vertical_trust[-1], 0.0, 1.0)
            attenuation = (1.0 - vertical_final) ** 2
            layer_weighted_isolation = isolation_scores * attenuation
            # Store raw layer-weighted isolation for analysis
            criteria_scores['layer_weighted_isolation_raw'] = layer_weighted_isolation
            lwi_threshold = np.percentile(layer_weighted_isolation, 75)
            criteria_scores['layer_weighted_isolation'] = self._sigmoid_normalize(
                layer_weighted_isolation, lwi_threshold, np.std(layer_weighted_isolation)
            )
            # Store raw divergence level for analysis (normalized version)
            criteria_scores['hv_divergence_level_raw'] = divergence_level
            # Also store absolute divergence for comparison
            criteria_scores['hv_divergence_level_absolute'] = np.mean(hv_divergence_absolute, axis=0)
        else:
            if horizontal_trust is None or vertical_trust is None:
                logger.debug("Cross-layer trust inputs not provided; skipping joint divergence features.")
            else:
                logger.warning(
                    "Cross-layer trust shapes mismatch (%s vs %s / %s); skipping joint divergence features.",
                    trust_evolution.shape,
                    getattr(horizontal_trust, 'shape', None),
                    getattr(vertical_trust, 'shape', None)
                )
        
        # 5. Coordination Metric (for S4: distinguishes adversarial collusion from random malfunction)
        logger.info("Calculating coordination scores...")
        coordination_scores = self._calculate_coordination_metric(trust_evolution)
        coord_mean, coord_std = np.mean(coordination_scores), np.std(coordination_scores)
        # High coordination indicates adversarial collusion (not malfunction)
        criteria_scores['coordination'] = self._sigmoid_normalize(
            coordination_scores, coord_mean + coord_std * 0.5, coord_std
        )
        
        # 6. Variance Signature (distinguishes strategic variance from random variance)
        logger.info("Calculating variance signature scores...")
        variance_signature = self._calculate_variance_signature(trust_evolution)
        vs_mean, vs_std = np.mean(variance_signature), np.std(variance_signature)
        # Strategic variance (adversarial) vs. random variance (malfunctioning)
        criteria_scores['variance_signature'] = self._sigmoid_normalize(
            variance_signature, vs_mean + vs_std * 0.3, vs_std
        )
        
        # 7-10. Attack-Aware Features (if attack events available)
        # 7-10. Repaired runtime-observable features M'11-M'14 (P21-B, D22-compliant)
        # Computed from T and the observable interaction graph G ONLY. No attack_events.
        if interaction_events is not None and len(interaction_events) > 0:
            logger.info("Calculating runtime-observable M'11-M'14 features (no privileged data)...")
            mp = compute_observable_features(
                trust_evolution,
                interaction_events,
                num_devices,
                num_time_steps=trust_evolution.shape[0],
            )
            for key in ('mprime11', 'mprime12', 'mprime13', 'mprime14'):
                vals = mp[key]
                v_mean, v_std = np.mean(vals), np.std(vals)
                criteria_scores[key] = self._sigmoid_normalize(
                    vals, v_mean + 0.5 * v_std, v_std
                )
            # Persist raw per-time matrices for sanity/redundancy analysis (P23)
            self._last_mprime_raw = mp
        
        # Log criteria statistics
        for criterion, scores in criteria_scores.items():
            if not hasattr(scores, 'mean'):
                continue  # skip non-array diagnostic payloads
            logger.info(f"  {criterion}: mean={scores.mean():.3f}, std={scores.std():.3f}, "
                        f"range=[{scores.min():.3f}, {scores.max():.3f}]")
        
        # DETAILED LOGGING: Log top 5 devices by each criterion (if ground truth available)
        if ground_truth is not None:
            for criterion, scores in criteria_scores.items():
                if not hasattr(scores, 'mean'):
                    continue
                top_5_indices = np.argsort(scores)[-5:][::-1]
                top_5_gt = ["ADV" if ground_truth[i] else "NRM" for i in top_5_indices]
                top_5_scores = scores[top_5_indices]
                logger.debug(f"  {criterion} TOP 5: indices={top_5_indices.tolist()}, "
                           f"GT={top_5_gt}, scores={top_5_scores.tolist()}")
        
        return criteria_scores
    
    def _sigmoid_normalize(self, values: np.ndarray, threshold: float, scale: float, 
                          invert: bool = False) -> np.ndarray:
        """
        Normalize values using sigmoid function
        
        Args:
            values: Input values to normalize
            threshold: Threshold for sigmoid center
            scale: Scale parameter for sigmoid steepness
            invert: Whether to invert the sigmoid (for negative indicators)
            
        Returns:
            Normalized scores in [0, 1] range
        """
        # Prevent division by zero
        scale = max(scale, 1e-6)
        
        # Apply sigmoid normalization
        normalized = 1 / (1 + np.exp(-(values - threshold) / scale))
        
        # Invert if needed (for indicators where lower values are more suspicious)
        if invert:
            normalized = 1 - normalized
        
        return normalized

    def _calculate_peer_isolation(self, trust_values: np.ndarray, 
                                 relationships: np.ndarray) -> np.ndarray:
        """
        Calculate peer isolation scores using trust-similarity-based method.
        
        MANUSCRIPT FORMULA (proposed_approach.tex, line 178):
        M_{i,4} = 1 - similar_trust_devices_i/(total_devices - 1) + α·(1 - T_i)
        where α = 0.2 and similar devices have |T_j - T_i| < 0.15
        
        This trust-similarity-based formulation provides better discriminatory power than
        connection-count-based approaches by identifying devices with similar trust
        characteristics as trusted peers.
        
        Args:
            trust_values: Current trust values for all devices
            relationships: Relationship matrix [num_devices x num_devices] (used for context)
            
        Returns:
            Isolation scores for each device (0 = well-connected, 1 = isolated)
        """
        num_devices = len(trust_values)
        isolation_scores = np.zeros(num_devices)
        
        # Trust similarity threshold: devices within this range are considered "similar"
        # This is adaptive based on the device's own trust level
        similarity_threshold = 0.15  # Devices within 0.15 trust units are similar
        
        for i in range(num_devices):
            device_trust = trust_values[i]
            
            # Find devices with similar trust levels (within threshold)
            # Similar devices are those that would naturally trust each other
            trust_differences = np.abs(trust_values - device_trust)
            similar_devices = trust_differences < similarity_threshold
            similar_devices[i] = False  # Exclude self
            
            # Count similar devices (these are the "trusted peers")
            num_similar = np.sum(similar_devices)
            total_other_devices = num_devices - 1
            
            if total_other_devices == 0:
                isolation_scores[i] = 1.0  # Only one device, completely isolated
            else:
                # MANUSCRIPT FORMULA (proposed_approach.tex, line 178):
                # M_{i,4} = 1 - similar_trust_devices_i/(total_devices - 1) + α·(1 - T_i)
                # where α = 0.2 and similar devices have |T_j - T_i| < 0.15
                isolation_ratio = num_similar / total_other_devices
                base_isolation = 1.0 - isolation_ratio
                
                # Additive trust-level weighting factor (α = 0.2)
                trust_isolation_factor = 0.2 * (1.0 - device_trust)
                
                # Final isolation score (additive, not weighted combination)
                isolation_scores[i] = base_isolation + trust_isolation_factor
                
                # Ensure isolation is in valid range [0, 1]
                isolation_scores[i] = np.clip(isolation_scores[i], 0.0, 1.0)
        
        return isolation_scores
    
    def _calculate_coordination_metric(self, trust_evolution: np.ndarray) -> np.ndarray:
        """
        Calculate coordination metric to distinguish adversarial collusion from random malfunction.
        
        Adversarial devices show coordinated trust changes (high correlation with other adversaries).
        Malfunctioning devices show random variance (low correlation with other devices).
        
        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            
        Returns:
            Coordination scores for each device (higher = more coordinated = more adversarial)
        """
        num_devices = trust_evolution.shape[1]
        coordination_scores = np.zeros(num_devices)
        
        # Calculate trust change deltas per time step
        trust_deltas = np.diff(trust_evolution, axis=0)  # [time_steps-1 x num_devices]
        
        if trust_deltas.shape[0] < 2:
            # Not enough data for coordination analysis
            return coordination_scores
        
        # For each device, calculate correlation with all other devices
        for i in range(num_devices):
            device_deltas = trust_deltas[:, i]
            
            # Safety check: ensure device_deltas is not empty
            if len(device_deltas) == 0 or np.std(device_deltas) <= 1e-6:
                coordination_scores[i] = 0.0
                continue
            
            # Calculate correlation with all other devices
            correlations = []
            for j in range(num_devices):
                if i != j:
                    other_deltas = trust_deltas[:, j]
                    # Safety check: ensure other_deltas is not empty and has variance
                    if len(other_deltas) > 0 and np.std(other_deltas) > 1e-6:
                        try:
                            corr = np.corrcoef(device_deltas, other_deltas)[0, 1]
                            if not np.isnan(corr):
                                correlations.append(abs(corr))  # Use absolute correlation
                        except (ValueError, np.linalg.LinAlgError):
                            # Skip if correlation calculation fails
                            continue
            
            # Coordination score = mean of positive correlations
            # High coordination indicates adversarial collusion
            if len(correlations) > 0:
                coordination_scores[i] = np.mean(correlations)
            else:
                coordination_scores[i] = 0.0
        
        return coordination_scores
    
    def _calculate_variance_signature(self, trust_evolution: np.ndarray) -> np.ndarray:
        """
        Calculate variance signature to distinguish strategic (adversarial) from random (malfunction) variance.
        
        Adversarial devices show strategic variance patterns (controlled timing, specific patterns).
        Malfunctioning devices show random variance (high entropy, unpredictable patterns).
        
        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            
        Returns:
            Variance signature scores (higher = more strategic = more adversarial)
        """
        num_devices = trust_evolution.shape[1]
        variance_signature_scores = np.zeros(num_devices)
        
        for i in range(num_devices):
            device_trust_series = trust_evolution[:, i]
            
            # Calculate variance
            variance = np.var(device_trust_series)
            
            # Calculate autocorrelation (strategic patterns show higher autocorrelation)
            if len(device_trust_series) > 1:
                autocorr = np.corrcoef(device_trust_series[:-1], device_trust_series[1:])[0, 1]
                if np.isnan(autocorr):
                    autocorr = 0.0
            else:
                autocorr = 0.0
            
            # Calculate predictability (lower entropy = more strategic)
            # Use approximate entropy as a measure of randomness
            if len(device_trust_series) > 10:
                # Simple entropy approximation: measure of distribution spread
                hist, _ = np.histogram(device_trust_series, bins=min(10, len(device_trust_series)//2))
                hist = hist[hist > 0]  # Remove zeros
                if len(hist) > 0:
                    entropy = -np.sum((hist / len(device_trust_series)) * np.log2(hist / len(device_trust_series)))
                    predictability = 1.0 / (1.0 + entropy)  # Higher predictability = more strategic
                else:
                    predictability = 0.0
            else:
                predictability = 0.5  # Default moderate predictability
            
            # Combine metrics: strategic variance = high variance + high autocorr + high predictability
            # Normalize each component to [0, 1] range
            norm_variance = min(1.0, variance / 0.1) if variance > 0 else 0.0  # Scale variance
            norm_autocorr = (autocorr + 1) / 2  # Map [-1, 1] to [0, 1]
            
            # Variance signature = weighted combination
            variance_signature_scores[i] = 0.4 * norm_variance + 0.3 * norm_autocorr + 0.3 * predictability
        
        return variance_signature_scores
    
    def _calculate_trust_based_isolation(self, trust_values: np.ndarray) -> np.ndarray:
        """
        Calculate isolation scores based on manuscript formula when no relationship matrix is available.
        
        MANUSCRIPT FORMULA (proposed_approach.tex, line 178):
        M_{i,4} = 1 - similar_trust_devices_i/(total_devices - 1) + α·(1 - T_i)
        where α = 0.2 and similar devices have |T_j - T_i| < 0.15
        
        Args:
            trust_values: Current trust values for all devices
            
        Returns:
            Isolation scores for each device
        """
        num_devices = len(trust_values)
        isolation_scores = np.zeros(num_devices)
        
        # Trust similarity threshold from manuscript: |T_j - T_i| < 0.15
        similarity_threshold = 0.15  # From manuscript (proposed_approach.tex, line 178)
        alpha = 0.2  # Trust-level weighting factor from manuscript
        
        for i in range(num_devices):
            device_trust = trust_values[i]
            
            # Find devices with similar trust levels
            trust_differences = np.abs(trust_values - device_trust)
            similar_devices = trust_differences < similarity_threshold
            similar_devices[i] = False  # Exclude self
            
            num_similar = np.sum(similar_devices)
            total_other_devices = num_devices - 1
            
            if total_other_devices == 0:
                isolation_scores[i] = 1.0  # Completely isolated (only device)
            else:
                # MANUSCRIPT FORMULA: M_{i,4} = 1 - similar_trust_devices_i/(total_devices - 1) + α·(1 - T_i)
                isolation_ratio = num_similar / total_other_devices
                base_isolation = 1.0 - isolation_ratio
                
                # Additive trust-level weighting factor (α = 0.2)
                trust_isolation_factor = alpha * (1.0 - device_trust)
                
                # Final isolation score (additive, not weighted combination)
                isolation_scores[i] = base_isolation + trust_isolation_factor
                
                # Ensure isolation is in valid range [0, 1]
                isolation_scores[i] = np.clip(isolation_scores[i], 0.0, 1.0)
        
        return isolation_scores

    def _compute_anomaly_scores(self, criteria_scores: Dict[str, np.ndarray], 
                                victim_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute combined anomaly scores using weighted criteria
        
        Args:
            criteria_scores: Dictionary of normalized criteria scores
            victim_mask: Optional boolean mask for two-stage detection (True = victim, excluded from scoring)
            
        Returns:
            Combined anomaly scores for each device
        """
        num_devices = len(next(iter(criteria_scores.values())))
        anomaly_scores = np.zeros(num_devices)
        
        # Ensure supplementary criteria have weights (if not explicitly set in config)
        # These are supplementary features primarily for S4 adversarial scenarios
        # They help distinguish adversarial collusion from random malfunction
        if 'coordination' not in self.criteria_weights:
            self.criteria_weights['coordination'] = 0.0  # Default to 0 if not configured
        if 'variance_signature' not in self.criteria_weights:
            self.criteria_weights['variance_signature'] = 0.0  # Default to 0 if not configured
        
        # Repaired runtime-observable feature weights M'11-M'14 (D22-compliant).
        # All four are treated as AMBIGUOUS evidence; the two-stage fusion (not any
        # single feature) carries the malicious-intent claim (per P20 Feedback §7).
        mprime_config = self.config.detection_algorithm_config.get('observable_feature_weights', {})
        mprime_weights = {
            'mprime11': mprime_config.get('mprime11', 0.10),
            'mprime12': mprime_config.get('mprime12', 0.08),
            'mprime13': mprime_config.get('mprime13', 0.12),
            'mprime14': mprime_config.get('mprime14', 0.10),
        }
        if mprime_config:
            logger.info(f"Using M' feature weights from config: {mprime_weights}")
        
        # Normalize weights to sum to 1.0 if they exceed 1.0
        # This ensures weights are properly normalized while preserving relative importance
        total_weight = sum(self.criteria_weights.values())
        if total_weight > 1.0:
            logger.warning(f"Detection weights sum to {total_weight:.3f} > 1.0, normalizing to 1.0")
            self.criteria_weights = {k: v / total_weight for k, v in self.criteria_weights.items()}
        elif total_weight < 0.99:  # Allow small floating point errors
            logger.warning(f"Detection weights sum to {total_weight:.3f} < 1.0, this may reduce detection sensitivity")
        
        # Compute base anomaly scores (trust-based criteria)
        for criterion, scores in criteria_scores.items():
            if criterion in mprime_weights:
                continue  # Handle repaired observable features separately
            if criterion.startswith('_'):
                continue  # Raw debug/diagnostic payloads
            weight = self.criteria_weights.get(criterion, 0.0)
            anomaly_scores += weight * scores
        
        # Add repaired runtime-observable features (if available). These are ambiguous
        # evidence; each contributes positively to the anomaly score and the two-stage
        # reduction below lowers scores for devices flagged as merely impacted.
        for key, weight in mprime_weights.items():
            if key in criteria_scores:
                anomaly_scores += weight * criteria_scores[key]
        
        # Two-stage detection: reduce scores for victims (instead of zeroing out completely)
        # CRITICAL FIX: Use reduction factor instead of zeroing to preserve some signal
        if victim_mask is not None and np.sum(victim_mask) > 0:
            # Get victim reduction factor from config (default: 0.1 = reduce to 10% of original score)
            victim_reduction_factor = self.config.detection_algorithm_config.get('two_stage_detection', {}).get(
                'victim_reduction_factor', 0.1
            )
            # Apply reduction factor to victims (they still have scores, just much lower)
            anomaly_scores[victim_mask] *= victim_reduction_factor
            logger.info(f"Two-stage detection: Reduced scores for {np.sum(victim_mask)} victims by factor {victim_reduction_factor:.2f}")
        
        logger.info(f"Anomaly scores: mean={anomaly_scores.mean():.3f}, "
                   f"std={anomaly_scores.std():.3f}, range=[{anomaly_scores.min():.3f}, {anomaly_scores.max():.3f}]")
        
        return anomaly_scores
    
    def _linear_slope(self, series: np.ndarray) -> float:
        """Compute linear trend slope for a time series using least squares."""
        if series.ndim != 1 or len(series) < 2:
            return 0.0
        if np.allclose(series, series[0]):
            return 0.0
        x = np.arange(len(series))
        A = np.vstack([x, np.ones_like(x)]).T
        slope, _ = np.linalg.lstsq(A, series, rcond=None)[0]
        return float(slope)

    def _determine_threshold(self, anomaly_scores: np.ndarray, 
                            attack_events: Optional[List[List[Dict]]] = None,
                            victim_mask: Optional[np.ndarray] = None) -> float:
        """
        Determine detection threshold using formal model adaptive thresholding
        Delegates to AdaptiveThresholds module.
        
        Args:
            anomaly_scores: Computed anomaly scores
            attack_events: Optional attack timeline for attack-aware thresholds
            victim_mask: Optional victim mask for victim-aware thresholds
            
        Returns:
            Detection threshold
        """
        if self.adaptive_threshold:
            # D22: threshold must NOT depend on privileged attack_events. Use a
            # score-distribution-based adaptive threshold (attack_intensity=0).
            threshold = self.adaptive_thresholds.determine_threshold(
                anomaly_scores,
                attack_intensity=0.0,
                victim_mask=victim_mask
            )
        else:
            # Use statistical threshold (mean + 2*std)
            threshold = np.mean(anomaly_scores) + 2 * np.std(anomaly_scores)
            logger.info(f"Statistical threshold: {threshold:.3f}")
        
        return threshold
    

    def _threshold_by_youden(self, scores: np.ndarray, y_true: np.ndarray) -> float:
        """Choose threshold maximizing Youden's J (TPR - FPR)."""
        try:
            fpr, tpr, thr = roc_curve(y_true.astype(int), scores)
            j = tpr - fpr
            idx = int(np.argmax(j))
            return float(thr[idx])
        except Exception:
            # Fallback to adaptive threshold if ROC fails
            return float(self._determine_threshold(scores))

    def _calculate_performance_metrics(self, detected: np.ndarray, 
                                     ground_truth: np.ndarray) -> Dict[str, float]:
        """
        Calculate performance metrics against ground truth
        
        Args:
            detected: Boolean array of detected adversaries
            ground_truth: Boolean array of actual adversaries
            
        Returns:
            Dictionary of performance metrics
        """
        # Convert to boolean arrays if needed
        detected = detected.astype(bool)
        ground_truth = ground_truth.astype(bool)
        
        # Calculate confusion matrix elements
        true_positives = np.sum(detected & ground_truth)
        false_positives = np.sum(detected & ~ground_truth)
        true_negatives = np.sum(~detected & ~ground_truth)
        false_negatives = np.sum(~detected & ground_truth)
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (true_positives + true_negatives) / len(detected)
        
        metrics = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': accuracy,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'true_negatives': true_negatives,
            'false_negatives': false_negatives
        }
        
        logger.info(f"Performance metrics: Precision={precision:.3f}, Recall={recall:.3f}, "
                   f"F1={f1_score:.3f}, Accuracy={accuracy:.3f}")
        
        return metrics
    
    def generate_roc_curves(self, anomaly_scores: np.ndarray, ground_truth: np.ndarray) -> Dict[str, any]:
        """
        Generate full ROC curves and precision-recall curves for comprehensive evaluation
        
        Args:
            anomaly_scores: Computed anomaly scores for all devices
            ground_truth: Boolean array of actual adversaries
            
        Returns:
            Dictionary containing ROC and PR curve data
        """
        logger.info("Generating full ROC curves and precision-recall curves...")
        
        # Ensure ground truth is boolean
        ground_truth = ground_truth.astype(bool)
        
        # Generate ROC curve
        fpr, tpr, roc_thresholds = roc_curve(ground_truth, anomaly_scores)
        roc_auc = auc(fpr, tpr)
        
        # Generate Precision-Recall curve
        precision, recall, pr_thresholds = precision_recall_curve(ground_truth, anomaly_scores)
        pr_auc = average_precision_score(ground_truth, anomaly_scores)
        
        # Find optimal threshold (Youden's J statistic)
        youden_j = tpr - fpr
        optimal_idx = np.argmax(youden_j)
        optimal_threshold = roc_thresholds[optimal_idx] if optimal_idx < len(roc_thresholds) else roc_thresholds[-1]
        optimal_fpr = fpr[optimal_idx]
        optimal_tpr = tpr[optimal_idx]
        
        # Find threshold for 95% specificity (5% FPR)
        specificity_95_idx = np.where(fpr <= 0.05)[0]
        if len(specificity_95_idx) > 0:
            spec_95_idx = specificity_95_idx[-1]  # Last index with FPR <= 0.05
            spec_95_threshold = roc_thresholds[spec_95_idx] if spec_95_idx < len(roc_thresholds) else roc_thresholds[-1]
            spec_95_tpr = tpr[spec_95_idx]
        else:
            spec_95_threshold = roc_thresholds[-1]
            spec_95_tpr = tpr[-1]
        
        # Find threshold for 90% sensitivity (90% TPR)
        sensitivity_90_idx = np.where(tpr >= 0.90)[0]
        if len(sensitivity_90_idx) > 0:
            sens_90_idx = sensitivity_90_idx[0]  # First index with TPR >= 0.90
            sens_90_threshold = roc_thresholds[sens_90_idx] if sens_90_idx < len(roc_thresholds) else roc_thresholds[-1]
            sens_90_fpr = fpr[sens_90_idx]
        else:
            sens_90_threshold = roc_thresholds[-1]
            sens_90_fpr = fpr[-1]
        
        # Calculate performance at different thresholds
        threshold_performance = []
        for threshold in np.percentile(anomaly_scores, [50, 60, 70, 80, 90, 95, 99]):
            predicted = anomaly_scores >= threshold
            tp = np.sum(predicted & ground_truth)
            fp = np.sum(predicted & ~ground_truth)
            tn = np.sum(~predicted & ~ground_truth)
            fn = np.sum(~predicted & ground_truth)
            
            precision_thresh = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall_thresh = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_thresh = 2 * (precision_thresh * recall_thresh) / (precision_thresh + recall_thresh) if (precision_thresh + recall_thresh) > 0 else 0
            
            threshold_performance.append({
                'threshold': threshold,
                'precision': precision_thresh,
                'recall': recall_thresh,
                'f1_score': f1_thresh,
                'true_positives': tp,
                'false_positives': fp
            })
        
        roc_data = {
            'roc_curve': {
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': roc_thresholds,
                'auc': roc_auc
            },
            'pr_curve': {
                'precision': precision,
                'recall': recall,
                'thresholds': pr_thresholds,
                'auc': pr_auc
            },
            'optimal_threshold': {
                'threshold': optimal_threshold,
                'fpr': optimal_fpr,
                'tpr': optimal_tpr,
                'youden_j': youden_j[optimal_idx]
            },
            'specificity_95': {
                'threshold': spec_95_threshold,
                'tpr': spec_95_tpr,
                'fpr': 0.05
            },
            'sensitivity_90': {
                'threshold': sens_90_threshold,
                'tpr': 0.90,
                'fpr': sens_90_fpr
            },
            'threshold_performance': threshold_performance
        }
        
        logger.info(f"ROC AUC: {roc_auc:.3f}, PR AUC: {pr_auc:.3f}")
        logger.info(f"Optimal threshold: {optimal_threshold:.3f} (FPR={optimal_fpr:.3f}, TPR={optimal_tpr:.3f})")
        
        return roc_data

    # Plotting moved to undercover file to keep core logic minimal

def main():
    """Main function for standalone execution and testing"""
    logger.info("Running corrected AdversaryDetection module for testing...")
    
    # Create a default configuration for testing
    config = SimulationConfig(quick_mode=True)
    
    # Initialize the adversary detection module
    detector = AdversaryDetection(config)
    
    # Generate dummy trust evolution data
    num_devices = 100
    num_time_steps = 50
    
    # Create realistic trust evolution with some adversaries
    trust_evolution = np.random.beta(2, 1, (num_time_steps, num_devices)) * 0.8 + 0.2
    
    # Inject adversarial behavior in 20% of devices
    num_adversaries = int(0.2 * num_devices)
    adversary_indices = np.random.choice(num_devices, num_adversaries, replace=False)
    
    for adv_idx in adversary_indices:
        # Adversaries have declining trust and higher variance
        decline_factor = np.linspace(1.0, 0.3, num_time_steps)
        noise = np.random.normal(0, 0.1, num_time_steps)
        trust_evolution[:, adv_idx] *= decline_factor
        trust_evolution[:, adv_idx] += noise
        trust_evolution[:, adv_idx] = np.clip(trust_evolution[:, adv_idx], 0.01, 0.99)
    
    # Create ground truth
    ground_truth = np.zeros(num_devices, dtype=bool)
    ground_truth[adversary_indices] = True
    
    # Run detection
    result = detector.detect_adversaries(trust_evolution, ground_truth=ground_truth)
    
    print("Detection Results:")
    print(f"  Detected: {len(result.detected_indices)} devices ({result.detection_rate:.1%})")
    print(f"  Threshold: {result.detection_threshold:.3f}")
    
    if result.performance_metrics:
        print("Performance Metrics:")
        for metric, value in result.performance_metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.3f}")
    
    # Generate analysis plot
    output_dir = "results/test_output"
    os.makedirs(output_dir, exist_ok=True)
    detector.plot_detection_analysis(result, f"{output_dir}/adversary_detection_analysis.png")
    logger.info(f"Test analysis saved to {output_dir}")

if __name__ == '__main__':
    main() 