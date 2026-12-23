#!/usr/bin/env python3
"""
Behavior Observation Module for Trust Computation

This module provides behavior-based observation functions that compute trust updates
based on observed metrics rather than device type labels. This ensures the trust
computation system is blind to device types and works based on actual behavior.
"""

import numpy as np
import logging
import os
import sys
from typing import Any, Dict, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_evidence_defaults

logger = logging.getLogger('BehaviorObservation')


class BehaviorObserver:
    """Observes device behavior and computes trust-relevant metrics without device type knowledge."""
    
    def __init__(self, config, num_devices: int):
        """
        Initialize behavior observer.
        
        Args:
            config: Simulation configuration
            num_devices: Number of devices in simulation
        """
        self.config = config
        self.num_devices = num_devices

        # Tier-3 evidence defaults (missing device reliability resolves via YAML)
        self.evidence_defaults = getattr(config, 'evidence_defaults', None) or load_evidence_defaults()

        # Behaviour scoring semantics (Tier 3, model_parameters.yaml).
        # Grouped by meaning, not by call site.
        scoring = config.get_behaviour_scoring_config()
        th = scoring['thresholds']
        self.quality_threshold = th['good_quality']
        self.degradation_threshold = th['poor_quality']
        self.qos_latency_threshold = th['high_latency_ms']
        self.qos_availability_threshold = th['low_availability']
        self.qos_throughput_threshold = th['low_throughput']
        self.malfunctioning_overall_qos = th['malfunctioning_overall_qos']

        self.qos_score_weights = scoring['qos_score_weights']
        self.penalty_weights = scoring['penalty_weights']
        self.penalty_scale_ms = scoring['penalty_scale_ms']
        self.quality_noise_std = scoring['quality_noise_std']
        self.quality_floor = scoring['quality_floor']
        self.anomaly_score_weights = scoring['anomaly_score_weights']
        self.anomaly_norm = scoring['anomaly_normalization']
        self.reinforcement_rate = scoring['reinforcement_rate']
        
    def compute_service_quality_score(self,
                                      measured: Dict[str, float],
                                      requirement: Optional[Dict[str, float]]) -> float:
        """T4.1: how well did the delivered service meet the requester's requirement?

        This is the intended meaning of "behaviour quality": not the device's
        static attribute, and not a global threshold, but the ratio between
        what was delivered and what this service type required.

        Args:
            measured: delivered metrics, e.g. {'latency': 120.0,
                'throughput': 60.0, 'availability': 0.98, 'packet_loss': 0.01}
            requirement: the requester's QoS requirement vector from the
                service template (see simulation_data/service_requirements.py).
                When None, returns a neutral 0.5.

        Returns:
            Quality in [0, 1]. 1.0 means every requirement was met.
        """
        if not requirement:
            return 0.5

        w = self.qos_score_weights
        scores = []

        # Latency: lower is better. Ratio form so it is scale-free.
        l_max = requirement.get('max_latency_ms')
        if l_max and 'latency' in measured and l_max > 0:
            lat = max(float(measured['latency']), 1e-6)
            scores.append((w.get('latency', 0.0), min(1.0, float(l_max) / lat)))

        # Throughput: higher is better.
        b_min = requirement.get('min_throughput_mbps')
        if b_min and 'throughput' in measured and b_min > 0:
            thr = max(float(measured['throughput']), 0.0)
            scores.append((w.get('throughput', 0.0), min(1.0, thr / float(b_min))))

        # Availability: higher is better.
        a_min = requirement.get('min_reliability')
        if a_min is not None and 'availability' in measured:
            av = max(0.0, min(1.0, float(measured['availability'])))
            denom = float(a_min) if a_min > 0 else 1.0
            scores.append((w.get('availability', 0.0), min(1.0, av / denom)))

        # Packet loss: lower is better, in ratio form so that meeting the
        # requirement exactly scores 1.0 (consistent with the other metrics).
        p_max = requirement.get('max_packet_loss')
        if p_max is not None and 'packet_loss' in measured:
            pl = max(0.0, float(measured['packet_loss']))
            if p_max <= 0:
                loss_score = 1.0 if pl == 0 else 0.0
            elif pl <= p_max:
                loss_score = 1.0
            else:
                loss_score = max(0.0, float(p_max) / pl)
            scores.append((w.get('packet_loss', 0.2), loss_score))

        if not scores:
            return 0.5

        # Weighted mean, renormalised so a missing metric cannot silently
        # reduce the score.
        total_w = sum(s[0] for s in scores)
        if total_w <= 0:
            return 0.5
        return float(sum(s[0] * s[1] for s in scores) / total_w)

    @staticmethod
    def _measured_for(device_index: int, service_quality_data: Dict) -> Dict[str, float]:
        """T4.1: pull one device's delivered metrics out of the QoS arrays.

        The arrays are per-device vectors, so this is a direct index. Missing
        metrics are omitted (not defaulted), so the weighted mean renormalises
    over what was actually observed.
        """
        out: Dict[str, float] = {}

        latency = service_quality_data.get('latency')
        if latency is not None and device_index < len(latency):
            out['latency'] = float(latency[device_index])

        availability = service_quality_data.get('availability')
        if availability is not None and device_index < len(availability):
            out['availability'] = float(availability[device_index])

        throughput = service_quality_data.get('throughput')
        if throughput is not None and device_index < len(throughput):
            out['throughput'] = float(throughput[device_index])

        packet_loss = service_quality_data.get('packet_loss')
        if packet_loss is not None and device_index < len(packet_loss):
            out['packet_loss'] = float(packet_loss[device_index])

        return out

    def compute_interaction_quality(self,
                                   device_a: int,
                                   device_b: int,
                                   device_data: list,
                                   service_quality_data: Optional[Dict] = None,
                                   time_step: int = 0) -> float:
        """Behaviour-only interaction quality.

        The horizontal channel judges **behaviour**, so it must not consume
        infrastructure-conditioned telemetry. Raw latency, jitter, signal and
        throughput are excluded by construction (see
        ``crf_horizontal_trust.py`` and the evidence-once rule).

        What is used instead is the **attribution residual**: the device's
        observed interaction outcomes *given that delivery succeeded*. That
        quantity is what the device is responsible for, with the
        infrastructure's contribution removed.

        ``service_quality_data`` is accepted for call compatibility but
        deliberately ignored. It is logged at debug level when supplied so the
        exclusion is visible rather than silent.

        Args:
            device_a: first device index
            device_b: second device index
            device_data: device records
            service_quality_data: accepted for compatibility; NOT used
            time_step: current step (for logging only)

        Returns:
            quality in [0, 1]
        """
        if device_a >= len(device_data) or device_b >= len(device_data):
            return 0.5

        if service_quality_data is not None:
            logger.debug(
                "compute_interaction_quality ignoring service_quality_data at "
                "step %s (horizontal channel is behaviour-only)", time_step
            )

        q_a = self.compute_behaviour_quality(device_data[device_a])
        q_b = self.compute_behaviour_quality(device_data[device_b])
        return float(np.clip((q_a + q_b) / 2.0, 0.0, 1.0))

    def compute_behaviour_quality(self, device: Dict[str, Any]) -> float:
        """Behaviour quality for one device from its own behaviour evidence.

        Uses the four behaviour fields that describe what the device is
        responsible for:

            protocol_compliance
            result_correctness
            task_success_given_delivery   (the attribution residual)
            output_integrity

        and **never** an infrastructure-conditioned metric. When a device
        record carries no behaviour fields at all, a neutral 0.5 is returned
        and the missingness is logged.

        Args:
            device: a device record

        Returns:
            behaviour quality in [0, 1]
        """
        if not isinstance(device, dict):
            return 0.5

        values = []
        missing = []
        for field_name in (
            "protocol_compliance",
            "result_correctness",
            "task_success_given_delivery",
            "output_integrity",
        ):
            raw = device.get(field_name)
            if raw is None:
                missing.append(field_name)
                continue
            try:
                values.append(float(np.clip(float(raw), 0.0, 1.0)))
            except (TypeError, ValueError):
                missing.append(field_name)

        if missing:
            logger.debug(
                "Behaviour fields absent for %s: %s (neutral value substituted)",
                device.get("device_id", "?"), ",".join(missing),
            )

        if not values:
            return 0.5

        # task_success_given_delivery is the attribution residual and carries
        # slightly more weight: it is measured after the infrastructure's
        # contribution has been conditioned out.
        weights = [0.15, 0.25, 0.35, 0.25][:len(values)]
        total = sum(weights)
        if total <= 0:
            return 0.5
        return float(np.clip(
            sum(w * v for w, v in zip(weights, values)) / total, 0.0, 1.0
        ))

    def compute_qos_metrics(self, 
                           device_id: int,
                           service_quality_data: Dict) -> Dict[str, float]:
        """
        Compute QoS metrics for a device.
        
        Args:
            device_id: Device index
            service_quality_data: Service quality data dictionary
            
        Returns:
            Dictionary with normalized QoS metrics
        """
        metrics = {
            'latency_score': 1.0,
            'availability_score': 1.0,
            'throughput_score': 1.0,
            'overall_qos': 1.0
        }
        
        if device_id >= len(service_quality_data.get('latency', [])):
            return metrics
        
        # Latency score (lower is better)
        latency = service_quality_data['latency'][device_id]
        if latency > self.qos_latency_threshold:
            metrics['latency_score'] = max(0.0, 1.0 - (latency - self.qos_latency_threshold) / 100.0)
        else:
            metrics['latency_score'] = 1.0
        
        # Availability score (higher is better)
        availability = service_quality_data.get('availability', [1.0] * self.num_devices)[device_id]
        if availability < self.qos_availability_threshold:
            metrics['availability_score'] = availability / self.qos_availability_threshold
        else:
            metrics['availability_score'] = 1.0
        
        # Throughput score (higher is better)
        throughput = service_quality_data.get('throughput', [100.0] * self.num_devices)[device_id]
        if throughput < self.qos_throughput_threshold:
            metrics['throughput_score'] = min(1.0, throughput / self.qos_throughput_threshold)
        else:
            metrics['throughput_score'] = 1.0
        
        # Overall QoS (weighted average)
        w = self.qos_score_weights
        metrics['overall_qos'] = (w['latency'] * metrics['latency_score'] +
                                 w['availability'] * metrics['availability_score'] +
                                 w['throughput'] * metrics['throughput_score'])
        
        return metrics
    
    def is_malfunctioning_behavior(self, 
                                  device_id: int,
                                  service_quality_data: Dict) -> bool:
        """
        Detect malfunctioning behavior from QoS metrics (not from labels).
        
        Args:
            device_id: Device index
            service_quality_data: Service quality data dictionary
            
        Returns:
            True if device shows malfunctioning behavior patterns
        """
        qos_metrics = self.compute_qos_metrics(device_id, service_quality_data)
        
        # Device is malfunctioning if overall QoS is poor
        return qos_metrics['overall_qos'] < self.malfunctioning_overall_qos
    
    def compute_trust_anomaly_score(self, 
                                   device_id: int,
                                   trust_history: np.ndarray) -> float:
        """
        Compute trust anomaly score from trust evolution history.
        
        Args:
            device_id: Device index
            trust_history: Trust evolution matrix [time_steps x num_devices]
            
        Returns:
            Anomaly score [0, 1] where higher = more anomalous
        """
        if trust_history.shape[1] <= device_id or trust_history.shape[0] < 2:
            return 0.0
        
        device_trust_series = trust_history[:, device_id]
        
        # Compute variance (high variance = anomalous)
        variance = np.var(device_trust_series)
        variance_score = min(1.0, variance / self.anomaly_norm['variance_span'])
        
        # Compute trend (declining trend = anomalous)
        if len(device_trust_series) > 1:
            trend = np.polyfit(range(len(device_trust_series)), device_trust_series, 1)[0]
            trend_score = max(0.0, -trend * self.anomaly_norm['trend_gain'])
            trend_score = min(1.0, trend_score)
        else:
            trend_score = 0.0
        
        # Compute deviation from mean (low trust = anomalous)
        mean_trust = np.mean(device_trust_series)
        std_trust = np.std(device_trust_series)
        if std_trust > 0:
            deviation = (mean_trust - np.mean(trust_history)) / std_trust
            deviation_score = max(0.0, -deviation)  # Low trust = higher score
            deviation_score = min(1.0, deviation_score)
        else:
            deviation_score = 0.0
        
        # Combined anomaly score
        aw = self.anomaly_score_weights
        anomaly_score = (aw['variance'] * variance_score +
                         aw['trend'] * trend_score +
                         aw['deviation'] * deviation_score)
        
        return anomaly_score
    
    def compute_behavior_based_boost(self, 
                                     interaction_quality: float,
                                     base_reinforcement: Optional[float] = None) -> float:
        """
        Compute trust boost based on interaction quality.
        
        Args:
            interaction_quality: Observed interaction quality [0, 1]
            base_reinforcement: Base reinforcement rate; defaults to the
                configured reinforcement_rate.good_interaction when omitted.

        Returns:
            Trust boost amount
        """
        if base_reinforcement is None:
            base_reinforcement = self.reinforcement_rate['good_interaction']
        if interaction_quality > self.quality_threshold:
            # Good interactions get positive boost
            boost = base_reinforcement * (interaction_quality - self.quality_threshold) / (1.0 - self.quality_threshold)
            return boost
        return 0.0
    
    def compute_behavior_based_penalty(self, 
                                      interaction_quality: float,
                                      base_penalty: Optional[float] = None) -> float:
        """
        Compute trust penalty based on interaction quality.
        
        Args:
            interaction_quality: Observed interaction quality [0, 1]
            base_penalty: Base penalty rate; defaults to the configured
                reinforcement_rate.poor_interaction when omitted.

        Returns:
            Trust penalty amount
        """
        if base_penalty is None:
            base_penalty = self.reinforcement_rate['poor_interaction']
        if interaction_quality < self.degradation_threshold:
            # Poor interactions get penalty
            penalty = base_penalty * (self.degradation_threshold - interaction_quality) / self.degradation_threshold
            return penalty
        return 0.0

