"""
Horizontal trust evolution computation.
Methods for updating horizontal (peer-to-peer) trust over time.
"""

import numpy as np
from typing import Optional, Dict, Any
from utils.logging_config import get_logger

logger = get_logger('HorizontalTrustEvolution')


class HorizontalTrustEvolution:
    """Compute horizontal trust evolution over time."""
    
    def __init__(self, config, behavior_observer, num_devices, num_time_steps):
        """
        Initialize horizontal trust evolution.
        
        Args:
            config: Simulation configuration
            behavior_observer: BehaviorObserver instance
            num_devices: Number of devices
            num_time_steps: Number of time steps
        """
        self.config = config
        self.behavior_observer = behavior_observer
        self.num_devices = num_devices
        self.num_time_steps = num_time_steps

        # T5.1: shared evidence store (outcomes, ratings, neighbour feedback).
        # Created lazily so callers that never interact pay nothing.
        self.evidence_store = None

    def attach_evidence_store(self, store) -> None:
        """T5.1: inject the scenario's EvidenceStore."""
        self.evidence_store = store

    def _record_outcome(self, requester: int, provider: int, service: str,
                        requirement, measured, quality: float,
                        time_step: int) -> None:
        """T5.2/T5.3: record the outcome and emit the requester's rating.

        ``quality`` is the behaviour-attributable component. The record's
        transaction-level ``quality`` is computed relative to the requester's
        QoS requirement when one is available, so the record carries both the
        requirement-relative outcome (for attribution) and the attributable
        component (the only figure the trust update may use).

        The rating is deliberately built from ``quality`` (behaviour), never
        from the requirement-relative outcome: the aggregate neighbour feedback
        feeds the CRF node potential, and a QoS-influenced rating there would
        leak infrastructure evidence into the horizontal channel.
        """
        if self.evidence_store is None:
            return

        outcome_quality = quality
        if requirement and measured:
            try:
                outcome_quality = self.behavior_observer.compute_service_quality_score(
                    measured, requirement
                )
            except Exception:  # pragma: no cover - scorer must not break a run
                logger.debug("requirement-relative scoring unavailable; "
                             "falling back to attributable quality", exc_info=True)

        self.evidence_store.record_interaction(
            requester=requester, provider=provider, service=service,
            requirement=requirement, measured=measured,
            quality=outcome_quality, time=time_step,
            attributable_quality=quality,
        )
        self.evidence_store.emit_rating(
            requester=requester, provider=provider,
            quality=quality, service=service, time=time_step,
        )

    def initialize_from(self, prior: np.ndarray) -> np.ndarray:
        """T2.3: seed the trust state from the copula-derived prior.

        The prior is the first row of ``generate_trust_timeseries`` output,
        which is consistent with the device dependence structure validated in
        the manuscript. Using it keeps the trajectory reproducible and stops
        the evolution loop from starting from an arbitrary constant.

        Args:
            prior: array of shape (num_devices,) or (1, num_devices)

        Returns:
            The validated initial trust vector.
        """
        if prior is None:
            logger.debug("No prior supplied; keeping existing trust state")
            return None

        arr = np.asarray(prior, dtype=float).reshape(-1)
        if arr.size != self.num_devices:
            raise ValueError(
                f"prior length {arr.size} != num_devices {self.num_devices}"
            )
        arr = np.clip(arr, 0.1, 0.9)
        logger.info(
            "Initialized horizontal trust from copula prior: mean=%.4f std=%.4f",
            float(arr.mean()),
            float(arr.std()),
        )
        return arr
    
    def update_trust_step(self, time_step: int,
                          previous_trust: np.ndarray,
                          service_quality_data: Optional[Dict[str, np.ndarray]] = None,
                          device_data: Optional[list] = None,
                          scenario: str = "S1") -> np.ndarray:
        """
        Update horizontal trust for a single time step.
        
        Args:
            time_step: Current time step
            previous_trust: Trust values from previous step
            service_quality_data: Service quality metrics
            device_data: Device data list
            scenario: Scenario identifier (S1, S3, etc.)
            
        Returns:
            Updated trust values
        """
        if scenario == "S1":
            return self._update_trust_step_s1(
                time_step, previous_trust, service_quality_data, device_data
            )
        elif scenario == "S3":
            return self._update_trust_step_s3(
                time_step, previous_trust, service_quality_data, device_data
            )
        else:
            logger.warning(f"Unknown scenario {scenario}, using S1 method")
            return self._update_trust_step_s1(
                time_step, previous_trust, service_quality_data, device_data
            )
    
    def _update_trust_step_s1(self, time_step: int,
                              previous_trust: np.ndarray,
                              service_quality_data: Optional[Dict[str, np.ndarray]],
                              device_data: Optional[list]) -> np.ndarray:
        """Update trust for S1 scenario with enhanced dynamics."""
        current_trust = previous_trust.copy()
        
        # Trust parameters
        TRUST_UPDATE_MAGNITUDE = 0.12
        INTERACTION_FREQUENCY = 0.3
        POSITIVE_REINFORCEMENT = 0.01
        DECAY_RATE = 0.002
        CLUSTERING_EFFECT = 0.4
        
        # Apply minimal trust decay only to inactive relationships
        activity_mask = np.random.rand(self.num_devices) < 0.7
        current_trust[~activity_mask] *= (1 - DECAY_RATE)
        
        # BEHAVIOR-BASED: Positive reinforcement based on observed behavior
        for device_id in range(self.num_devices):
            has_good_qos = True
            if service_quality_data is not None:
                qos_metrics = self.behavior_observer.compute_qos_metrics(
                    device_id, service_quality_data
                )
                has_good_qos = qos_metrics['overall_qos'] > 0.7
            
            # Normal devices form clusters near 0.7-0.8 (NOT 1.0)
            if (current_trust[device_id] > 0.5 and has_good_qos and
                current_trust[device_id] < 0.8 and np.random.rand() < 0.5):
                reputation_boost = POSITIVE_REINFORCEMENT * (0.8 - current_trust[device_id]) * 0.5
                current_trust[device_id] += reputation_boost
                
                if current_trust[device_id] > 0.8:
                    current_trust[device_id] = 0.8
                
                # Prevent malfunctioning devices from getting boosted
                if service_quality_data is not None:
                    qos_metrics_check = self.behavior_observer.compute_qos_metrics(
                        device_id, service_quality_data
                    )
                    if qos_metrics_check['overall_qos'] < 0.6:
                        current_trust[device_id] -= reputation_boost
            
            # Prevent adversary overshoots by capping trust based on QoS
            if service_quality_data is not None:
                overall_qos = qos_metrics['overall_qos'] if 'qos_metrics' in locals() else \
                    self.behavior_observer.compute_qos_metrics(device_id, service_quality_data)['overall_qos']
                if overall_qos < 0.65:  # Adversary with poor QoS
                    if time_step < self.num_time_steps * 0.2:
                        max_trust_for_adversary = min(0.6, overall_qos * 1.3)
                    else:
                        progress = (time_step - self.num_time_steps * 0.2) / (self.num_time_steps * 0.8)
                        decline_factor = 1.0 - progress * 0.5
                        max_trust_for_adversary = min(0.6, overall_qos * 1.2 * decline_factor)
                    
                    if current_trust[device_id] > max_trust_for_adversary:
                        correction = 0.003 * (current_trust[device_id] - max_trust_for_adversary)
                        current_trust[device_id] -= correction
        
        # Calculate number of interactions
        num_interactions = np.random.randint(
            int(self.num_devices * 0.15),
            int(self.num_devices * 0.4)
        )
        
        # Spatial clustering
        from simulation_scenarios.network_analysis import create_infrastructure_clusters
        infrastructure_groups = create_infrastructure_clusters(self.num_devices)
        
        for _ in range(num_interactions):
            # Select interacting devices with clustering bias
            if np.random.rand() < CLUSTERING_EFFECT:
                cluster_id = np.random.choice(len(infrastructure_groups))
                if len(infrastructure_groups[cluster_id]) >= 2:
                    device_a, device_b = np.random.choice(
                        infrastructure_groups[cluster_id], 2, replace=False
                    )
                else:
                    device_a = np.random.randint(0, self.num_devices)
                    device_b = np.random.randint(0, self.num_devices)
            else:
                device_a = np.random.randint(0, self.num_devices)
                device_b = np.random.randint(0, self.num_devices)
            
            if device_a != device_b:
                # BEHAVIOR-BASED: Compute interaction quality
                interaction_quality = self.behavior_observer.compute_interaction_quality(
                    device_a, device_b, device_data, service_quality_data, time_step
                )

                # T5.2/T5.3: persist the transaction outcome and the requester's
                # rating. device_a is the provider for this interaction (the
                # asymmetric update below treats it so). This must live in the
                # single canonical law, otherwise S1 and S3 silently stop
                # producing interaction evidence.
                if self.evidence_store is not None:
                    _req = None
                    _svc = ""
                    if device_data:
                        _rec = device_data[device_a]
                        if isinstance(_rec, dict):
                            _req = _rec.get('qos_requirement')
                            _svc = _rec.get('service_type', '')
                    _meas = (
                        self.behavior_observer._measured_for(device_a, service_quality_data)
                        if service_quality_data is not None else {}
                    )
                    self._record_outcome(
                        requester=int(device_b), provider=int(device_a), service=_svc,
                        requirement=_req, measured=_meas,
                        quality=interaction_quality, time_step=time_step,
                    )

                # Apply attacks during interactions
                if service_quality_data is not None:
                    qos_a = self.behavior_observer.compute_qos_metrics(
                        device_a, service_quality_data
                    )['overall_qos']
                    qos_b = self.behavior_observer.compute_qos_metrics(
                        device_b, service_quality_data
                    )['overall_qos']
                    
                    if qos_a < 0.65:
                        interaction_quality *= 0.7
                    if qos_b < 0.65:
                        interaction_quality *= 0.7
                
                # Calculate trust updates
                base_update = TRUST_UPDATE_MAGNITUDE * (interaction_quality - 0.5)
                trust_update = base_update

                # T4.3: asymmetric update. The provider is the party whose
                # service quality was actually exercised, so the evidence
                # belongs primarily to them. The requester receives a much
                # smaller update: it observed the interaction, but its own
                # trustworthiness is not what the measurement speaks to.
                PROVIDER_SHARE = 1.0
                REQUESTER_SHARE = 0.25

                if trust_update > 0:
                    current_trust[device_a] += trust_update * 0.8 * PROVIDER_SHARE
                    current_trust[device_b] += trust_update * 0.8 * REQUESTER_SHARE
                    
                    # Cap normal device trust at 0.8
                    if service_quality_data is not None:
                        qos_a = self.behavior_observer.compute_qos_metrics(
                            device_a, service_quality_data
                        )['overall_qos']
                        qos_b = self.behavior_observer.compute_qos_metrics(
                            device_b, service_quality_data
                        )['overall_qos']
                        
                        if qos_a > 0.7 and current_trust[device_a] > 0.8:
                            current_trust[device_a] = 0.8
                        elif qos_a < 0.65:
                            if time_step < self.num_time_steps * 0.2:
                                max_trust_for_adversary = min(0.6, qos_a * 1.3)
                            else:
                                progress = (time_step - self.num_time_steps * 0.2) / (self.num_time_steps * 0.8)
                                decline_factor = 1.0 - progress * 0.5
                                max_trust_for_adversary = min(0.6, qos_a * 1.2 * decline_factor)
                            
                            if current_trust[device_a] > max_trust_for_adversary:
                                correction = 0.004 * (current_trust[device_a] - max_trust_for_adversary)
                                current_trust[device_a] -= correction
                        
                        if qos_b > 0.7 and current_trust[device_b] > 0.8:
                            current_trust[device_b] = 0.8
                        elif qos_b < 0.65:
                            if time_step < self.num_time_steps * 0.2:
                                max_trust_for_adversary = min(0.6, qos_b * 1.3)
                            else:
                                progress = (time_step - self.num_time_steps * 0.2) / (self.num_time_steps * 0.8)
                                decline_factor = 1.0 - progress * 0.5
                                max_trust_for_adversary = min(0.6, qos_b * 1.2 * decline_factor)
                            
                            if current_trust[device_b] > max_trust_for_adversary:
                                correction = 0.004 * (current_trust[device_b] - max_trust_for_adversary)
                                current_trust[device_b] -= correction
                else:
                    current_trust[device_a] += trust_update * 0.4 * PROVIDER_SHARE
                    current_trust[device_b] += trust_update * 0.4 * REQUESTER_SHARE
                
                # Trust degradation based on poor interaction quality.
                # T4.3: the provider bears the penalty; the requester only a
                # small share, since a poor interaction is not its own fault.
                if interaction_quality < 0.4:
                    failure_penalty = np.random.uniform(0.003, 0.008) * (1.0 - interaction_quality)
                    current_trust[device_a] -= failure_penalty * PROVIDER_SHARE
                    current_trust[device_b] -= failure_penalty * REQUESTER_SHARE
                
                if interaction_quality < 0.3:
                    severe_penalty = np.random.uniform(0.005, 0.012)
                    current_trust[device_a] -= severe_penalty * PROVIDER_SHARE
                    current_trust[device_b] -= severe_penalty * REQUESTER_SHARE
        
        # CRF-based trust evolution with QoS-based degradation
        if service_quality_data is not None:
            for device_id in range(self.num_devices):
                qos_metrics = self.behavior_observer.compute_qos_metrics(
                    device_id, service_quality_data
                )
                overall_qos = qos_metrics['overall_qos']
                
                # Malfunctioning devices with poor QoS
                if overall_qos < 0.6:
                    qos_degradation = (0.6 - overall_qos) * 0.08
                    current_trust[device_id] -= qos_degradation
                    
                    if overall_qos < 0.5:
                        if current_trust[device_id] > 0.35:
                            current_trust[device_id] -= 0.025
                        elif current_trust[device_id] > 0.25:
                            current_trust[device_id] -= 0.02
                        else:
                            current_trust[device_id] -= 0.015
                    
                    max_trust_for_qos = overall_qos * 0.7
                    if current_trust[device_id] > max_trust_for_qos:
                        current_trust[device_id] = min(
                            current_trust[device_id] - 0.04, max_trust_for_qos
                        )
                    
                    if current_trust[device_id] > 0.4:
                        current_trust[device_id] -= 0.03
                        current_trust[device_id] = min(current_trust[device_id], 0.4)
                
                # Adversaries with moderate QoS (0.5-0.65)
                elif 0.5 <= overall_qos < 0.65:
                    if time_step < self.num_time_steps * 0.2:
                        max_trust_for_qos = overall_qos * 1.3
                        target_trust = min(0.6, max_trust_for_qos)
                        
                        if current_trust[device_id] > target_trust:
                            convergence_factor = 0.003 * (current_trust[device_id] - target_trust)
                            current_trust[device_id] -= convergence_factor
                        elif current_trust[device_id] < target_trust - 0.1:
                            convergence_factor = 0.001 * (target_trust - current_trust[device_id])
                            current_trust[device_id] += convergence_factor
                    else:
                        progress = (time_step - self.num_time_steps * 0.2) / (self.num_time_steps * 0.8)
                        decline_factor = 1.0 - progress * 0.5
                        target_trust = overall_qos * 1.2 * decline_factor
                        target_trust = np.clip(target_trust, 0.3, 0.6)
                        
                        if current_trust[device_id] > target_trust:
                            convergence_factor = 0.003 * (current_trust[device_id] - target_trust)
                            current_trust[device_id] -= convergence_factor
                        else:
                            if current_trust[device_id] > target_trust + 0.05:
                                convergence_factor = 0.002 * (current_trust[device_id] - target_trust)
                                current_trust[device_id] -= convergence_factor
                    
                    if current_trust[device_id] > 0.6:
                        current_trust[device_id] = 0.6
                
                # Normal devices with good QoS
                elif overall_qos > 0.7:
                    target_trust_range = (0.6, 0.8)
                    
                    if current_trust[device_id] < target_trust_range[0]:
                        convergence_factor = 0.003 * (target_trust_range[0] - current_trust[device_id])
                        current_trust[device_id] += convergence_factor
                    elif current_trust[device_id] > target_trust_range[1]:
                        convergence_factor = 0.003 * (current_trust[device_id] - target_trust_range[1])
                        current_trust[device_id] -= convergence_factor
                    else:
                        center_target = (target_trust_range[0] + target_trust_range[1]) / 2.0
                        if abs(current_trust[device_id] - center_target) > 0.05:
                            convergence_factor = 0.001 * np.sign(center_target - current_trust[device_id])
                            current_trust[device_id] += convergence_factor
                
                # Moderate QoS (0.6-0.7)
                elif 0.6 <= overall_qos <= 0.7:
                    if current_trust[device_id] > 0.7:
                        current_trust[device_id] -= 0.002
                    elif current_trust[device_id] < 0.5:
                        if np.random.rand() < 0.3:
                            current_trust[device_id] += 0.001
                
                # Very low trust devices
                if current_trust[device_id] < 0.3:
                    if overall_qos > 0.85 and np.random.rand() < 0.02:
                        recovery = np.random.uniform(0.001, 0.002)
                        current_trust[device_id] += recovery
                else:
                    degradation = np.random.uniform(0.005, 0.015)
                    current_trust[device_id] -= degradation
        
        # Peer-feedback correction: consume the accumulated neighbour feedback.
        #
        # This is what makes peer ratings and neighbour feedback *drivers* of
        # trust rather than passive records. Each device that has received at
        # least one rating is pulled toward the peer consensus (the mean of the
        # ratings it received). The pull is exponential and bounded, so it
        # cannot overshoot; devices with no ratings are left untouched, so the
        # channel never fabricates evidence.
        #
        # It runs after the interaction loop so that the ratings emitted during
        # this step are included.
        if self.evidence_store is not None:
            try:
                rate_cfg = self.config.get_behaviour_scoring_config()['reinforcement_rate']
                gain = float(rate_cfg['feedback_gain'])
            except KeyError:
                # Config is the contract: a missing gain is a configuration
                # error, not something to silently default to zero.
                raise KeyError(
                    "model_parameters.yaml behaviour_scoring.reinforcement_rate "
                    "must define 'feedback_gain' (use 0.0 to disable the "
                    "peer-feedback channel explicitly)."
                )

            if gain > 0.0:
                for d in range(self.num_devices):
                    if self.evidence_store.has_feedback(d):
                        consensus = self.evidence_store.received_feedback(d)
                        current_trust[d] += gain * (consensus - current_trust[d])

        # Ensure trust values stay in formal model bounds
        current_trust = np.clip(current_trust, 0.01, 0.99)

        return current_trust
    
    def _update_trust_step_s3(self, time_step: int,
                              previous_trust: np.ndarray,
                              service_quality_data: Optional[Dict[str, np.ndarray]],
                              device_data: Optional[list]) -> np.ndarray:
        """S3 horizontal update.

        DEPRECATED PATH — retained only for API compatibility.

        As of the single-model unification, S3 uses the SAME horizontal update
        law as S1: ``_update_trust_step_s1``. The previous S3-specific law
        applied an uncapped positive reinforcement (``boost = R * (1 - T)``)
        whenever ``overall_qos > 0.7``, which drove trust asymptotically to 1.0
        and made T_H a function of elapsed time rather than of behaviour. That
        implementation is archived at
        ``.kilo/archived-codes/joint_trust_update_horizontal_trust_step_s3_uncapped.py``.

        Returns:
            Updated trust values.
        """
        logger.warning(
            "_update_trust_step_s3 is deprecated; delegating to the shared "
            "law (_update_trust_step_s1). Use that directly."
        )
        return self._update_trust_step_s1(
            time_step, previous_trust, service_quality_data, device_data
        )

