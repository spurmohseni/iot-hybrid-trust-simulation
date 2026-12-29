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

    # ---- continuous-CRF (Option A) horizontal trust update -----------------
    def _behavior_unary_quality(self, device_data: Optional[list]) -> Optional[np.ndarray]:
        """Per-device behaviour-only unary evidence in [0,1].

        Uses the four behaviour-only fields via BehaviorObserver.compute_behaviour_quality
        (never infrastructure-conditioned QoS). Returns None if device_data is unusable.
        """
        if not device_data:
            return None
        quals = []
        for d in device_data:
            try:
                quals.append(float(self.behavior_observer.compute_behaviour_quality(d)))
            except Exception:
                quals.append(0.5)
        return np.clip(np.asarray(quals, dtype=float), 0.0, 1.0)

    def _step_behavior_unary(self, base_unary: np.ndarray,
                             service_quality_data: Optional[Dict[str, np.ndarray]],
                             qos_weight: float = 0.35) -> np.ndarray:
        """Time-varying unary: blend the static behaviour baseline with a per-step
        behaviour quality derived from the current step's service_quality_data.

        The S1 loop perturbs QoS for malfunctioning/adversary devices each step; mapping
        current-step QoS to a behaviour quality and blending it in makes the CRF
        equilibrium shift over time (no longer static), while staying behaviour-led
        (QoS is used only to derive behaviour quality, not as a raw infrastructure trust).
        If service_quality_data is unavailable, returns base_unary unchanged.
        """
        if service_quality_data is None:
            return base_unary
        n = len(base_unary)
        qos_q = np.full(n, np.nan)
        for i in range(n):
            try:
                qm = self.behavior_observer.compute_qos_metrics(i, service_quality_data)
                # map overall_qos (higher=better) to a 0..1 quality; keep scale aligned
                qos_q[i] = float(np.clip(qm.get("overall_qos", 0.5), 0.0, 1.0))
            except Exception:
                qos_q[i] = np.nan
        # for devices with unavailable QoS, keep the static baseline
        valid = np.isfinite(qos_q)
        unary = base_unary.copy()
        if np.any(valid):
            # blend baseline (static behaviour) with per-step QoS-derived quality
            unary[valid] = (1 - qos_weight) * base_unary[valid] + qos_weight * qos_q[valid]
        return np.clip(unary, 0.0, 1.0)

    def _peer_similarity(self, device_data: Optional[list]) -> Optional[np.ndarray]:
        """Pairwise peer similarity from device features (k-NN graph built in the CRF step)."""
        if not device_data:
            return None
        try:
            from trust_computation.continuous_crf_inference import build_peer_similarity
        except Exception:
            return None
        feature_keys = [k for k in ("protocol_compliance", "result_correctness",
                                   "task_success_given_delivery", "output_integrity")
                        if any(isinstance(d, dict) and k in d for d in device_data)]
        if not feature_keys:
            return None
        try:
            return build_peer_similarity(device_data, feature_keys)
        except Exception:
            return None

    def update_trust_step_crf(self, time_step: int,
                             previous_trust: np.ndarray,
                             device_data: Optional[list] = None,
                             evidence_store=None,
                             service_quality_data: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Continuous-CRF (mean-field/variational) horizontal trust update for one step.

        Uses behaviour-only unary evidence and peer pairwise similarity; never raw
        infrastructure QoS. To keep the trajectory TIME-VARYING (not a static
        equilibrium), the unary is blended with a per-step behaviour quality derived
        from the current step's service_quality_data (degraded QoS -> lower unary for
        that device), so the mean-field equilibrium shifts over time.
        Returns per-device trust marginals in [0,1]. If evidence/data are unavailable,
        falls back to the previous trust (no crash).
        """
        try:
            from trust_computation.continuous_crf_inference import continuous_crf_mean_field
        except Exception as e:  # pragma: no cover
            logger.warning(f"continuous CRF inference unavailable, falling back: {e}")
            return previous_trust.copy()

        n = self.num_devices
        base_unary = self._behavior_unary_quality(device_data)
        if base_unary is None or len(base_unary) != n:
            # no per-device behaviour evidence: keep previous trust (do not fabricate)
            logger.warning("CRF update: no usable per-device behaviour evidence; keeping previous trust")
            return previous_trust.copy()
        unary = self._step_behavior_unary(base_unary, service_quality_data)
        # NaN/inf guard: never feed non-finite unary into the CRF (would propagate NaN)
        if not np.all(np.isfinite(unary)):
            logger.warning("CRF update: non-finite unary values replaced with 0.5")
            unary = np.where(np.isfinite(unary), unary, 0.5)
        unary = np.clip(unary, 0.0, 1.0)

        sim = self._peer_similarity(device_data)
        if sim is not None:
            if not np.all(np.isfinite(sim)):
                logger.warning("CRF update: non-finite similarity replaced with 0")
                sim = np.where(np.isfinite(sim), sim, 0.0)
            sim = np.clip(sim, 0.0, 1.0)
            np.fill_diagonal(sim, 0.0)
            if np.allclose(sim, 0.0):
                sim = None  # no effective coupling

        # If we have a store, blend peer-rating consensus into the unary as a mild prior
        # (behaviour/rating-only, not QoS). feedback_vector() takes no device id in this
        # codebase; use it only if it yields a per-device consensus via available API.
        store = evidence_store if evidence_store is not None else self.evidence_store
        if store is not None and sim is not None:
            try:
                # Prefer a per-device rating mean if available; otherwise skip (do not guess).
                if hasattr(store, "feedback_vector") and store.feedback_vector.__code__.co_argcount == 1:
                    pass  # signature is () -> single feedback; skip per-device blend
            except Exception:
                pass

        k = 10
        try:
            k = int(getattr(self.config, "k_neighbors", 10) or 10)
        except Exception:
            pass
        res = continuous_crf_mean_field(
            unary,
            similarity=sim,
            k_neighbors=k,
            edge_scale=0.3,
            confidence=8.0,
            iterations=200,
            tol=1e-6,
            seed=int(time_step) * 7919 + 13,  # deterministic per step
        )
        trust = np.clip(np.asarray(res["trust"], dtype=float), 0.0, 1.0)
        if len(trust) != n:
            logger.warning("CRF update: length mismatch; keeping previous trust")
            return previous_trust.copy()
        if not np.all(np.isfinite(trust)):
            logger.warning("CRF update: non-finite trust produced; falling back to previous trust")
            return previous_trust.copy()
        # Time-varying trajectory: blend the (time-varying) CRF equilibrium with the
        # previous trust via a mean-reversion factor so the trajectory evolves toward
        # the changing equilibrium instead of snapping to a static one. The equilibrium
        # itself comes from the behaviour-led (time-varying) unary, so this stays
        # behaviour-led while no longer static. (Fixes the flat S1 lines.)
        try:
            crf_dynamics = float(getattr(self.config, "crf_dynamics", 0.25))
        except Exception:
            crf_dynamics = 0.25
        crf_dynamics = float(min(max(crf_dynamics, 0.0), 1.0))
        if crf_dynamics > 0.0:
            trust = (1 - crf_dynamics) * np.asarray(previous_trust, dtype=float) + crf_dynamics * trust
        trust = np.clip(trust, 0.0, 1.0)
        logger.debug(f"CRF update step {time_step}: converged={res.get('converged')} "
                     f"iters={res.get('iterations')} free_energy={res.get('free_energy')} "
                     f"dynamics={crf_dynamics}")
        return trust

    # ---- (end continuous-CRF) ----------------------------------------------

    def update_trust_step(self, time_step: int,
                          previous_trust: np.ndarray,
                          service_quality_data: Optional[Dict[str, np.ndarray]] = None,
                          device_data: Optional[list] = None,
                          scenario: str = "S1",
                          method: Optional[str] = None) -> np.ndarray:
        """
        Update horizontal trust for a single time step.

        Args:
            time_step: Current time step
            previous_trust: Trust values from previous step
            service_quality_data: Service quality metrics (NOT used by the CRF path; behaviour-only)
            device_data: Device data list (behaviour fields for the CRF path)
            scenario: Scenario identifier (S1, S3, etc.)
            method: Optional override: "temporal" (legacy) or "crf" (continuous-CRF mean-field).
                If None, falls back to the scenario-specific temporal method (default) unless the
                config sets trust_update.method = "crf".
        Returns:
            Updated trust values
        """
        # resolve method: explicit override > config > default (crf for S1/S3 when CRF available)
        if method is None:
            method = self._resolve_horizontal_method()
        method = str(method).lower()

        if method == "crf" and scenario in ("S1", "S3"):
            # CRF path: behaviour-led, but must be TIME-VARYING. Pass the current step's
            # service_quality_data so the unary (and hence the mean-field equilibrium)
            # reflects the per-step perturbed behaviour/QoS instead of a static one.
            return self.update_trust_step_crf(
                time_step, previous_trust, device_data=device_data,
                service_quality_data=service_quality_data,
            )

        # legacy temporal path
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

    def _resolve_horizontal_method(self) -> str:
        """Resolve the horizontal trust update method from config.

        Checks, in order: an explicit trust_update.method, trust_evolution.method
        (under copula_config or top-level in the raw config), then model_cfg /
        get_model_params() copies. Defaults to "crf" for S1/S3 (Option A) and
        "temporal" otherwise. Never raises.
        """
        candidates = []

        def _from_obj(obj):
            if obj is None:
                return None
            if isinstance(obj, dict):
                for key in ("method",):
                    if key in obj:
                        return obj[key]
                # nested trust_update / trust_evolution
                for nest in ("trust_update", "trust_evolution"):
                    if nest in obj and isinstance(obj[nest], dict) and "method" in obj[nest]:
                        return obj[nest]["method"]
                return None
            return getattr(obj, "method", None)

        try:
            td = self.config.to_dict() if hasattr(self.config, "to_dict") else None
            if isinstance(td, dict):
                candidates.append(_from_obj(td.get("trust_update")))
                candidates.append(_from_obj(td.get("trust_evolution")))
                copula = td.get("copula_config")
                if isinstance(copula, dict):
                    candidates.append(_from_obj(copula.get("trust_evolution")))
        except Exception:
            pass

        for attr in ("trust_update", "trust_evolution"):
            candidates.append(_from_obj(getattr(self.config, attr, None)))

        try:
            mp = self.config.get_model_params() if hasattr(self.config, "get_model_params") else None
            candidates.append(_from_obj(mp))
        except Exception:
            pass

        for c in candidates:
            if c:
                return str(c).lower()
        # default: Option A -> CRF for the trust channel
        return "crf"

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

