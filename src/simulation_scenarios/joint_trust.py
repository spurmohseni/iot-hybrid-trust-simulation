#!/usr/bin/env python3
"""
S3 - JointTrustSim: Joint Trust Simulation
This scenario combines both horizontal and vertical trust mechanisms.
It evaluates the integration of peer-to-peer and cross-layer trust computation.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import time
import json
from scipy.ndimage import gaussian_filter1d
from typing import Optional, Dict, Any, List
from pathlib import Path

# Set up paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import configuration and utilities
from config import SimulationConfig
from trust_computation.joint_fusion import describe as describe_fusion
from trust_computation.joint_fusion import fuse
from trust_computation.joint_fusion import resolve_fusion_config

# Import trust computation modules
from trust_computation.crf_horizontal_trust import HorizontalTrustComputation
# NOTE: VerticalTrustComputation (factor_graph_vertical_trust) was imported here
# but never instantiated in this scenario; the live vertical engine is
# SharedVerticalAssessor / ServiceScopedFactorGraph. Dead import removed.
from trust_computation.service_scoped_factor_graph import ServiceScopedFactorGraph
from simulation_scenarios.vertical_service_assessment import SharedVerticalAssessor
from adversary_detection.adversary_detection import AdversaryDetection
from simulation_data.copula_data_generator import TrueCopulaDataGenerator
from trust_computation.learn_crf_potentials import learn_node_potentials
from simulation_scenarios.behavior_observation import BehaviorObserver

# Import extracted utility modules
from simulation_data import InfrastructureDataGenerator, ServiceQualityGenerator
from simulation_scenarios.trust_computation_utils import TrustInterdependenceAnalyzer
from simulation_scenarios.network_analysis import create_infrastructure_clusters
from visualization import InfrastructurePlotter, TrustEvolutionPlotter, TrustCorrelationPlotter, DetectionPlotter, MalfunctionTriagePlotter, TrustInterdependencePlotter, CrossLayerFeaturePlotter, TrustNetworkPlotter
from simulation_scenarios.data_io import ResultsSaver, DataConverter

# Set up logging
from utils.logging_config import get_logger
logger = get_logger('JointTrustSimulation')

class JointTrustSimulation:
    """S3 - Joint Trust Simulation with Corrected Implementations"""
    
    def __init__(self, config: SimulationConfig, seed=None, frozen_input_dir: Optional[str] = None):
        """Initializes the simulation with a configuration object.
        
        Args:
            config: Simulation configuration object
            seed: Random seed for reproducibility (optional)
            frozen_input_dir: Optional path to directory containing frozen inputs
                              (device_data.json, infrastructure_data.json, etc.)
                              If provided, inputs are loaded from there instead of generated.
        """
        self.config = config
        # Tier-3 evidence defaults (single source of truth for missing fields)
        self.evidence_defaults = getattr(config, 'evidence_defaults', None) or load_evidence_defaults()
        self.num_devices = self.config.num_devices
        self.num_time_steps = self.config.num_time_steps
        self.scenario_name = "S3_JointTrust"
        self.seed = seed
        self.frozen_input_dir = frozen_input_dir
        
        # Get trust weights from Tier 1 (deployment) config with scenario override
        scenario_params = self.config.get_scenario_params('S3')
        self.horizontal_weight = scenario_params.get('horizontal_weight', self.config.deployment_params['horizontal_weight'])
        self.vertical_weight = scenario_params.get('vertical_weight', self.config.deployment_params['vertical_weight'])
        
        # Allow override via environment variable JOINT_ALPHA (highest priority)
        try:
            alpha_env = os.environ.get('JOINT_ALPHA')
            if alpha_env is not None:
                alpha_val = float(alpha_env)
                alpha_val = max(0.0, min(1.0, alpha_val))
                self.horizontal_weight = alpha_val
                self.vertical_weight = 1.0 - alpha_val
                logger.info(f"JOINT_ALPHA override detected: horizontal={self.horizontal_weight:.2f}, vertical={self.vertical_weight:.2f}")
        except Exception as e:
            logger.warning(f"Failed to parse JOINT_ALPHA: {e}")
        
        logger.info(f"Trust weights (Tier 1): horizontal={self.horizontal_weight:.2f}, vertical={self.vertical_weight:.2f}")
        
        # Infrastructure components
        self.num_mec_servers = self.config.num_mec_servers
        self.num_cloud_servers = self.config.num_cloud_servers
        self.num_radio_nodes = max(5, self.num_devices // 20)  # Dynamic radio nodes
        
        # Check if infrastructure failures are enabled (experimental feature)
        s3_config = self.config.joint_trust_scenario_config
        infra_cfg = s3_config.get('infrastructure', {})
        self.enable_infrastructure_failures = infra_cfg.get('enable_infrastructure_failures', False)
        
        # Read failure schedule from config if enabled
        self.failure_schedule = []
        self.failure_events = []
        if self.enable_infrastructure_failures:
            failure_cfg = infra_cfg.get('failure_schedule', {})
            if failure_cfg.get('enabled', False) or self.enable_infrastructure_failures:
                failures = failure_cfg.get('failures', [])
                self.failure_schedule = failures
                self.num_wan_nodes = self.config.num_wan_networks  # Include WAN nodes when failures enabled
                logger.info(f"Infrastructure failures ENABLED for S3. Failure schedule: {len(self.failure_schedule)} failures")
            else:
                self.enable_infrastructure_failures = False
        else:
            self.num_wan_nodes = 0  # S3 doesn't use WAN nodes by default
        
        # Device stress periods (S3 variant - multi-layer testing)
        device_stress_config = s3_config.get('device_stress_periods', {})
        self.enable_device_stress = device_stress_config.get('enabled', False)
        if self.enable_device_stress:
            self.device_stress_periods = device_stress_config.get('periods', [])
            logger.info(f"S3 Device stress periods enabled: {len(self.device_stress_periods)} periods")
        else:
            self.device_stress_periods = []
        
        # Initialize trust computation modules
        self.horizontal_trust_module = HorizontalTrustComputation()
        self.adversary_detector = AdversaryDetection(self.config, scenario_code='S3')
        self.behavior_observer = BehaviorObserver(self.config, self.num_devices)

        # Single-model unification: S3 uses the SAME horizontal update law as S1.
        # This object is the only horizontal evolution implementation.
        from trust_computation.horizontal_trust_evolution import HorizontalTrustEvolution
        self.trust_evolution = HorizontalTrustEvolution(
            self.config, self.behavior_observer, self.num_devices, self.num_time_steps
        )

        # T5.1: shared evidence store (outcomes, ratings, neighbour feedback).
        from simulation_scenarios.evidence_records import EvidenceStore
        self.evidence_store = EvidenceStore(
            self.num_devices, window=20,
            seed=self.seed if self.seed is not None else 0,
        )
        # The store must be attached to the canonical evolution law, otherwise
        # it is created but never written to and the interaction-outcome,
        # peer-rating and neighbour-feedback evidence all silently vanish.
        self.trust_evolution.attach_evidence_store(self.evidence_store)
        # Tier-3 joint fusion configuration (floors, policy, weights).
        # Validated at load: raises if missing or if weights do not sum to 1.
        self.fusion_cfg = resolve_fusion_config(self.config.model_cfg)

        # Keep the legacy attributes for backward compatibility with callers
        # and reporting that read them directly.
        self.horizontal_weight = self.fusion_cfg['w_h']
        self.vertical_weight = self.fusion_cfg['w_v']

        self.vertical_assessor: Optional[SharedVerticalAssessor] = None
        
        # Results storage
        self.results = {
            'horizontal_trust': None,
            'vertical_trust': None,
            'joint_trust': None,
            'trust_interdependence': None,
            'adversary_detection': None
        }
        
        # Interaction frequency tracking for formal model weighting
        self.interaction_frequencies = np.zeros((self.num_devices, self.num_devices))
        
        mode_str = "QUICK MODE" if self.config.quick_mode else "FULL MODE"
        infra_status = "with infrastructure failures" if self.enable_infrastructure_failures else "without infrastructure failures"
        logger.info(f"Initialized {self.scenario_name} simulation with {self.num_devices} devices ({mode_str}, {infra_status})")
    
    def generate_synthetic_data(self):
        """Generate synthetic data for joint trust simulation, or load from frozen inputs."""
        if self.frozen_input_dir:
            logger.info(f"Loading frozen inputs from {self.frozen_input_dir}")
            self._load_frozen_inputs()
        else:
            logger.info("Generating synthetic data for joint trust simulation...")
            self._generate_fresh_inputs()
        
        # T2.3: copula-derived prior for trust initialization (S3 parity with S1).
        self.trust_timeseries = self._generate_trust_prior()
        
        # T1.1: bind each device to a service template + requirement vector.
        from simulation_scenarios.evidence_scaffold import annotate_devices, assert_label_blind
        annotate_devices(self.config, self.device_data, seed=self.seed)

        # T6.3: label-blindness guard (no cohort label in inference inputs).
        assert_label_blind(self.device_data, context=self.scenario_name)
        
        # Generate horizontal relationships
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        self.horizontal_relationships = generator.generate_horizontal_relationships(self.device_data)
        
        # Assign cohorts before behavioral QoS is generated.
        self._initialize_device_categories()

        # Behaviour profiles (P1/P3) — latent behaviour evidence. The
        # horizontal channel consumes only these; infrastructure metrics never
        # enter it.
        from simulation_data.behaviour_profile import annotate_devices_with_behaviour
        device_classes = {}
        for i in getattr(self, "normal_indices", []):
            device_classes[self.device_data[i]["device_id"]] = "normal"
        for i in getattr(self, "malfunctioning_indices", []):
            device_classes[self.device_data[i]["device_id"]] = "malfunctioning"
        self.behaviour_profiles = annotate_devices_with_behaviour(
            self.device_data, device_classes, seed=self.seed
        )
        # Generate service quality metrics
        self.service_quality_data = self.generate_service_quality_data()
        
        # Generate adversary ground truth for validation
        self.adversary_ground_truth = self.generate_adversary_ground_truth()
        
        logger.info(f"Prepared data for {len(self.device_data)} devices and infrastructure components")

    def _load_frozen_inputs(self):
        """Load device/infrastructure/service-quality data and cohort indices
        from a frozen input snapshot so the run replays the exact inputs."""
        import json
        from simulation_scenarios.frozen_inputs import load_frozen, frozen_path
        path = frozen_path(self.frozen_input_dir, "S3", self.seed)
        if not os.path.exists(path):
            # Fallback: the legacy single frozen file name.
            legacy = Path(self.frozen_input_dir) / "S3_seed-21_inputs.json"
            if legacy.exists():
                path = legacy
            else:
                raise FileNotFoundError(f"Frozen input file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.device_data = data.get("device_data") or []
        self.infrastructure_data = data.get("infrastructure_data") or {}
        self.service_quality_data = data.get("service_quality_data")
        self.behaviour_profiles = data.get("behaviour_profiles")
        derived = data.get("derived") or {}
        self.trust_relationships = derived.get("trust_relationships")
        self.trust_timeseries = derived.get("trust_timeseries")
        if data.get("normal_indices") is not None:
            self.normal_indices = np.asarray(data["normal_indices"], dtype=int).ravel()
        if data.get("malfunctioning_indices") is not None:
            self.malfunctioning_indices = np.asarray(data["malfunctioning_indices"], dtype=int).ravel()
        if data.get("adversary_indices") is not None:
            self.adversary_indices = np.asarray(data["adversary_indices"], dtype=int).ravel()
        if isinstance(self.service_quality_data, dict):
            self.service_quality_data = {
                k: (np.asarray(v) if isinstance(v, (list, tuple)) else v)
                for k, v in self.service_quality_data.items()
            }
        logger.info(f"Loaded frozen S3 inputs from {path} ({len(self.device_data)} devices)")
    
    def _generate_fresh_inputs(self):
        """Generate fresh synthetic inputs (original behavior)."""
        logger.info("Generating synthetic data for joint trust simulation...")
        
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        
        # Generate device data
        self.device_data = generator.generate_device_data(self.num_devices)

        # T1.1: bind each device to a service template + requirement vector.
        from simulation_scenarios.evidence_scaffold import annotate_devices, assert_label_blind
        annotate_devices(self.config, self.device_data, seed=self.seed)

        # T6.3: label-blindness guard (no cohort label in inference inputs).
        assert_label_blind(self.device_data, context=self.scenario_name)
        
        # Generate horizontal relationships
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        self.horizontal_relationships = generator.generate_horizontal_relationships(self.device_data)
        
        # Generate infrastructure data
        self.infrastructure_data = self.generate_infrastructure_data()

        # Assign cohorts before behavioral QoS is generated.
        self._initialize_device_categories()

        # Behaviour profiles (P1/P3) — latent behaviour evidence. The
        # horizontal channel consumes only these; infrastructure metrics never
        # enter it.
        from simulation_data.behaviour_profile import annotate_devices_with_behaviour
        device_classes = {}
        for i in getattr(self, "normal_indices", []):
            device_classes[self.device_data[i]["device_id"]] = "normal"
        for i in getattr(self, "malfunctioning_indices", []):
            device_classes[self.device_data[i]["device_id"]] = "malfunctioning"
        self.behaviour_profiles = annotate_devices_with_behaviour(
            self.device_data, device_classes, seed=self.seed
        )
        # Generate service quality metrics
        self.service_quality_data = self.generate_service_quality_data()
        
        # Generate adversary ground truth for validation
        self.adversary_ground_truth = self.generate_adversary_ground_truth()
        
        logger.info(f"Generated data for {len(self.device_data)} devices and infrastructure components")

    def _generate_trust_prior(self):
        """Generate trust prior timeseries from copula generator."""
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        return generator.generate_trust_timeseries(self.device_data, self.num_time_steps)
    
    def generate_infrastructure_data(self):
        """Generate infrastructure component data with device path mappings"""
        # Include WAN nodes if infrastructure failures are enabled
        num_wan = self.num_wan_nodes if self.enable_infrastructure_failures else 0
        self.infrastructure_generator = InfrastructureDataGenerator(
            self.num_mec_servers, self.num_cloud_servers,
            self.num_radio_nodes, num_wan
        )
        infrastructure = self.infrastructure_generator.generate_infrastructure_with_paths(self.num_devices)
        
        # Add formal model parameters (similar to S2) when failures are enabled
        if self.enable_infrastructure_failures:
            for i, mec in enumerate(infrastructure['mec_servers']):
                if 'proc_latency' not in mec:
                    mec['proc_latency'] = np.random.uniform(10, 50)
            
            for i, radio in enumerate(infrastructure['radio_nodes']):
                if 'reliability' not in radio:
                    radio['reliability'] = np.random.uniform(0.8, 0.95)
                if 'packet_loss' not in radio:
                    radio['packet_loss'] = np.random.uniform(0.01, 0.05)
                if 'bandwidth' not in radio:
                    radio['bandwidth'] = np.random.uniform(50, 150)
        
        return infrastructure

    def _initialize_device_categories(self):
        """Assign validation cohorts without passing labels into trust updates.
        
        Sequential assignment: normal -> malfunctioning -> adversary.
        This ensures consistent clustering in visualizations.
        """
        s3_config = self.config.joint_trust_scenario_config
        adversary_ratio = 0.01
        if self.scenario_name.startswith('S3') and s3_config.get('malfunction_only', False):
            adversary_ratio = 0.0
        num_adversaries = int(self.num_devices * adversary_ratio)
        if adversary_ratio > 0 and num_adversaries == 0 and self.num_devices > 0:
            num_adversaries = 1

        malf_config = getattr(self.config, 'malfunctioning_device_config', {})
        scenario_overrides = malf_config.get('scenario_overrides', {})
        s3_override = scenario_overrides.get('S3', {})
        malfunctioning_ratio = s3_override.get(
            'malfunctioning_ratio',
            malf_config.get('malfunctioning_ratio', self.evidence_defaults.get('malfunction','malfunctioning_ratio')),
        )
        num_malfunctioning = int(self.num_devices * malfunctioning_ratio)

        # Sequential assignment: normal -> malfunctioning -> adversary
        num_normal = self.num_devices - num_malfunctioning - num_adversaries
        self.normal_indices = np.arange(num_normal, dtype=int)
        self.malfunctioning_indices = np.arange(num_normal, num_normal + num_malfunctioning, dtype=int)
        self.adversary_indices = np.arange(num_normal + num_malfunctioning, self.num_devices, dtype=int)

    def generate_adversary_ground_truth(self):
        """Generate ground truth adversary labels for validation"""
        ground_truth = np.zeros(self.num_devices, dtype=bool)
        ground_truth[self.adversary_indices] = True
        logger.info(
            "Generated ground truth with %d adversaries",
            len(self.adversary_indices),
        )
        return ground_truth
    
    def generate_service_quality_data(self):
        """Generate service quality metrics with malfunction device degradation"""
        qos_generator = ServiceQualityGenerator(self.config, self.num_devices)
        service_quality = qos_generator.generate_base_service_quality()
        
        # S3-specific: Apply malfunction device degradation
        malf_config = getattr(self.config, 'malfunctioning_device_config', {})
        malf_modes = malf_config.get('malfunction_modes', {})
        
        if hasattr(self, 'malfunctioning_indices') and len(self.malfunctioning_indices) > 0:
            for malf_idx in self.malfunctioning_indices:
                mode_choice = np.random.rand()
                if mode_choice < malf_modes.get('dropout', {}).get('probability', self.evidence_defaults.get('malfunction','probability')):
                    severity = np.random.uniform(*malf_modes.get('dropout', {}).get('severity_range', (0.1, 0.4)))
                    service_quality['availability'][malf_idx] *= (1 - severity)
                elif mode_choice < 0.7:
                    latency_cfg = malf_modes.get('noisy_latency', {})
                    latency_increase = np.random.uniform(*latency_cfg.get('latency_increase_range', (50, 200)))
                    service_quality['latency'][malf_idx] += latency_increase
                else:
                    throughput_cfg = malf_modes.get('throughput_sag', {})
                    degradation = np.random.uniform(*throughput_cfg.get('throughput_degradation_range', (0.2, 0.6)))
                    service_quality['throughput'][malf_idx] *= (1 - degradation)
        
        # Clip values to realistic ranges
        service_quality['latency'] = np.clip(service_quality['latency'], 10, 200)
        service_quality['availability'] = np.clip(service_quality['availability'], 0.5, 1.0)
        service_quality['throughput'] = np.clip(service_quality['throughput'], 10, 500)
        
        return service_quality
    
    def compute_horizontal_trust(self):
        """Compute horizontal trust component using S1-style realistic approach"""
        logger.info("Computing horizontal trust component with realistic initialization...")
        
        # FIX: Use S1-style realistic initialization instead of CRF matrix diagonal
        s3_config = self.config.joint_trust_scenario_config
        num_adversaries = len(self.adversary_indices)
        num_malfunctioning = len(self.malfunctioning_indices)
        num_normal = len(self.normal_indices)

        # Initialize adversary realism states (skip when there are no adversaries)
        if len(self.adversary_indices) > 0:
            # Heterogeneous capabilities encourage overlap and reduced separability (Tier 2)
            cap_range = s3_config['trust_init']['adversary_capability_range']
            self.adversary_capability = {int(i): float(np.random.uniform(*cap_range)) for i in self.adversary_indices}
            # Cluster adversaries into a few groups to enable correlated on–off behavior
            num_clusters = max(2, min(4, len(self.adversary_indices) // max(1, self.num_devices // 50) or 2))
            clusters = [[] for _ in range(num_clusters)]
            for k, adv in enumerate(self.adversary_indices):
                clusters[k % num_clusters].append(int(adv))
            self.adversary_clusters = clusters
            # Cluster phases toggle stochastically over time
            self.cluster_states = {idx: {'phase': 'good', 'since': 0} for idx in range(len(self.adversary_clusters))}
        else:
            self.adversary_capability = {}
            self.adversary_clusters = []
            self.cluster_states = {}
        
        horizontal_trust_evolution = []
        
        for t in range(self.num_time_steps):
            if t == 0:
                # Check initialization policy (Tier 2)
                s3_config = self.config.joint_trust_scenario_config
                init_policy = s3_config.get('initialization_policy', {})
                device_init_mode = init_policy.get('devices', 'unbiased_random')  # Default to unbiased_random
                
                current_trust = np.zeros(self.num_devices)
                
                if device_init_mode == 'copula_prior':
                    # T2.3: copula-derived mean-reverting prior, consistent with
                    # the validated device dependence structure.
                    if hasattr(self, 'trust_timeseries') and self.trust_timeseries is not None:
                        current_trust = np.asarray(self.trust_timeseries[0], dtype=float).reshape(-1).copy()
                        current_trust = np.clip(current_trust, 0.1, 0.9)
                    else:
                        uniform_value = init_policy.get('uniform_value', self.evidence_defaults.get('malfunction','uniform_value'))
                        current_trust = np.full(self.num_devices, uniform_value, dtype=float)
                    logger.info(
                        f"Copula-prior initialization: mean={current_trust.mean():.3f}"
                        f"±{current_trust.std():.3f}"
                    )
                    logger.info(f"  Normal: {num_normal}, Malfunctioning: {num_malfunctioning}, Adversary: {num_adversaries}")
                elif device_init_mode == 'uniform':
                    # Zero-knowledge baseline: all devices start at uniform trust
                    uniform_value = init_policy.get('uniform_value', self.evidence_defaults.get('malfunction','uniform_value'))
                    current_trust[:] = uniform_value
                    logger.info(f"Uniform initialization: all {self.num_devices} devices start at trust={uniform_value}")
                    logger.info(f"  Normal: {num_normal} devices")
                    logger.info(f"  Adversary: {num_adversaries} devices")
                elif device_init_mode == 'unbiased_random':
                    # Unbiased random initialization: all devices from same distribution (no device-type bias)
                    init_range = init_policy.get('initial_trust_range', [0.4, 0.6])
                    current_trust[:] = np.random.uniform(init_range[0], init_range[1], self.num_devices)
                    logger.info(f"Unbiased random initialization: all {self.num_devices} devices from range [{init_range[0]}, {init_range[1]}]")
                    logger.info(f"  Mean trust: {current_trust.mean():.3f}±{current_trust.std():.3f}")
                    logger.info(f"  Normal: {num_normal}, Malfunctioning: {num_malfunctioning}, Adversary: {num_adversaries}")
                else:
                    # Unknown mode name. Fail loudly rather than silently
                    # falling back to cohort-seeded trust (P7).
                    raise ValueError(
                        f"Unknown initialization_policy.devices value {device_init_mode!r}. "
                        "Expected one of: 'copula_prior', 'uniform', 'unbiased_random'."
                    )
            else:
                # BEHAVIOR-BASED: Trust evolution (no device type indices passed)
                current_trust = self.update_horizontal_trust_step_s3(
                    t, horizontal_trust_evolution[-1], None, None  # No device type indices
                )
            
            horizontal_trust_evolution.append(current_trust.copy())
        
        self.results['horizontal_trust'] = np.array(horizontal_trust_evolution)
        self.results['adversary_indices'] = self.adversary_indices
        self.results['malfunctioning_indices'] = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        self.results['normal_indices'] = self.normal_indices
        logger.info("Horizontal trust computation completed with realistic dynamics")
    
    def update_horizontal_trust_step_s3(self, time_step, previous_trust, normal_indices=None, adversary_indices=None):
        """Horizontal trust update for S3.

        Uses the SHARED horizontal update law (the same one S1 uses), reached
        through ``HorizontalTrustEvolution``. This method previously carried its
        own copy of the update logic with an uncapped positive-reinforcement
        term; that copy is archived at
        ``.kilo/archived-codes/joint_trust_update_horizontal_trust_step_s3_uncapped.py``
        and must not be reinstated.

        The ``normal_indices`` / ``adversary_indices`` parameters are accepted for
        signature compatibility and are deliberately unused: cohort labels must
        not enter the trust update (see the label-blindness guard).
        """
        del normal_indices, adversary_indices  # labels must not enter inference
        return self.trust_evolution.update_trust_step(
            time_step, previous_trust, self.service_quality_data,
            self.device_data, scenario="S3"
        )

    def _update_adversary_cluster_phases(self, time_step: int) -> None:
        """Toggle adversary cluster phases with stochastic durations (Tier 2)."""
        cluster_cfg = self.config.joint_trust_scenario_config['adversary_clusters']
        # Phase durations: short/medium/long with probabilities
        for idx, state in self.cluster_states.items():
            state['since'] = state.get('since', self.evidence_defaults.get('interaction','time_step')) + 1
            # ADD JITTER: Randomize transition probability to break synchronization patterns
            base_p = cluster_cfg['base_transition_prob_good'] if state['phase'] == 'good' else cluster_cfg['base_transition_prob_bad']
            jitter = np.random.uniform(*cluster_cfg['jitter_range'])
            p_transition = min(cluster_cfg['max_transition_prob'], 
                             base_p + cluster_cfg['time_influence_factor'] * state['since'] + jitter)
            p_transition = max(cluster_cfg['min_transition_prob'], p_transition)
            if np.random.rand() < p_transition:
                state['phase'] = 'bad' if state['phase'] == 'good' else 'good'
                state['since'] = int(np.random.uniform(0, 3))  # Random initial offset 0-3 steps
    
    def _calculate_frequency_based_weights(self, device_id: int) -> np.ndarray:
        """
        Calculate frequency-based neighbor weights according to formal model
        w_ij = frequency_ij / ∑frequency_ik
        """
        # Get interaction frequencies for this device
        device_frequencies = self.interaction_frequencies[device_id, :]
        
        # Calculate total frequency for normalization
        total_frequency = np.sum(device_frequencies)
        
        if total_frequency > 0:
            # Formal model: w_ij = frequency_ij / ∑frequency_ik
            weights = device_frequencies / total_frequency
        else:
            # Fallback to equal weights if no interactions recorded
            weights = np.ones(self.num_devices) / self.num_devices
            weights[device_id] = 0  # No self-weight
        
        return weights
    
    def compute_vertical_trust(self):
        """Compute vertical trust using Factor Graph approach with device path mapping"""
        logger.info("Computing vertical trust with Factor Graph propagation...")
        
        # Get device path mappings
        device_paths = self.infrastructure_data.get('device_paths', {})
        if not device_paths:
            logger.warning("No device paths found in infrastructure data, generating default mappings")
            device_paths = {
                'radio': np.random.choice(self.num_radio_nodes, self.num_devices),
                'mec': np.random.choice(self.num_mec_servers, self.num_devices),
                'wan': np.random.choice(self.num_wan_nodes, self.num_devices) if self.num_wan_nodes > 0 else np.zeros(self.num_devices, dtype=int),
                'cloud': np.random.choice(self.num_cloud_servers, self.num_devices),
            }
        
        # Initialize results arrays
        self.results['vertical_trust'] = np.zeros((self.num_time_steps, self.num_devices))
        self.results['mec_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['mec_servers'])))
        self.results['cloud_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['cloud_servers'])))
        self.results['radio_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['radio_nodes'])))
        self.results['wan_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data.get('wan_nodes', []))))
        
        # Compute vertical trust using factor graph propagation
        for t in range(self.num_time_steps):
            if t == 0:
                # Initialize with diverse vertical trust values (Tier 2).
                # The shared service-scoped assessor provides the initial T_V.
                s3_config = self.config.joint_trust_scenario_config
                v_range = s3_config['trust_init']['vertical_trust_range']
                current_vertical_trust = np.random.uniform(*v_range, self.num_devices)
                device_ids = [d["device_id"] for d in self.device_data]
                self.vertical_assessor = SharedVerticalAssessor(
                    service_id="default_service",
                    seed=self.seed,
                    wan_required=self.enable_infrastructure_failures and self.num_wan_nodes > 0,
                    config=self.config,
                )
                # T1.1 + doc 11 §4: device records carry the QoS requirement
                # used for path-scoped end-to-end quality.
                self.vertical_assessor.device_data = self.device_data
                self.vertical_assessor.setup(device_ids, self.infrastructure_data, t)
                logger.info(
                    "Initialized vertical trust: %.3f±%.3f (service T_V=%.4f)",
                    current_vertical_trust.mean(),
                    current_vertical_trust.std(),
                    self.vertical_assessor.last_assessment.posterior_service_trust
                    if self.vertical_assessor.last_assessment
                    else 0.5,
                )

                # Record component trust at t=0 as well. Without this the
                # per-layer traces keep their preallocated value of exactly 0
                # for the first step, so every infrastructure curve begins at
                # zero and jumps to its true level at t=1 — which reads as a
                # spurious discontinuity in the divergence figure.
                _cm0 = self.vertical_assessor.component_marginals
                for _layer_key, _layer_field, _res_key in (
                    ('mec', 'mec_servers', 'mec_trust'),
                    ('cloud', 'cloud_servers', 'cloud_trust'),
                    ('radio', 'radio_nodes', 'radio_trust'),
                    ('wan', 'wan_nodes', 'wan_trust'),
                ):
                    _ents = self.infrastructure_data.get(_layer_field, [])
                    _arr = np.zeros(len(_ents))
                    for _i, _ent in enumerate(_ents):
                        _cid = _ent.get('entity_id') or _ent.get('id') or f"{_layer_key}-{_i}"
                        _arr[_i] = _cm0.get(_cid, 0.5)
                    self.results[_res_key][0] = _arr
            else:
                # Apply infrastructure failures if enabled.
                if self.enable_infrastructure_failures:
                    for sched in self.failure_schedule:
                        if t == sched['step']:
                            self._apply_failure_once(layer=sched['layer'], idx=sched['index'], time_step=t)

                # Refresh the shared service-scoped assessor with the new evidence.
                # Failures are applied to self.infrastructure_data before refresh, so the
                # factor graph re-infers component marginals reflecting the failure.
                self.vertical_assessor.refresh_evidence(self.infrastructure_data, t)

                # --- Per-device trust: path-aware aggregation of serving component trusts ---
                # Optional WAN/Cloud use -1 as the explicit ABSENCE sentinel (see
                # generator generate_device_path_mapping). 0 is a valid component
                # index, so -1 (and/or uses_* flags) must be excluded, not clamped
                # to 0 — otherwise absent resources are misread as component 0.
                comp_marginals = self.vertical_assessor.component_marginals
                device_paths = self.infrastructure_data.get('device_paths', {})
                r_paths = device_paths.get('radio', np.zeros(self.num_devices, dtype=int))
                m_paths = device_paths.get('mec', np.zeros(self.num_devices, dtype=int))
                c_paths = device_paths.get('cloud', np.full(self.num_devices, -1, dtype=int))
                w_paths = device_paths.get('wan', np.full(self.num_devices, -1, dtype=int))
                uses_wan = device_paths.get('uses_wan')
                uses_cloud = device_paths.get('uses_cloud')
                if uses_wan is None:
                    uses_wan = (w_paths >= 0)
                if uses_cloud is None:
                    uses_cloud = (c_paths >= 0)

                def layer_trust(layer_key, entities):
                    comp_marginals = self.vertical_assessor.component_marginals
                    arr = np.zeros(len(entities))
                    for i, ent in enumerate(entities):
                        cid = ent.get('entity_id') or ent.get('id') or f"{layer_key}-{i}"
                        arr[i] = comp_marginals.get(cid, 0.5)
                    return arr

                mec_trust = layer_trust('mec', self.infrastructure_data['mec_servers'])
                cloud_trust = layer_trust('cloud', self.infrastructure_data['cloud_servers'])
                radio_trust = layer_trust('radio', self.infrastructure_data['radio_nodes'])
                wan_trust = layer_trust('wan', self.infrastructure_data.get('wan_nodes', []))

                # Store component trust arrays for divergence visualization
                self.results['mec_trust'][t] = mec_trust
                self.results['cloud_trust'][t] = cloud_trust
                self.results['radio_trust'][t] = radio_trust
                self.results['wan_trust'][t] = wan_trust

                current_vertical_trust = np.zeros(self.num_devices)
                for di in range(self.num_devices):
                    # radio/mec are mandatory (always a valid index)
                    r_idx = min(max(int(r_paths[di]), 0), len(radio_trust) - 1) if len(radio_trust) > 0 else 0
                    m_idx = min(max(int(m_paths[di]), 0), len(mec_trust) - 1) if len(mec_trust) > 0 else 0
                    # optional cloud/wan: include ONLY if actually assigned (>=0 and flag true)
                    c_used = (c_paths[di] >= 0) and bool(uses_cloud[di]) if len(cloud_trust) > 0 else False
                    w_used = (w_paths[di] >= 0) and bool(uses_wan[di]) if len(wan_trust) > 0 else False
                    c_idx = min(max(int(c_paths[di]), 0), len(cloud_trust) - 1) if c_used else 0
                    w_idx = min(max(int(w_paths[di]), 0), len(wan_trust) - 1) if w_used else 0

                    r_t = radio_trust[r_idx] if len(radio_trust) > 0 else 0.5
                    m_t = mec_trust[m_idx] if len(mec_trust) > 0 else 0.5
                    c_t = cloud_trust[c_idx] if (c_used and len(cloud_trust) > 0) else None
                    w_t = wan_trust[w_idx] if (w_used and len(wan_trust) > 0) else None

                    path_vals = [r_t, m_t]
                    if c_t is not None:
                        path_vals.append(c_t)
                    if w_t is not None:
                        path_vals.append(w_t)
                    path_vals = np.array([v for v in path_vals if v is not None and v > 0], dtype=float)
                    if len(path_vals) > 0:
                        current_vertical_trust[di] = float(np.exp(np.mean(np.log(np.clip(path_vals, 1e-3, 1.0)))))
                    else:
                        current_vertical_trust[di] = 0.5

            self.results['vertical_trust'][t] = current_vertical_trust
        
        logger.info("Vertical trust computation with Factor Graph propagation completed")

    def _apply_failure_once(self, layer: str, idx: int, time_step: int) -> None:
        """Apply infrastructure failure at scheduled time step (similar to S2)"""
        if not hasattr(self, 'infrastructure_data') or self.infrastructure_data is None:
            logger.warning(f"Cannot apply failure: infrastructure_data not initialized")
            return
        
        s3_config = self.config.joint_trust_scenario_config
        failure_impact = s3_config['infrastructure'].get('failure_impact', {})
        
        applied_labels = []
        if layer == 'MEC' and idx < len(self.infrastructure_data['mec_servers']):
            mec = self.infrastructure_data['mec_servers'][idx]
            mec['cpu_utilization'] = min(0.99, self.evidence_defaults.resolve('component','cpu_utilization',mec,context='mec failure') + failure_impact['cpu_utilization_increase'])
            mec['success_rate'] = max(0.05, self.evidence_defaults.resolve('component','success_rate',mec,context='mec failure') - failure_impact['success_rate_decrease'])
            mec['trust_level'] = max(0.05, self.evidence_defaults.resolve('trust_baseline','mec',mec,context='mec failure') * failure_impact['trust_level_multiplier'])
            if 'proc_latency' in mec:
                mec['proc_latency'] = min(200, self.evidence_defaults.resolve('component','proc_latency',mec,context='mec failure') * failure_impact['proc_latency_multiplier'])
            label = f"MEC-{idx+1}"
            self.failure_events.append({'layer': 'MEC', 'id': label, 'step': time_step})
            applied_labels.append(label)
        elif layer == 'Cloud' and idx < len(self.infrastructure_data['cloud_servers']):
            cloud = self.infrastructure_data['cloud_servers'][idx]
            cloud['cpu_utilization'] = min(0.98, self.evidence_defaults.resolve('component','cpu_utilization',cloud,context='cloud failure') +
                                           failure_impact['cpu_utilization_increase'])
            cloud['success_rate'] = max(0.50, self.evidence_defaults.resolve('component','success_rate',cloud,context='cloud failure') - failure_impact['cloud_success_rate_decrease'])
            cloud['trust_level'] = max(0.10, self.evidence_defaults.resolve('trust_baseline','cloud',cloud,context='cloud failure') * failure_impact['cloud_trust_multiplier'])
            label = f"Cloud-{idx+1}"
            self.failure_events.append({'layer': 'Cloud', 'id': label, 'step': time_step})
            applied_labels.append(label)
        elif layer == 'Radio' and idx < len(self.infrastructure_data['radio_nodes']):
            radio = self.infrastructure_data['radio_nodes'][idx]
            radio['success_rate'] = max(0.30, self.evidence_defaults.resolve('component','success_rate',radio,context='radio failure') - failure_impact['radio_success_rate_decrease'])
            radio['trust_level'] = max(0.10, self.evidence_defaults.resolve('trust_baseline','radio',radio,context='radio failure') * failure_impact['radio_trust_multiplier'])
            if 'reliability' in radio:
                radio['reliability'] = max(0.3, self.evidence_defaults.resolve('component','reliability',radio,context='radio failure') * 0.5)
            label = f"Radio-{idx+1}"
            self.failure_events.append({'layer': 'Radio', 'id': label, 'step': time_step})
            applied_labels.append(label)
        elif layer == 'WAN' and idx < len(self.infrastructure_data.get('wan_nodes', [])):
            wan = self.infrastructure_data['wan_nodes'][idx]
            # WAN records carry ``packet_loss_rate`` (the key the evidence
            # builder actually reads), not ``packet_loss``. Guarding on
            # ``packet_loss`` silently skipped the mutation, so WAN failures
            # had no effect on the factor graph at all.
            loss_key = 'packet_loss_rate' if 'packet_loss_rate' in wan else 'packet_loss'
            if loss_key in wan:
                wan[loss_key] = min(
                    0.95,
                    self.evidence_defaults.resolve('component', loss_key, wan, context='wan failure')
                    + failure_impact['wan_packet_loss_increase'],
                )
            wan['trust_level'] = max(0.10, self.evidence_defaults.resolve('trust_baseline','wan',wan,context='wan failure') * failure_impact['wan_trust_multiplier'])
            label = f"WAN-{idx+1}"
            self.failure_events.append({'layer': 'WAN', 'id': label, 'step': time_step})
            applied_labels.append(label)
        if applied_labels:
            logger.info(f"S3: Applied infrastructure failures at t={time_step}: {applied_labels}")
     
    def _is_component_failed(self, layer: str, idx: int, time_step: int) -> bool:
        """Check if an infrastructure component has failed by the given time step"""
        for event in self.failure_events:
            if event['layer'] == layer and event['step'] <= time_step:
                # Extract index from label (e.g., "MEC-1" -> index 0)
                try:
                    event_idx = int(event['id'].split('-')[1]) - 1
                    if event_idx == idx:
                        return True
                except (ValueError, IndexError):
                    continue
        return False

    def compute_joint_trust(self):
        """Compute joint trust by fusing the horizontal and vertical channels.

        The aggregation rule is configuration, not code: see
        ``joint_fusion`` in ``model_parameters.yaml`` and
        ``trust_computation/joint_fusion.py``.

        The active rule and its effect are recorded in
        ``self.results['fusion_info']`` so every run reports the mechanism that
        produced its numbers.
        """
        logger.info("Computing joint trust...")

        if self.results['horizontal_trust'] is None or self.results['vertical_trust'] is None:
            raise ValueError("Both horizontal and vertical trust must be computed first")

        joint_trust, fusion_info = fuse(
            self.results['horizontal_trust'],
            self.results['vertical_trust'],
            self.fusion_cfg,
        )

        # REMOVED: Double adversary decline pattern that made adversaries too easy to detect
        # Adversarial behavior is already modeled in horizontal trust computation with
        # sophisticated attacks (mimicry, clustered on-off, heterogeneity, poisoning)
        # Adding another linear decline here creates an obvious detection signal

        self.results['joint_trust'] = joint_trust
        self.results['fusion_info'] = fusion_info

        logger.info("Joint trust computation completed: %s", describe_fusion(self.fusion_cfg))
        logger.info(
            "Fusion effect: %d/%d elements breached a floor; "
            "mean T_H=%.4f T_V=%.4f -> T_J=%.4f",
            fusion_info['breached_elements'],
            joint_trust.size,
            fusion_info['mean_horizontal'],
            fusion_info['mean_vertical'],
            fusion_info['mean_joint'],
        )

    def analyze_trust_interdependence(self):
        """Analyze interdependence between horizontal and vertical trust"""
        horizontal_trust = self.results.get('horizontal_trust')
        vertical_trust = self.results.get('vertical_trust')
        
        logger.info(f"analyze_trust_interdependence: horiz={horizontal_trust.shape if horizontal_trust is not None else None}, "
                   f"vert={vertical_trust.shape if vertical_trust is not None else None}, "
                   f"expected_steps={self.num_time_steps}")
        
        if horizontal_trust is None or vertical_trust is None:
            logger.warning("Cannot analyze trust interdependence: horizontal_trust or vertical_trust is None")
            return
        
        interdependence_metrics = TrustInterdependenceAnalyzer.analyze_correlation(
            horizontal_trust, vertical_trust, self.num_time_steps, self.num_devices
        )
        
        self.results['trust_interdependence'] = interdependence_metrics
        num_correlations = len(interdependence_metrics.get('time_correlations', []))
        logger.info(f"Trust interdependence analysis completed. Mean correlation: {interdependence_metrics['mean_correlation']:.3f}, "
                   f"Time correlations: {num_correlations}/{self.num_time_steps}")

    def _convert_relationships_to_matrix(self, relationships, device_data):
        """Convert relationships list to matrix format for adversary detection"""
        num_devices = len(device_data)
        relationship_matrix = np.zeros((num_devices, num_devices))
        
        # Create device ID to index mapping
        device_id_to_index = {device['device_id']: i for i, device in enumerate(device_data)}
        
        # Fill the matrix
        for rel in relationships:
            source_idx = device_id_to_index.get(rel['source_device'])
            target_idx = device_id_to_index.get(rel['target_device'])
            
            if source_idx is not None and target_idx is not None:
                # Use relationship_strength as trust value
                trust_value = rel['relationship_strength']
                relationship_matrix[source_idx, target_idx] = trust_value
                relationship_matrix[target_idx, source_idx] = trust_value  # Symmetric
        
        return relationship_matrix

    def detect_adversaries_joint(self):
        """Detect adversaries using joint trust evolution with corrected detection"""
        logger.info("Detecting adversaries using joint trust evolution...")
        
        if self.results['joint_trust'] is None:
            raise ValueError("Joint trust must be computed first")
        
        # Convert horizontal relationships to matrix format
        relationship_matrix = self._convert_relationships_to_matrix(self.horizontal_relationships, self.device_data)
        
        # Use corrected adversary detection on joint trust evolution
        joint_trust_evolution = self.results['joint_trust']
        
        # Transpose to match expected format [time_steps x num_devices]
        detection_result = self.adversary_detector.detect_adversaries(
            trust_evolution=joint_trust_evolution,
            device_relationships=relationship_matrix,
            ground_truth=self.adversary_ground_truth,
            horizontal_trust=self.results['horizontal_trust'],
            vertical_trust=self.results['vertical_trust']
        )
        
        # Store comprehensive results
        self.results['adversary_detection'] = {
            'detected_indices': detection_result.detected_indices,
            'anomaly_scores': detection_result.anomaly_scores,
            'criteria_scores': detection_result.criteria_scores,
            'detection_threshold': detection_result.detection_threshold,
            'detection_rate': detection_result.detection_rate,
            'performance_metrics': detection_result.performance_metrics,
            'roc_curves': detection_result.roc_curves,  # Store ROC curves for AUC extraction
            'ground_truth': self.adversary_ground_truth
        }
        
        # Log results
        if detection_result.performance_metrics:
            metrics = detection_result.performance_metrics
            logger.info(f"Adversary detection completed:")
            logger.info(f"  Detection rate: {detection_result.detection_rate:.1%}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1-score: {metrics['f1_score']:.3f}")
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
        else:
            logger.info(f"Adversary detection completed. Detection rate: {detection_result.detection_rate:.1%}")

    def generate_visualizations(self, manuscript_filter: Optional[str] = None):
        """Generate visualization plots for joint trust simulation"""
        logger.info("Generating visualizations...")
        
        # Store manuscript filter for use in sub-methods
        self._manuscript_filter = manuscript_filter
        
        # Check if this is the last seed - if so, aggregate from all seeds
        seed_index = int(os.environ.get('SEED_INDEX', '1'))
        total_seeds = int(os.environ.get('TOTAL_SEEDS', '1'))
        version_tag = os.environ.get('SIM_VERSION') or os.environ.get('FIG_VERSION')
        
        # Aggregate detection data if last seed
        aggregated_data = None
        original_detection = None
        
        if seed_index == total_seeds and total_seeds > 1 and version_tag:
            logger.info(f"Last seed ({seed_index}/{total_seeds}): Aggregating detection data from all {total_seeds} seeds...")
            # Get seed_start from environment or calculate from current seed
            seed_start_env = os.environ.get('SEED_START')
            if seed_start_env:
                seed_start = int(seed_start_env)
            else:
                current_seed = self.seed if self.seed is not None else 1001
                seed_start = current_seed - (total_seeds - 1)
            aggregated_data = self._aggregate_detection_data_from_all_seeds(version_tag, seed_start, total_seeds)
            
            if aggregated_data is not None:
                # Temporarily replace results with aggregated data for visualization
                original_detection = self.results.get('adversary_detection', {}).copy()
                
                # Update with aggregated data
                if 'adversary_detection' not in self.results:
                    self.results['adversary_detection'] = {}
                self.results['adversary_detection'].update(aggregated_data['adversary_detection'])
                
                logger.info(f"Aggregated {total_seeds} seeds for visualization")
        
        # Create output directories - save to both main and version-specific folders
        fig_version = os.environ.get('FIG_VERSION')
        main_output_dir = f"docs/images/{self.scenario_name}"
        os.makedirs(main_output_dir, exist_ok=True)
        
        if fig_version:
            version_output_dir = f"docs/images/{fig_version}/{self.scenario_name}"
            os.makedirs(version_output_dir, exist_ok=True)
            # Use version-specific folder as primary, but also save to main folder
            output_dir = version_output_dir
        else:
            output_dir = main_output_dir
        
        # Generate plots
        self.plot_joint_trust_evolution_smoothed(output_dir)
        infra_trust_ctx = {
            'radio': self.results.get('radio_trust', np.array([])),
            'mec': self.results.get('mec_trust', np.array([])),
            'cloud': self.results.get('cloud_trust', np.array([])),
            'wan': self.results.get('wan_trust', np.array([])),
        }
        device_paths_ctx = self.infrastructure_data.get('device_paths', {}) if hasattr(self, 'infrastructure_data') and self.infrastructure_data else {}
        infra_data_ctx = getattr(self, 'infrastructure_data', None)

        TrustCorrelationPlotter.plot_trust_correlation(
            trust_evolution=self.results['joint_trust'],
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(self, 'adversary_indices', self.results.get('adversary_indices', [])),
                dtype=int,
            ),
            num_devices=self.num_devices,
            output_dir=output_dir,
            scenario_name='S3',
            manuscript_filter='m1',
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            infrastructure_data=infra_data_ctx,
        )
        # All-device trust correlation heatmap (full N×M matrix, grouped by device type + infra state)
        TrustCorrelationPlotter.plot_trust_correlation_all_devices(
            trust_evolution=self.results['joint_trust'],
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(self, 'adversary_indices', self.results.get('adversary_indices', [])),
                dtype=int,
            ),
            output_dir=output_dir,
            scenario_name='S3',
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            infrastructure_data=infra_data_ctx,
        )
        # Device-to-device trust network (sampled subset, grouped by device type + infra state)
        TrustNetworkPlotter.plot_trust_network(
            trust_evolution=self.results['joint_trust'],
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(self, 'adversary_indices', self.results.get('adversary_indices', [])),
                dtype=int,
            ),
            num_devices=self.num_devices,
            output_dir=output_dir,
            scenario_name='S3',
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            infrastructure_data=infra_data_ctx,
        )
        # Device-to-Infrastructure Trust Network (sampled)
        TrustNetworkPlotter.plot_device_to_device_trust_similarity(
            device_trust=self.results['vertical_trust'],
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(
                    self,
                    'adversary_indices',
                    self.results.get('adversary_indices', []),
                ),
                dtype=int,
            ),
            output_dir=output_dir,
            scenario_name='S3',
            infrastructure_data=infra_data_ctx,
        )
        # Device-to-Infrastructure Trust Correlation (sampled)
        TrustNetworkPlotter.plot_device_to_infrastructure_trust_similarity(
            device_trust=self.results['vertical_trust'],
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(
                    self,
                    'adversary_indices',
                    self.results.get('adversary_indices', []),
                ),
                dtype=int,
            ),
            output_dir=output_dir,
            scenario_name='S3',
            infrastructure_data=infra_data_ctx,
        )
        # Device-to-Infrastructure Trust Network (all devices)
        TrustNetworkPlotter.plot_device_to_device_trust_similarity(
            device_trust=self.results['vertical_trust'],
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(
                    self,
                    'adversary_indices',
                    self.results.get('adversary_indices', []),
                ),
                dtype=int,
            ),
            output_dir=output_dir,
            scenario_name='S3',
            infrastructure_data=infra_data_ctx,
        )
        # Device-to-Infrastructure Trust Correlation (all devices)
        TrustNetworkPlotter.plot_device_to_infrastructure_trust_similarity(
            device_trust=self.results['vertical_trust'],
            infrastructure_trust=infra_trust_ctx,
            device_paths=device_paths_ctx,
            normal_indices=np.asarray(
                getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
                dtype=int,
            ),
            malfunctioning_indices=np.asarray(
                getattr(
                    self,
                    'malfunctioning_indices',
                    self.results.get('malfunctioning_indices', []),
                ),
                dtype=int,
            ),
            adversary_indices=np.asarray(
                getattr(
                    self,
                    'adversary_indices',
                    self.results.get('adversary_indices', []),
                ),
                dtype=int,
            ),
            output_dir=output_dir,
            scenario_name='S3',
            infrastructure_data=infra_data_ctx,
        )
        self.plot_trust_evolution_by_class(output_dir)
        self.plot_trust_interdependence(output_dir)
        if self.enable_infrastructure_failures and getattr(self, 'infrastructure_data', None):
            failure_events = self.failure_events or [
                {
                    'layer': event['layer'],
                    'id': f"{event['layer']}-{int(event['index']) + 1}",
                    'step': int(event['step']),
                }
                for event in self.failure_schedule
            ]
            snapshot_label = getattr(
                self,
                'infrastructure_snapshot_label',
                f"simulation seed {self.seed}" if self.seed is not None else "in-memory simulation",
            )
            InfrastructurePlotter.plot_infrastructure_component_snapshot(
                self.infrastructure_data,
                failure_events,
                output_dir,
                snapshot_label,
            )
        # New: Cross-layer feature panels (HV divergence, slope mismatch, correlation, layer-weighted isolation)
        try:
            self.plot_cross_layer_features(output_dir)
        except Exception as e:
            logger.warning(f"plot_cross_layer_features failed: {e}")
        # New: Infrastructure-device divergence (horizontal vs vertical + component trust during failures)
        try:
            self.plot_infrastructure_device_divergence(output_dir)
        except Exception as e:
            logger.warning(f"plot_infrastructure_device_divergence failed: {e}")
        # Policy: S3 is malfunction-only scenario - should NOT generate ROC/CM panels
        # Check config to enforce policy strictly
        s3_config = getattr(self.config, 'joint_trust_scenario_config', {})
        malfunction_only = s3_config.get('malfunction_only', True)  # Default to True for S3
        
        adversary_indices = getattr(self, 'adversary_indices', [])
        has_adversaries = len(adversary_indices) > 0
        
        # Policy enforcement: If S3 is malfunction-only, never generate ROC/CM panels
        if malfunction_only and has_adversaries:
            logger.warning(f"⚠️ POLICY VIOLATION: S3 is configured as malfunction-only but has {len(adversary_indices)} adversaries")
            logger.warning(f"   Skipping adversary detection panel generation to enforce malfunction-only policy")
            has_adversaries = False  # Force malfunction-only behavior
        
        if not has_adversaries and malfunction_only:
            self.plot_malfunction_triage_panel(output_dir)
        elif has_adversaries and not malfunction_only:
            # Non-malfunction-only mode: Show adversary detection (for manuscript #2)
            self.plot_adversary_detection_joint(output_dir)
        
        # Restore original data if we aggregated
        if aggregated_data is not None and original_detection is not None:
            self.results['adversary_detection'] = original_detection
        
        # If using version-specific folder, also copy images to main folder for compatibility
        if fig_version and output_dir != main_output_dir:
            import shutil
            import glob
            for img_file in glob.glob(f"{output_dir}/*.png"):
                dest_file = f"{main_output_dir}/{os.path.basename(img_file)}"
                try:
                    shutil.copy2(img_file, dest_file)
                    logger.debug(f"Copied {os.path.basename(img_file)} to main folder")
                except Exception as e:
                    logger.warning(f"Failed to copy {img_file} to main folder: {e}")
        
        logger.info(f"Visualizations saved to {output_dir}")
        if fig_version:
            logger.info(f"Visualizations also available in {main_output_dir}")
    
    def plot_cross_layer_features(self, output_dir: str) -> None:
        """Visualize cross-layer features broken down by behavioral device type."""
        logger.info("plot_cross_layer_features: Starting...")
        det = self.results.get('adversary_detection') or {}
        criteria_scores = det.get('criteria_scores', {})
        logger.info(f"plot_cross_layer_features: criteria_scores keys={list(criteria_scores.keys()) if criteria_scores else 'None'}")
        
        # Check if criteria_scores is empty OR has empty arrays
        has_valid_data = False
        if criteria_scores:
            # Check if any of the required arrays have data
            for key in ['hv_divergence_level', 'hv_divergence_level_raw', 
                       'hv_divergence_trend', 'hv_divergence_trend_raw',
                       'hv_slope_mismatch', 'hv_slope_mismatch_raw']:
                if key in criteria_scores:
                    arr = np.asarray(criteria_scores[key])
                    if len(arr) > 0 and not np.all(np.isnan(arr)):
                        has_valid_data = True
                        break
        
        # Fallback: compute basic cross-layer features from horizontal/vertical trust if missing or empty
        if not has_valid_data:
            horiz = self.results.get('horizontal_trust')
            vert = self.results.get('vertical_trust')
            logger.info(f"Fallback computation: horiz shape={horiz.shape if horiz is not None else None}, "
                       f"vert shape={vert.shape if vert is not None else None}")
            if horiz is not None and vert is not None and horiz.size > 0 and vert.size > 0:
                try:
                    # Ensure 2D arrays (time_steps, devices)
                    if len(horiz.shape) == 1:
                        horiz = horiz.reshape(1, -1)
                    if len(vert.shape) == 1:
                        vert = vert.reshape(1, -1)
                    
                    # Ensure same number of devices
                    min_devices = min(horiz.shape[1], vert.shape[1])
                    if horiz.shape[1] != vert.shape[1]:
                        logger.warning(f"Shape mismatch: horiz has {horiz.shape[1]} devices, vert has {vert.shape[1]}. "
                                     f"Using first {min_devices} devices.")
                        horiz = horiz[:, :min_devices]
                        vert = vert[:, :min_devices]
                    
                    # Use last time step for divergence level
                    final_h = horiz[-1] if horiz.shape[0] > 0 else np.zeros(min_devices)
                    final_v = vert[-1] if vert.shape[0] > 0 else np.zeros(min_devices)
                    hv_divergence_level = np.abs(final_h - final_v)
                    
                    # Trend as change in divergence (end - start)
                    if horiz.shape[0] > 0 and vert.shape[0] > 0:
                        start_div = np.abs(horiz[0] - vert[0])
                    else:
                        start_div = np.zeros_like(final_h)
                    hv_divergence_trend = hv_divergence_level - start_div
                    
                    # Slope mismatch (approximate as (last-first))
                    if horiz.shape[0] > 1 and vert.shape[0] > 1:
                        slope_h = horiz[-1] - horiz[0]
                        slope_v = vert[-1] - vert[0]
                        hv_slope_mismatch = np.abs(slope_h - slope_v) / max(1, (horiz.shape[0] - 1))
                    else:
                        hv_slope_mismatch = np.zeros_like(final_h)
                    
                    # Check if arrays are valid
                    if len(hv_divergence_level) == 0 or np.all(np.isnan(hv_divergence_level)):
                        logger.warning("Fallback computation produced empty or NaN arrays")
                        criteria_scores = {}
                    else:
                        # Create both raw and normalized versions for compatibility with plotter
                        criteria_scores = {
                            'hv_divergence_level': hv_divergence_level,
                            'hv_divergence_level_raw': hv_divergence_level,  # Also provide raw version
                            'hv_divergence_trend': hv_divergence_trend,
                            'hv_divergence_trend_raw': hv_divergence_trend,  # Also provide raw version
                            'hv_slope_mismatch': hv_slope_mismatch,
                            'hv_slope_mismatch_raw': hv_slope_mismatch,  # Also provide raw version
                            'horizontal_trust_final': final_h,
                            'vertical_trust_final': final_v,
                        }
                        logger.info(f"Computed cross-layer features from horizontal/vertical trust (fallback). "
                                  f"Array lengths: {len(hv_divergence_level)}")
                except Exception as e:
                    logger.error(f"Failed to compute fallback cross-layer features: {e}", exc_info=True)
                    criteria_scores = {}
            else:
                logger.warning("Cannot compute fallback: horizontal_trust or vertical_trust is None or empty")
                criteria_scores = {}
        
        # Final check: ensure we have valid data after fallback
        # Re-check if criteria_scores (from original or fallback) have valid data
        has_valid_data = False
        if criteria_scores:
            for key in ['hv_divergence_level', 'hv_divergence_level_raw']:
                if key in criteria_scores:
                    arr = np.asarray(criteria_scores[key])
                    if len(arr) > 0 and not np.all(np.isnan(arr)):
                        has_valid_data = True
                        logger.info(f"plot_cross_layer_features: Valid data found in {key}, length={len(arr)}")
                        break
        
        if not criteria_scores or not has_valid_data:
            logger.warning("plot_cross_layer_features: No valid criteria_scores available; creating message plot.")
            # Create empty plot with message instead of returning
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No cross-layer feature data available.\nRun adversary detection or ensure horizontal/vertical trust data exists.',
                   ha='center', va='center', fontsize=12, wrap=True)
            ax.set_title('Cross-Layer Features', fontsize=14, fontweight='bold')
            plt.savefig(f"{output_dir}/cross_layer_features.png", dpi=300, bbox_inches='tight')
            plt.close()
            return
        
        # Get device indices from both results dict and attributes (for aggregated images compatibility)
        normal_indices = getattr(self, 'normal_indices', np.array(self.results.get('normal_indices', []), dtype=int))
        malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array(self.results.get('malfunctioning_indices', []), dtype=int))
        adversary_indices = getattr(self, 'adversary_indices', np.array(self.results.get('adversary_indices', []), dtype=int))
        
        logger.info(f"plot_cross_layer_features: Device counts - Normal: {len(normal_indices)}, "
                   f"Malfunctioning: {len(malfunctioning_indices)}, Adversary: {len(adversary_indices)}")
        
        CrossLayerFeaturePlotter.plot_cross_layer_features(
            criteria_scores=criteria_scores,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            adversary_indices=adversary_indices,
            output_dir=output_dir,
            manuscript_filter=getattr(self, '_manuscript_filter', None)
        )
    
    def plot_joint_trust_evolution_smoothed(self, output_dir):
        """Plot smoothed joint trust evolution"""
        # Get device indices
        normal_indices = np.array(self.results.get('normal_indices', []))
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        adversary_indices = np.array(self.results.get('adversary_indices', []))
        
        # If detection indices exist, prefer those for adversaries
        if 'adversary_detection' in self.results and self.results['adversary_detection'] is not None:
            detected_adv = self.results['adversary_detection'].get('detected_indices', [])
            if len(detected_adv) > 0:
                adversary_indices = np.array(detected_adv)
        
        TrustEvolutionPlotter.plot_joint_trust_evolution(
            horizontal_trust=self.results['horizontal_trust'],
            vertical_trust=self.results['vertical_trust'],
            joint_trust=self.results['joint_trust'],
            num_time_steps=self.num_time_steps,
            output_dir=output_dir,
            scenario_name="S3",
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            adversary_indices=adversary_indices,
            horizontal_weight=self.horizontal_weight,
            vertical_weight=self.vertical_weight,
            failure_steps=[
                event['step']
                for event in self.failure_schedule
                if 'step' in event
            ],
            stress_periods=getattr(self, 'device_stress_periods', []),
        )

    def plot_infrastructure_device_divergence(self, output_dir: str) -> None:
        """
        Plot horizontal trust, vertical trust, and key infrastructure component trust
        over time with failure event markers, showing how infrastructure failures
        propagate to device trust simultaneously.
        
        Panels:
          - Horizontal Trust (device behavior) - normal vs malfunctioning
          - Vertical Trust (infrastructure-dependent) - normal vs malfunctioning  
          - Infrastructure Component Trust - MEC, Radio, WAN (failed components highlighted)
          - Cloud Trust (source layer) reference
        """
        import matplotlib.pyplot as plt

        horizontal = self.results.get('horizontal_trust')
        vertical = self.results.get('vertical_trust')
        if horizontal is None or vertical is None:
            logger.warning("Skipping infrastructure-device divergence: missing horizontal/vertical trust")
            return

        normal_indices = np.asarray(
            getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
            dtype=int,
        )
        malfunctioning_indices = np.asarray(
            getattr(
                self,
                'malfunctioning_indices',
                self.results.get('malfunctioning_indices', []),
            ),
            dtype=int,
        )
        if not len(normal_indices) or not len(malfunctioning_indices):
            logger.warning("Skipping S3 infrastructure-device divergence: both device classes required")
            return

        time = np.arange(horizontal.shape[0])

        # Get infrastructure component trust
        comp_traces = {}
        for layer in ('mec', 'radio', 'wan', 'cloud'):
            values = self.results.get(f'{layer}_trust')
            if values is not None and len(values) > 0:
                comp_traces[layer.upper()] = values

        failure_steps = sorted({
            event['step'] for event in self.failure_schedule if 'step' in event
        })

        fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex=True)
        ax_h, ax_v = axes[0]
        ax_i, ax_c = axes[1]

        # Panel 1: Horizontal Trust (device behavior)
        normal_h = np.mean(horizontal[:, normal_indices[normal_indices < horizontal.shape[1]]], axis=1)
        malf_h = np.mean(horizontal[:, malfunctioning_indices[malfunctioning_indices < horizontal.shape[1]]], axis=1)
        ax_h.plot(time, normal_h, color='#22c55e', linewidth=2.5, label='Normal mean')
        ax_h.plot(time, malf_h, color='#e67e22', linewidth=2.5, label='Malfunctioning mean')
        ax_h.set_title('Horizontal Trust (Device Behavior)', fontsize=13, fontweight='bold')
        ax_h.set_ylabel('Trust')
        ax_h.grid(True, alpha=0.25)
        ax_h.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))

        # Panel 2: Vertical Trust (infrastructure-dependent)
        normal_v = np.mean(vertical[:, normal_indices[normal_indices < vertical.shape[1]]], axis=1)
        malf_v = np.mean(vertical[:, malfunctioning_indices[malfunctioning_indices < vertical.shape[1]]], axis=1)
        ax_v.plot(time, normal_v, color='#22c55e', linewidth=2.5, label='Normal mean')
        ax_v.plot(time, malf_v, color='#e67e22', linewidth=2.5, label='Malfunctioning mean')
        ax_v.set_title('Vertical Trust (Infrastructure-Dependent)', fontsize=13, fontweight='bold')
        ax_v.set_ylabel('Trust')
        ax_v.grid(True, alpha=0.25)
        ax_v.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))

        # Panel 3: Infrastructure Component Trust — mean plus each failed
        # component's own trace. Averaging across entities hid single-node
        # failures (1 of 50 radio nodes moves the mean by ~0.001), so the
        # failed traces are plotted explicitly.
        component_colors = {
            'MEC': '#1e3a8a',
            'RADIO': '#0f766e',
            'WAN': '#7c2d12',
            'CLOUD': '#be185d',
        }
        layer_slug = {'MEC': 'mec', 'Radio': 'radio', 'WAN': 'wan', 'Cloud': 'cloud'}
        failed_by_layer = {'mec': [], 'radio': [], 'wan': [], 'cloud': []}
        for event in self.failure_events:
            slug = layer_slug.get(event.get('layer'))
            if not slug:
                continue
            try:
                i0 = int(str(event['id']).split('-')[-1]) - 1
            except (ValueError, IndexError):
                continue
            failed_by_layer[slug].append(i0)

        for slug, name in (('mec', 'MEC'), ('radio', 'RADIO'), ('wan', 'WAN')):
            values = comp_traces.get(name)
            if values is None or len(values) == 0:
                continue
            color = component_colors[name]
            ax_i.plot(time, np.mean(values, axis=1), color=color, linewidth=1.6,
                      alpha=0.55, label=f'{name} mean')
            for i0 in failed_by_layer[slug]:
                if 0 <= i0 < values.shape[1]:
                    ax_i.plot(time, values[:, i0], color=color, linewidth=2.6,
                              label=f'{name}[{i0 + 1}] (failed)')
        ax_i.set_title('Infrastructure Component Trust (MEC/Radio/WAN)', fontsize=13, fontweight='bold')
        ax_i.set_ylabel('Trust')
        ax_i.grid(True, alpha=0.25)
        ax_i.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)

        # Panel 4: Cloud Trust (source layer)
        cloud_vals = comp_traces.get('CLOUD')
        if cloud_vals is not None and len(cloud_vals) > 0:
            color = component_colors['CLOUD']
            ax_c.plot(time, np.mean(cloud_vals, axis=1), color=color, linewidth=1.6,
                      alpha=0.55, label='Cloud mean')
            for i0 in failed_by_layer['cloud']:
                if 0 <= i0 < cloud_vals.shape[1]:
                    ax_c.plot(time, cloud_vals[:, i0], color=color, linewidth=2.6,
                              label=f'Cloud[{i0 + 1}] (failed)')
        ax_c.set_title('Cloud Trust (Source Layer)', fontsize=13, fontweight='bold')
        ax_c.set_ylabel('Trust')
        ax_c.grid(True, alpha=0.25)
        ax_c.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)

        # Mark failure events on all panels
        for step in failure_steps:
            if 0 <= step < len(time):
                for ax in [ax_h, ax_v, ax_i, ax_c]:
                    ax.axvline(step, color='#dc2626', linestyle=':', linewidth=1.5,
                               alpha=0.6,
                               label='Infrastructure failure' if step == failure_steps[0] else None)

        fig.suptitle('S3: Infrastructure Failure → Device Trust Divergence',
                     fontsize=16, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 0.88, 0.95])
        fig.savefig(f'{output_dir}/infrastructure_device_divergence.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        logger.info("Saved infrastructure-device divergence plot")

    def plot_trust_evolution_by_class(self, output_dir: str) -> None:
        """Plot horizontal, vertical, and fused trust trajectories by device class."""
        traces = {
            'Horizontal': self.results.get('horizontal_trust'),
            'Vertical': self.results.get('vertical_trust'),
            'Joint': self.results.get('joint_trust'),
        }
        normal_indices = np.asarray(
            getattr(self, 'normal_indices', self.results.get('normal_indices', [])),
            dtype=int,
        )
        malfunctioning_indices = np.asarray(
            getattr(
                self,
                'malfunctioning_indices',
                self.results.get('malfunctioning_indices', []),
            ),
            dtype=int,
        )
        if not len(normal_indices) or not len(malfunctioning_indices):
            logger.warning("Skipping S3 class trust evolution: both device classes are required")
            return

        fig, axes = plt.subplots(1, 3, figsize=(21, 7), sharex=True, sharey=True)
        failure_steps = sorted({
            event['step'] for event in self.failure_schedule if 'step' in event
        })
        for ax, (channel, values) in zip(axes, traces.items()):
            if values is None or values.size == 0:
                ax.set_visible(False)
                continue
            time = np.arange(values.shape[0])
            for label, indices, color in (
                ('Normal', normal_indices, '#238b45'),
                ('Malfunctioning', malfunctioning_indices, '#e67e22'),
            ):
                valid_indices = indices[(indices >= 0) & (indices < values.shape[1])]
                if not len(valid_indices):
                    continue
                cohort = values[:, valid_indices]
                mean = np.mean(cohort, axis=1)
                q10 = np.percentile(cohort, 10, axis=1)
                q90 = np.percentile(cohort, 90, axis=1)
                ax.plot(time, mean, color=color, linewidth=2, label=f'{label} mean')
                ax.fill_between(time, q10, q90, color=color, alpha=0.15, label=f'{label} 10–90%')
            for index, step in enumerate(failure_steps):
                if 0 <= step < len(time):
                    ax.axvline(
                        step,
                        color='#666666',
                        linestyle=':',
                        linewidth=1,
                        alpha=0.6,
                        label='Infrastructure failure' if index == 0 else None,
                    )
            ax.set_title(f'{channel} Trust')
            ax.set_xlabel('Time Step')
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel('Trust')
        axes[-1].legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.suptitle('S3 Trust Evolution by Behavioral Class', fontsize=15, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 0.88, 0.93])
        fig.savefig(f'{output_dir}/trust_evolution_by_class.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    def plot_trust_interdependence(self, output_dir):
        """Plot trust interdependence analysis with enhanced visualizations"""
        ti = self.results.get('trust_interdependence')
        if ti is None:
            logger.info("plot_trust_interdependence: No trust_interdependence data; skipping.")
            return
        
        TrustInterdependencePlotter.plot_trust_interdependence(
            trust_interdependence=ti,
            num_time_steps=self.num_time_steps,
            output_dir=output_dir
        )
    
    def plot_adversary_detection_joint(self, output_dir):
        """Plot adversary detection performance for joint trust"""
        detection_result = self.results.get('adversary_detection')
        if detection_result is None:
            logger.warning("plot_adversary_detection_joint: No detection results available")
            return
        
        DetectionPlotter.plot_adversary_detection_joint(
            detection_result=detection_result,
            joint_trust=self.results['joint_trust'],
            output_dir=output_dir
        )
    
    def plot_malfunction_triage_panel(self, output_dir):
        """Generate malfunction-triage panel for reliability diagnostics (S3/S4)."""
        joint_trust = self.results.get('joint_trust')
        if joint_trust is None or joint_trust.size == 0:
            logger.warning("plot_malfunction_triage_panel: No joint trust data")
            return
        
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        normal_indices = np.array(self.results.get('normal_indices', []))
        
        MalfunctionTriagePlotter.plot_malfunction_triage_panel(
            trust_evolution=joint_trust,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            num_devices=self.num_devices,
            output_dir=output_dir
        )
    
    def save_results(self):
        """Save simulation results to files"""
        output_dir = f"results/{self.scenario_name}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Get version and seed for version-specific JSON files
        version_tag = os.environ.get('SIM_VERSION') or os.environ.get('FIG_VERSION')
        seed = self.seed if self.seed is not None else 0
        
        version_output_dir = None
        if version_tag:
            version_output_dir = f"{output_dir}/{version_tag}"
            os.makedirs(version_output_dir, exist_ok=True)
        
        save_shared_outputs = os.environ.get('SAVE_SHARED_OUTPUTS', '1') == '1'
        if save_shared_outputs:
            for destination in filter(None, [version_output_dir, output_dir]):
                ResultsSaver.save_trust_evolution_csv(
                    self.results['horizontal_trust'],
                    destination,
                    "horizontal_trust_evolution.csv"
                )
                ResultsSaver.save_trust_evolution_csv(
                    self.results['vertical_trust'],
                    destination,
                    "vertical_trust_evolution.csv"
                )
                ResultsSaver.save_trust_evolution_csv(
                    self.results['joint_trust'],
                    destination,
                    "joint_trust_evolution.csv"
                )
        
        # Save adversary detection results
        det = self.results.get('adversary_detection')
        if save_shared_outputs and det is not None:
            detection_dict = DataConverter.prepare_detection_dict(
                num_devices=self.num_devices,
                anomaly_scores=det.get('anomaly_scores', np.zeros(self.num_devices)),
                detected_indices=det.get('detected_indices', []),
                ground_truth=det.get('ground_truth'),
                criteria_scores=det.get('criteria_scores')
            )
            ResultsSaver.save_detection_results_csv(detection_dict, output_dir)
        elif save_shared_outputs:
            # Create minimal CSV when no detection was run
            minimal_dict = {
                'device_id': range(self.num_devices),
                'anomaly_score': [0.0] * self.num_devices,
                'is_adversary': [False] * self.num_devices,
                'is_ground_truth_adversary': [False] * self.num_devices
            }
            ResultsSaver.save_detection_results_csv(minimal_dict, output_dir)
        
        # Save trust interdependence analysis
        if (
            save_shared_outputs
            and 'trust_interdependence' in self.results
            and self.results['trust_interdependence'] is not None
        ):
            ti = self.results['trust_interdependence']
            ResultsSaver.save_correlation_data(
                ti.get('time_correlations', np.array([])),
                ti.get('device_correlations', np.array([])),
                output_dir
            )
        
        # Prepare summary
        det = self.results.get('adversary_detection')
        fusion_info = self.results.get('fusion_info', {})
        additional_metrics = {
            'horizontal_weight': self.horizontal_weight,
            'vertical_weight': self.vertical_weight,
            # Fusion provenance: the rule that produced T_J, its floors, and how
            # often a floor bound. Without these the composite is unauditable.
            # fusion_info is written by joint_fusion.fuse() earlier in this same
            # run, so these are internal keys, not evidence; use [...] so a
            # missing key raises rather than silently reporting a sentinel.
            'fusion_policy': str(fusion_info['policy']),
            'fusion_floor_horizontal': float(fusion_info['floors']['horizontal']),
            'fusion_floor_vertical': float(fusion_info['floors']['vertical']),
            'fusion_breached_elements': int(fusion_info['breached_elements']),
            'fusion_breached_fraction': float(fusion_info['breached_fraction']),
            'num_adversaries_detected': len(det.get('detected_indices', [])) if det is not None else 0,
            'num_adversaries_ground_truth': len(self.results.get('adversary_indices', [])),
            'detection_rate': det.get('detection_rate', self.evidence_defaults.get('metrics','detection_rate')) if det is not None else self.evidence_defaults.get('metrics','detection_rate'),
            'final_avg_horizontal': float(np.mean(self.results['horizontal_trust'][-1])),
            'final_avg_vertical': float(np.mean(self.results['vertical_trust'][-1])),
            'final_avg_joint': float(np.mean(self.results['joint_trust'][-1])),
            'mean_correlation': float(self.results['trust_interdependence']['mean_correlation']),
            'correlation_stability': float(self.results['trust_interdependence']['correlation_stability']),
            'strong_correlation_ratio': float(self.results['trust_interdependence']['strong_correlation_ratio'])
        }
        
        # Compute AUCs
        try:
            from sklearn.metrics import roc_curve, precision_recall_curve, auc
            if det is not None:
                y_true = det.get('ground_truth', np.zeros(self.num_devices, dtype=bool)).astype(int)
                y_score = np.asarray(det.get('anomaly_scores', np.zeros(self.num_devices)))
                if len(y_true) > 0 and len(y_score) > 0:
                    fpr, tpr, _ = roc_curve(y_true, y_score)
                    additional_metrics['auc_roc'] = float(auc(fpr, tpr))
                    prec, rec, _ = precision_recall_curve(y_true, y_score)
                    additional_metrics['auc_pr'] = float(auc(rec, prec))
                else:
                    additional_metrics['auc_roc'] = 0.0
                    additional_metrics['auc_pr'] = 0.0
            else:
                additional_metrics['auc_roc'] = 0.0
                additional_metrics['auc_pr'] = 0.0
        except Exception:
            additional_metrics['auc_roc'] = 0.0
            additional_metrics['auc_pr'] = 0.0
        
        # Add performance metrics
        if det is not None and det.get('performance_metrics'):
            metrics = det['performance_metrics']
            additional_metrics.update({
                'precision': metrics.get('precision', self.evidence_defaults.get('metrics','precision')),
                'recall': metrics.get('recall', self.evidence_defaults.get('metrics','recall')),
                'f1': metrics.get('f1_score', self.evidence_defaults.get('metrics','f1_score')),
                'accuracy': metrics.get('accuracy', self.evidence_defaults.get('metrics','accuracy'))
            })
        else:
            additional_metrics.update({
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'accuracy': 0.0
            })

        summary = DataConverter.prepare_summary_dict(
            self.scenario_name,
            self.num_devices,
            self.num_time_steps,
            self.results,
            additional_metrics
        )
        
        if save_shared_outputs:
            ResultsSaver.save_summary_csv(summary, output_dir)
        
        # Save device data
        if save_shared_outputs and hasattr(self, 'device_data') and self.device_data is not None:
            ResultsSaver.save_device_data_json(self.device_data, output_dir)
        
        # Save infrastructure data
        if save_shared_outputs and hasattr(self, 'infrastructure_data') and self.infrastructure_data is not None:
            ResultsSaver.save_infrastructure_data_json(self.infrastructure_data, output_dir)
            if version_output_dir:
                ResultsSaver.save_infrastructure_data_json(
                    self.infrastructure_data,
                    version_output_dir,
                    filename=f"infrastructure_data_seed-{seed}.json",
                )
        
        # Save service quality data
        if save_shared_outputs and hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
            ResultsSaver.save_service_quality_json(self.service_quality_data, output_dir)
        
        # Save seed JSON
        if version_output_dir:
            metrics_dict = {
                'scenario': self.scenario_name,
                'version': version_tag,
                'seed': int(seed),
                'metrics': {k: v for k, v in summary.items()
                           if isinstance(v, (int, float, bool)) or
                           (isinstance(v, str) and k not in ['scenario', 'timestamp'])}
            }
            
            # Also save detection data for aggregation (if available)
            det = self.results.get('adversary_detection')
            if det is not None:
                anomaly_scores = det.get('anomaly_scores')
                if anomaly_scores is not None:
                    metrics_dict['anomaly_scores'] = anomaly_scores.tolist() if isinstance(anomaly_scores, np.ndarray) else list(anomaly_scores)
                
                # Save ROC curves data
                roc_curves = det.get('roc_curves', {})
                if roc_curves:
                    metrics_dict['roc_curves'] = {}
                    if 'roc_curve' in roc_curves:
                        roc_data = roc_curves['roc_curve']
                        metrics_dict['roc_curves']['roc_curve'] = {
                            'fpr': roc_data.get('fpr', []).tolist() if isinstance(roc_data.get('fpr'), np.ndarray) else roc_data.get('fpr', []),
                            'tpr': roc_data.get('tpr', []).tolist() if isinstance(roc_data.get('tpr'), np.ndarray) else roc_data.get('tpr', []),
                            'auc': roc_data.get('auc', self.evidence_defaults.get('metrics','auc_roc'))
                        }
                    if 'pr_curve' in roc_curves:
                        pr_data = roc_curves['pr_curve']
                        metrics_dict['roc_curves']['pr_curve'] = {
                            'precision': pr_data.get('precision', []).tolist() if isinstance(pr_data.get('precision'), np.ndarray) else pr_data.get('precision', []),
                            'recall': pr_data.get('recall', []).tolist() if isinstance(pr_data.get('recall'), np.ndarray) else pr_data.get('recall', []),
                            'auc': pr_data.get('auc', self.evidence_defaults.get('metrics','auc_pr'))
                        }
                
                # Save detection threshold
                metrics_dict['detection_threshold'] = det.get('detection_threshold', self.evidence_defaults.get('metrics','detection_threshold'))
                
                # Save criteria_scores for cross-layer features visualization
                criteria_scores = det.get('criteria_scores', {})
                if criteria_scores:
                    # Convert numpy arrays to lists for JSON serialization
                    metrics_dict['criteria_scores'] = {}
                    for criterion, scores in criteria_scores.items():
                        if isinstance(scores, np.ndarray):
                            metrics_dict['criteria_scores'][criterion] = scores.tolist()
                        elif isinstance(scores, (list, dict)):
                            metrics_dict['criteria_scores'][criterion] = scores
                        else:
                            metrics_dict['criteria_scores'][criterion] = float(scores) if scores is not None else 0.0
            
            # Save ALL device type indices for aggregation and visualization
            if hasattr(self, 'normal_indices'):
                metrics_dict['normal_indices'] = self.normal_indices.tolist() if isinstance(self.normal_indices, np.ndarray) else list(self.normal_indices)
            if hasattr(self, 'malfunctioning_indices'):
                metrics_dict['malfunctioning_indices'] = self.malfunctioning_indices.tolist() if isinstance(self.malfunctioning_indices, np.ndarray) else list(self.malfunctioning_indices)
            if hasattr(self, 'adversary_indices'):
                metrics_dict['adversary_indices'] = self.adversary_indices.tolist() if isinstance(self.adversary_indices, np.ndarray) else list(self.adversary_indices)
            
            ResultsSaver.save_seed_json(metrics_dict, version_output_dir, seed)
            
            # Save device paths and failure exposure for analysis
            self._save_analysis_data(version_output_dir, seed)

            # T3.3: provenance manifest for this run (per-seed file + aggregate).
            from simulation_scenarios.evidence_scaffold import write_provenance
            from simulation_scenarios.provenance import build_extra_from_run

            seed_json_path = f"{version_output_dir}/seed-{seed}.json"
            analysis_path = f"{version_output_dir}/analysis_seed-{seed}.json"
            extra = build_extra_from_run(
                config=self.config,
                device_data=getattr(self, "device_data", None),
                infrastructure_data=getattr(self, "infrastructure_data", None),
                failure_schedule=getattr(self, "failure_events", None),
                output_paths={"seed_json": seed_json_path, "analysis": analysis_path},
            )
            write_provenance(
                self.config, self.scenario_name, seed,
                version_tag or "dev", version_output_dir,
                extra=extra,
            )
         
        logger.info(f"Results saved to {output_dir}")

    def _save_analysis_data(self, version_output_dir: str, seed: int):
        """Save device paths and failure exposure for post-hoc analysis."""
        device_paths = self.infrastructure_data.get('device_paths', {})
        if device_paths:
            paths_data = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                         for k, v in device_paths.items()}
            
            # Compute failure exposure per device
            failure_exposure = self._compute_device_failure_exposure()
            
            # Final component marginals + per-component telemetry(self-report) vs
            # calculated-QoS snapshot, for the side-by-side evidence diagram.
            component_marginals = {}
            try:
                component_marginals = dict(self.vertical_assessor.component_marginals or {})
            except Exception:
                component_marginals = {}
            component_telemetry_qos = {}
            try:
                infra = self.infrastructure_data or {}
                for layer, key in (("MEC", "mec_servers"), ("Cloud_Runtime", "cloud_servers"),
                                  ("Radio", "radio_nodes"), ("WAN", "wan_nodes")):
                    for comp in infra.get(key, []) or []:
                        cid = comp.get("entity_id") or comp.get("id")
                        if not cid:
                            continue
                        component_telemetry_qos[cid] = {
                            "layer": layer,
                            "trust_level_self_report": comp.get("trust_level"),
                            "qos_indicators": {k: float(v) for k, v in comp.items()
                                               if k not in ("entity_id", "id", "entity_type", "trust_level")
                                               and isinstance(v, (int, float))},
                        }
            except Exception:
                component_telemetry_qos = {}

            analysis_data = {
                'scenario': self.scenario_name,
                'version': getattr(self, 'version_tag', 'unknown'),
                'seed': int(seed),
                'device_paths': paths_data,
                'failure_exposure': failure_exposure,
                'failure_events': self.failure_events,
                'component_marginals': component_marginals,
                'component_telemetry_qos': component_telemetry_qos,
                'timestamp': datetime.now().isoformat()
            }
            # Per-device final quality (for path-factorization / interaction aggregation)
            try:
                dt = self.results.get('device_trust') or self.results.get('vertical_trust')
                if dt is not None and len(dt) > 0:
                    analysis_data['device_quality'] = [float(x) for x in np.asarray(dt)[-1]]
            except Exception:
                pass
            # Path-factorization / interaction-aggregation attribution (per seed)
            try:
                from trust_computation.path_factorization import analyze_seed_factorization
                qual = analysis_data.get('device_quality')
                if qual is not None and len(qual) > 0:
                    analysis_data['factorization'] = analyze_seed_factorization(
                        paths_data, qual, threshold=0.85,
                        component_telemetry_qos=component_telemetry_qos)
                else:
                    logger.debug("factorization skipped: no device_quality (joint)")
            except Exception as exc:  # pragma: no cover
                logger.warning("factorization analysis FAILED for S3 seed %s: %s", seed, exc)
            
            analysis_file = f"{version_output_dir}/analysis_seed-{seed}.json"
            with open(analysis_file, 'w', encoding='utf-8') as f:
                json.dump(analysis_data, f, indent=2)
            logger.info(f"Saved analysis data to {analysis_file}")

    def _compute_device_failure_exposure(self) -> Dict[int, List[Dict]]:
        """Compute per-device failure exposure for analysis."""
        exposure = {d: [] for d in range(self.num_devices)}
        device_paths = self.infrastructure_data.get('device_paths', {})
        
        if not device_paths:
            return exposure
        
        for event in self.failure_events:
            layer = event['layer'].lower()
            if layer not in device_paths:
                continue
            failed_idx = int(event['id'].split('-')[1]) - 1
            
            for d in range(self.num_devices):
                if d < len(device_paths[layer]) and device_paths[layer][d] == failed_idx:
                    exposure[d].append({
                        'layer': layer,
                        'component': event['id'],
                        'step': event['step'],
                        'penalty': 0.05
                    })
        
        return exposure
    
    def _aggregate_detection_data_from_all_seeds(self, version_tag: str, seed_start: int, total_seeds: int) -> Optional[Dict[str, Any]]:
        """
        Aggregate detection data from all seed JSON files for S3.
        Uses the visualization module's aggregation function.
        
        Args:
            version_tag: Version tag to locate seed JSON files
            seed_start: Starting seed number
            total_seeds: Total number of seeds to aggregate
            
        Returns:
            Dictionary with aggregated adversary_detection data, or None if aggregation fails
        """
        from visualization.result_aggregation import aggregate_s3_detection_data
        
        return aggregate_s3_detection_data(version_tag, self.scenario_name, seed_start, total_seeds, self.num_devices)
    
    def run_simulation(self):
        """Run the complete joint trust simulation"""
        logger.info(f"Starting {self.scenario_name} simulation...")
        
        try:
            # Step 1: Generate synthetic data
            logger.info("Step 1: Generating synthetic data...")
            self.generate_synthetic_data()
            logger.info("✓ Synthetic data generation completed")
            
            # Step 2: Compute horizontal trust
            logger.info("Step 2: Computing horizontal trust...")
            self.compute_horizontal_trust()
            logger.info("✓ Horizontal trust computation completed")
            
            # Step 3: Compute vertical trust
            logger.info("Step 3: Computing vertical trust...")
            self.compute_vertical_trust()
            logger.info("✓ Vertical trust computation completed")
            
            # Step 4: Compute joint trust
            logger.info("Step 4: Computing joint trust...")
            self.compute_joint_trust()
            logger.info("✓ Joint trust computation completed")
            
            # Step 5: Analyze trust interdependence
            logger.info("Step 5: Analyzing trust interdependence...")
            self.analyze_trust_interdependence()
            logger.info("✓ Trust interdependence analysis completed")
            
            # Step 6: Detect adversaries (skip when none are configured for S3)
            if len(getattr(self, 'adversary_indices', [])) > 0:
                logger.info("Step 6: Detecting adversaries...")
                self.detect_adversaries_joint()
                logger.info("✓ Adversary detection completed")
            
            # Step 6.5: Optional CRF node potential learning on joint trust
            if os.environ.get('LEARN_CRF', '0') == '1':
                try:
                    logger.info("Learning CRF node potentials (S3) on joint trust...")
                    labels = self.adversary_ground_truth
                    # build a simple similarity from joint trust last snapshot
                    jt_last = self.results['joint_trust'][-1]
                    sim = np.corrcoef(jt_last.reshape(1, -1)) if jt_last.ndim == 1 else np.corrcoef(jt_last)
                    learn_node_potentials(
                        trust_evolution=self.results['joint_trust'],
                        device_data=self.device_data,
                        trust_matrix=sim if isinstance(sim, np.ndarray) else None,
                        labels_adversary=labels,
                        out_dir='results/models',
                        model_name='crf_node_potentials_S3'
                    )
                except Exception as e:
                    logger.warning(f"CRF learning (S3) failed: {e}")
            
            # Step 7: Generate visualizations (skip during optimization or middle seeds)
            skip_visualizations = os.environ.get('SKIP_VISUALIZATIONS', '0') == '1'
            if not skip_visualizations:
                # Only generate images for first and last seed when NUM_SEEDS > 1
                seed_index = int(os.environ.get('SEED_INDEX', '1'))
                total_seeds = int(os.environ.get('TOTAL_SEEDS', '1'))
                should_generate_images = (total_seeds == 1) or (seed_index == 1) or (seed_index == total_seeds)
                
                if should_generate_images:
                    logger.info(f"Step 7: Generating visualizations (seed {seed_index}/{total_seeds})...")
                    
                    # Generate standard visualizations (all device types)
                    self.generate_visualizations(manuscript_filter=None)
                    logger.info("✓ Standard visualizations generated")
                    
                    # Automatically generate manuscript-specific visualizations
                    logger.info("Generating manuscript-specific visualizations...")
                    self.generate_visualizations(manuscript_filter='m1')  # Manuscript #1: Normal + Malfunctioning only
                    logger.info("✓ Manuscript-specific visualizations generated (m1)")
                else:
                    logger.info(f"Step 7: Skipping visualizations (seed {seed_index}/{total_seeds}, only first/last generate images)")
            else:
                logger.info("Step 7: Skipping visualizations (optimization mode)")
            
            # Step 8: Save results
            logger.info("Step 8: Saving results...")
            self.save_results()
            logger.info("✓ Results saved")
            
            logger.info(f"{self.scenario_name} simulation completed successfully!")
            
            # Print summary
            print(f"\n{'='*60}")
            print(f"S3 - JOINT TRUST SIMULATION SUMMARY")
            print(f"{'='*60}")
            print(f"Devices: {self.num_devices}")
            print(f"Time Steps: {self.num_time_steps}")
            print(f"Trust Integration: {self.horizontal_weight:.0%} Horizontal + {self.vertical_weight:.0%} Vertical")
            det = self.results.get('adversary_detection')
            if det is not None:
                print(f"Adversaries Detected: {len(det.get('detected_indices', []))}")
                print(f"Detection Rate: {det.get('detection_rate', self.evidence_defaults.get('metrics','detection_rate')):.1%}")
            
            # Print performance metrics if available
            if det is not None and det.get('performance_metrics'):
                metrics = det['performance_metrics']
                print(f"Performance Metrics:")
                print(f"  - Precision: {metrics.get('precision', self.evidence_defaults.get('metrics','precision')):.3f}")
                print(f"  - Recall: {metrics.get('recall', self.evidence_defaults.get('metrics','recall')):.3f}")
                print(f"  - F1-score: {metrics.get('f1_score', self.evidence_defaults.get('metrics','f1_score')):.3f}")
                print(f"  - Accuracy: {metrics.get('accuracy', self.evidence_defaults.get('metrics','accuracy')):.3f}")
            else:
                print(f"Malfunctioning Devices: {len(self.results.get('malfunctioning_indices', []))}")
            
            print(f"Final Average Trust:")
            print(f"  - Horizontal: {np.mean(self.results['horizontal_trust'][-1]):.3f}")
            print(f"  - Vertical: {np.mean(self.results['vertical_trust'][-1]):.3f}")
            print(f"  - Joint: {np.mean(self.results['joint_trust'][-1]):.3f}")
            print(f"Trust Interdependencies:")
            print(f"  - Mean Correlation: {self.results['trust_interdependence']['mean_correlation']:.3f}")
            print(f"  - Correlation Stability: {self.results['trust_interdependence']['correlation_stability']:.3f}")
            print(f"  - Strong Correlation Ratio: {self.results['trust_interdependence']['strong_correlation_ratio']:.3f}")
            print(f"{'='*60}")
            
            return True
            
        except Exception as e:
            logger.error(f"Simulation failed: {str(e)}", exc_info=True)
            print(f"\n❌ Simulation failed with error: {str(e)}")
            print("Check the logs for more details.")
            return False

def main():
    """Main function to run S3 - Joint Trust Simulation"""
    
    # Detect mode from environment variables
    quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
    
    # Create a configuration instance
    config = SimulationConfig(quick_mode=quick_mode)
    
    # Create and run simulation
    sim = JointTrustSimulation(config=config)
    success = sim.run_simulation()
    
    if success:
        print("\n✅ S3 - Joint Trust Simulation completed successfully!")
    else:
        print("\n❌ S3 - Joint Trust Simulation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 