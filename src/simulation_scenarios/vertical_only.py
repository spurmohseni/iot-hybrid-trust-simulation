#!/usr/bin/env python3
"""
S2 - VerticalOnlySim: Vertical Trust Simulation
This scenario focuses on cross-layer trust relationships without horizontal peer trust.
It evaluates vertical trust propagation using Factor Graph approaches.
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
from typing import Dict, List, Optional
from scipy.ndimage import gaussian_filter1d
import json

# Set up paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import configuration and utilities
from config import SimulationConfig, load_evidence_defaults

# Import trust computation modules
from trust_computation.service_scoped_factor_graph import ServiceScopedFactorGraph
from simulation_scenarios.vertical_service_assessment import SharedVerticalAssessor
from simulation_data.copula_data_generator import TrueCopulaDataGenerator

# Import extracted utility modules
from simulation_data import InfrastructureDataGenerator, ServiceQualityGenerator
from visualization import InfrastructurePlotter

# Set up logging
from utils.logging_config import get_logger
from simulation_scenarios.behavior_observation import BehaviorObserver
logger = get_logger('VerticalOnlySimulation')

class VerticalOnlySimulation:
    """S2 - Vertical Only Trust Simulation"""
    
    def __init__(self, config: SimulationConfig, seed=None, frozen_input_dir=None):
        """Initialize the vertical-only simulation.

        Args:
            config: Simulation configuration object.
            seed: Random seed for reproducibility (optional).
            frozen_input_dir: Optional directory containing a frozen input
                snapshot (``S2_seed-<seed>_inputs.json``) to replay instead of
                regenerating inputs from the seed.
        """
        self.config = config
        self.frozen_input_dir = frozen_input_dir
        """Initializes the simulation with a configuration object.
        
        Args:
            config: Simulation configuration object
            seed: Random seed for reproducibility (optional)
        """
        self.config = config
        self.evidence_defaults = getattr(config, 'evidence_defaults', None) or load_evidence_defaults()
        self.num_devices = self.config.num_devices
        self.num_time_steps = self.config.num_time_steps
        self.scenario_name = "S2_VerticalOnly"
        self.seed = seed
        
        # Infrastructure components
        self.num_mec_servers = self.config.num_mec_servers
        self.num_cloud_servers = self.config.num_cloud_servers
        self.num_radio_nodes = 5 # This can be made dynamic if needed
        self.num_wan_nodes = self.config.num_wan_networks
        
        # Initialize behavior observer for behavior-based QoS degradation
        self.behavior_observer = BehaviorObserver(self.config, self.num_devices)
        self.vertical_assessor: Optional[SharedVerticalAssessor] = None
        
        # Load S3 joint_trust_scenario infrastructure config for consistent failure handling
        self.joint_trust_config = getattr(self.config, 'joint_trust_scenario_config', {})
        self.infra_config = self.joint_trust_config.get('infrastructure', {})
        
        # Enable infrastructure failure penalties (matching S3)
        self.enable_infrastructure_failures = self.infra_config.get('enable_infrastructure_failures', False)
        
        # Results storage
        self.results = {
            'device_trust': None,
            'mec_trust': None,
            'cloud_trust': None,
            'radio_trust': None,
            'wan_trust': None, # Added for WAN layer
            'service_quality_metrics': None,
        }

        # Failure scheduling (infrastructure failures, not adversaries)
        # Staggered failure steps for each target to avoid simultaneous failures
        # Use S3 joint_trust_scenario failure schedule for consistency
        failure_cfg = self.infra_config.get('failure_schedule', {})
        if failure_cfg.get('enabled', False):
            self.failure_schedule = failure_cfg.get('failures', [])
            logger.info(f"Using S3 joint_trust_scenario failure schedule: {len(self.failure_schedule)} failures")
        else:
            # Fallback to original S2 schedule if S3 config not available
            self.failure_schedule = [
                {'layer': 'MEC', 'index': 0, 'step': 25},
                {'layer': 'MEC', 'index': 2, 'step': 40},
                {'layer': 'Radio', 'index': 3, 'step': 50},
                {'layer': 'Cloud', 'index': 1, 'step': 55},
                {'layer': 'WAN', 'index': 0, 'step': 65},
                {'layer': 'WAN', 'index': 1, 'step': 70}
            ]
            logger.warning("S3 failure schedule not enabled; using fallback S2 schedule")
        self.failure_events = []  # list of dicts: {layer, id, step}
        
        mode_str = "QUICK MODE" if self.config.quick_mode else "FULL MODE"
        logger.info(f"Initialized {self.scenario_name} simulation with {self.num_devices} devices ({mode_str})")

    def _load_frozen_inputs(self):
        """Load device/infrastructure/service-quality data and cohort indices
        from a frozen input snapshot so the run replays the exact inputs."""
        import json
        from simulation_scenarios.frozen_inputs import load_frozen, frozen_path
        path = frozen_path(self.frozen_input_dir, "S2", self.seed)
        if not os.path.exists(path):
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
        logger.info(f"Loaded frozen S2 inputs from {path} ({len(self.device_data)} devices)")

    def generate_synthetic_data(self):
        """Generate synthetic data for vertical trust simulation, or load frozen."""
        if self.frozen_input_dir:
            logger.info(f"Loading frozen inputs from {self.frozen_input_dir}")
            self._load_frozen_inputs()
            return
        logger.info("Generating synthetic data for vertical trust simulation...")
        logger.info("Generating synthetic data for vertical trust simulation...")
        
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        
        # Generate device data
        self.device_data = generator.generate_device_data(self.num_devices)

        # T1.1: bind each device to a service template + requirement vector.
        from simulation_scenarios.evidence_scaffold import annotate_devices, assert_label_blind
        annotate_devices(self.config, self.device_data, seed=self.seed)

        # Behaviour profiles (P1/P3): S2 is vertical-only, so these are unused
        # for inference but keep the device record consistent across scenarios.
        from simulation_data.behaviour_profile import annotate_devices_with_behaviour
        _classes = {}
        for i in getattr(self, "malfunctioning_indices", []):
            _classes[self.device_data[i]["device_id"]] = "malfunctioning"
        self.behaviour_profiles = annotate_devices_with_behaviour(
            self.device_data, _classes, seed=self.seed
        )

        # T6.3: label-blindness guard (no cohort label in inference inputs).
        assert_label_blind(self.device_data, context=self.scenario_name)
        
        # S2 cohort semantics are manuscript-specific; the selected profile
        # controls whether non-malicious malfunction observations are injected.
        malfunction_config = getattr(
            self.config, 'malfunctioning_device_config', {}
        )
        scenario_overrides = malfunction_config.get('scenario_overrides', {})
        s2_override = scenario_overrides.get('S2', {})
        malfunctioning_ratio = s2_override.get(
            'malfunctioning_ratio',
            malfunction_config.get('malfunctioning_ratio', self.evidence_defaults.get('malfunction','malfunctioning_ratio')),
        )
        num_malfunctioning = int(self.num_devices * malfunctioning_ratio)
        if (
            num_malfunctioning == 0
            and malfunctioning_ratio > 0
            and s2_override.get('ensure_malfunctioning_generation', False)
            and self.num_devices > 0
        ):
            num_malfunctioning = 1

        # Sequential assignment: normal devices first, then malfunctioning
        num_normal = self.num_devices - num_malfunctioning
        self.normal_indices = np.arange(num_normal, dtype=int)
        self.malfunctioning_indices = np.arange(num_normal, num_normal + num_malfunctioning, dtype=int)
        self.adversary_indices = np.array([], dtype=int)
        
        # Generate infrastructure data
        self.infrastructure_data = self.generate_infrastructure_data()
        
        # Generate baseline service quality without device malfunction injection.
        self.service_quality_data = self.generate_service_quality_data()
        
        logger.info(f"Generated data for {len(self.device_data)} devices and infrastructure components")
    
    def generate_infrastructure_data(self):
        """Generate infrastructure component data with device path mappings"""
        infra_generator = InfrastructureDataGenerator(
            self.num_mec_servers, self.num_cloud_servers,
            self.num_radio_nodes, self.num_wan_nodes
        )
        infrastructure = infra_generator.generate_infrastructure_with_paths(self.num_devices)
        
        # S2-specific: Add formal model parameters for MEC and Radio
        for i, mec in enumerate(infrastructure['mec_servers']):
            if 'proc_latency' not in mec:
                mec['proc_latency'] = np.random.uniform(10, 50)  # For 0.2 weight in formal model (ms)
        
        for i, radio in enumerate(infrastructure['radio_nodes']):
            if 'reliability' not in radio:
                radio['reliability'] = np.random.uniform(0.8, 0.95)  # For 0.5 weight in formal model
            if 'packet_loss' not in radio:
                radio['packet_loss'] = np.random.uniform(0.01, 0.05)  # For 0.3 weight in formal model
            if 'bandwidth' not in radio:
                radio['bandwidth'] = np.random.uniform(50, 150)  # For 0.2 weight in formal model (Mbps)
        
        return infrastructure
    
    def apply_sophisticated_infrastructure_attacks(self, time_step):
        """Apply sophisticated attacks to infrastructure components"""
        # Initialize attack states if not exists
        if not hasattr(self, 'infrastructure_attack_states'):
            self.infrastructure_attack_states = {
                'mec_attacks': {},
                'cloud_attacks': {},
                'radio_attacks': {},
                'wan_attacks': {}
            }
        
        # Apply MEC server attacks
        self.apply_mec_server_attacks(time_step)
        
        # Apply Cloud service attacks
        self.apply_cloud_service_attacks(time_step)
        
        # Apply Radio node attacks
        self.apply_radio_node_attacks(time_step)
        
        # Apply WAN network attacks
        self.apply_wan_network_attacks(time_step)
    
    def apply_mec_server_attacks(self, time_step):
        """Apply sophisticated attacks to MEC servers"""
        mec_servers = self.infrastructure_data['mec_servers']
        attack_states = self.infrastructure_attack_states['mec_attacks']
        
        for i, mec in enumerate(mec_servers):
            if i not in attack_states:
                attack_states[i] = {
                    'attack_type': np.random.choice(['adaptive_jamming', 'selective_byzantine', 'qos_mimicking']),
                    'attack_intensity': np.random.uniform(0.1, 0.3),
                    'attack_frequency': np.random.uniform(0.05, 0.15),
                    'learning_rate': 0.05
                }
            
            state = attack_states[i]
            
            # Execute attack based on type
            if np.random.rand() < state['attack_frequency']:
                if state['attack_type'] == 'adaptive_jamming':
                    # Degrade MEC processing capacity
                    mec['cpu_utilization'] = min(1.0, mec['cpu_utilization'] + state['attack_intensity'])
                    mec['success_rate'] = max(0.1, mec['success_rate'] - state['attack_intensity'])
                elif state['attack_type'] == 'selective_byzantine':
                    # Corrupt MEC processing results
                    mec['success_rate'] = max(0.1, mec['success_rate'] - state['attack_intensity'] * 0.5)
                elif state['attack_type'] == 'qos_mimicking':
                    # Subtle QoS degradation
                    mec['cpu_utilization'] = min(1.0, mec['cpu_utilization'] + state['attack_intensity'] * 0.3)
    
    def apply_cloud_service_attacks(self, time_step):
        """Apply sophisticated attacks to cloud services"""
        cloud_servers = self.infrastructure_data['cloud_servers']
        attack_states = self.infrastructure_attack_states['cloud_attacks']
        
        for i, cloud in enumerate(cloud_servers):
            if i not in attack_states:
                attack_states[i] = {
                    'attack_type': np.random.choice(['infrastructure_hijacking', 'data_injection', 'qos_degradation']),
                    'attack_intensity': np.random.uniform(0.1, 0.25),
                    'attack_frequency': np.random.uniform(0.03, 0.12),
                    'hijacking_success_rate': 0.2
                }
            
            state = attack_states[i]
            
            # Execute attack based on type
            if np.random.rand() < state['attack_frequency']:
                if state['attack_type'] == 'infrastructure_hijacking':
                    # Take control of cloud resources
                    if np.random.rand() < state['hijacking_success_rate']:
                        cloud['success_rate'] = max(0.1, cloud['success_rate'] - state['attack_intensity'])
                        cloud['cpu_utilization'] = min(1.0, cloud['cpu_utilization'] + state['attack_intensity'])
                elif state['attack_type'] == 'data_injection':
                    # Inject malicious data
                    cloud['success_rate'] = max(0.1, cloud['success_rate'] - state['attack_intensity'] * 0.7)
                elif state['attack_type'] == 'qos_degradation':
                    # Gradual QoS degradation
                    cloud['cpu_utilization'] = min(1.0, cloud['cpu_utilization'] + state['attack_intensity'] * 0.4)
    
    def apply_radio_node_attacks(self, time_step):
        """Apply sophisticated attacks to radio nodes"""
        radio_nodes = self.infrastructure_data['radio_nodes']
        attack_states = self.infrastructure_attack_states['radio_attacks']
        
        for i, radio in enumerate(radio_nodes):
            if i not in attack_states:
                attack_states[i] = {
                    'attack_type': np.random.choice(['adaptive_jamming', 'signal_interference', 'coverage_reduction']),
                    'attack_intensity': np.random.uniform(0.15, 0.35),
                    'attack_frequency': np.random.uniform(0.08, 0.18),
                    'jamming_power': 0.8
                }
            
            state = attack_states[i]
            
            # Execute attack based on type
            if np.random.rand() < state['attack_frequency']:
                if state['attack_type'] == 'adaptive_jamming':
                    # Adaptive jamming with learning
                    radio['packet_loss'] = min(0.5, radio['packet_loss'] + state['attack_intensity'])
                    radio['bandwidth'] = max(10, radio['bandwidth'] - state['attack_intensity'] * 50)
                elif state['attack_type'] == 'signal_interference':
                    # Signal interference
                    radio['reliability'] = max(0.1, radio['reliability'] - state['attack_intensity'])
                elif state['attack_type'] == 'coverage_reduction':
                    # Reduce coverage area
                    radio['bandwidth'] = max(10, radio['bandwidth'] - state['attack_intensity'] * 30)
    
    def apply_wan_network_attacks(self, time_step):
        """Apply sophisticated attacks to WAN networks"""
        wan_nodes = self.infrastructure_data['wan_nodes']
        attack_states = self.infrastructure_attack_states['wan_attacks']
        
        for i, wan in enumerate(wan_nodes):
            if i not in attack_states:
                attack_states[i] = {
                    'attack_type': np.random.choice(['network_partitioning', 'bandwidth_throttling', 'packet_corruption']),
                    'attack_intensity': np.random.uniform(0.2, 0.4),
                    'attack_frequency': np.random.uniform(0.06, 0.14),
                    'partitioning_success_rate': 0.15
                }
            
            state = attack_states[i]
            
            # Execute attack based on type
            if np.random.rand() < state['attack_frequency']:
                if state['attack_type'] == 'network_partitioning':
                    # Partition network connectivity
                    if np.random.rand() < state['partitioning_success_rate']:
                        wan['packet_loss_rate'] = min(0.8, wan['packet_loss_rate'] + state['attack_intensity'])
                elif state['attack_type'] == 'bandwidth_throttling':
                    # Throttle bandwidth
                    wan['packet_loss_rate'] = min(0.6, wan['packet_loss_rate'] + state['attack_intensity'] * 0.5)
                elif state['attack_type'] == 'packet_corruption':
                    # Corrupt packets
                    wan['packet_loss_rate'] = min(0.7, wan['packet_loss_rate'] + state['attack_intensity'] * 0.8)
    
    def generate_service_quality_data(self):
        """Generate service quality with the selected profile's S2 cohort."""
        qos_generator = ServiceQualityGenerator(self.config, self.num_devices)
        service_quality = qos_generator.generate_base_service_quality()

        if len(self.malfunctioning_indices) > 0:
            service_quality = qos_generator.apply_malfunctioning_qos_degradation(
                service_quality, self.malfunctioning_indices
            )
        
        # Clip values to realistic ranges
        service_quality['latency'] = np.clip(service_quality['latency'], 10, 200)
        service_quality['availability'] = np.clip(service_quality['availability'], 0.5, 1.0)
        service_quality['throughput'] = np.clip(service_quality['throughput'], 10, 500)
        
        return service_quality
    
    def compute_vertical_trust(self):
        """Compute vertical trust using Factor Graph approach with device path mapping"""
        logger.info("Computing vertical trust relationships with path-aware propagation...")
        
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
        self.results['device_trust'] = np.zeros((self.num_time_steps, self.num_devices))
        self.results['mec_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['mec_servers'])))
        self.results['cloud_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['cloud_servers'])))
        self.results['radio_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['radio_nodes'])))
        self.results['wan_trust'] = np.zeros((self.num_time_steps, len(self.infrastructure_data['wan_nodes'])))
        
        # Compute device-to-infrastructure trust using path-aware component marginals
        # from the shared service-scoped Factor Graph engine.
        # All devices share the same service-level posterior T_V(s,t), but each device's
        # experienced trust is path-aware: it depends on the trust of the specific
        # infrastructure components (radio, mec, cloud, wan) that serve that device.
        for t in range(self.num_time_steps):
            # Apply scheduled failures at their designated steps
            for sched in self.failure_schedule:
                if t == sched['step']:
                    self._apply_failure_once(layer=sched['layer'], idx=sched['index'], time_step=t)
            
            # Scenario/flag gate: continuous per-step "sophisticated infrastructure attacks"
            # are adversary-detection (S4) apparatus and are OFF by default (Manuscript #3
            # S1-S3 is non-adversarial). They run only when enabled in the config AND only
            # within the configured attack_period window; otherwise the step has only the
            # discrete scheduled failures above.
            if getattr(self.config, "enable_sophisticated_attacks", False):
                attack_start, attack_end = self.config.get_attack_period()
                if attack_start <= t < attack_end:
                    self.apply_sophisticated_infrastructure_attacks(t)
            
            # Set up / refresh the shared service-scoped vertical assessor.
            # Failures are applied to self.infrastructure_data before refresh, so the
            # factor graph re-infers component marginals reflecting the failure.
            if t == 0:
                device_ids = [d["device_id"] for d in self.device_data]
                self.vertical_assessor = SharedVerticalAssessor(
                    service_id="default_service",
                    seed=self.seed,
                    wan_required=self.num_wan_nodes > 0,
                    config=self.config,
                )
                # T1.1 + doc 11 §4: give the assessor the device records so it
                # can resolve each device's QoS requirement for path scoring.
                self.vertical_assessor.device_data = self.device_data
                self.vertical_assessor.setup(device_ids, self.infrastructure_data, t)
            else:
                self.vertical_assessor.refresh_evidence(self.infrastructure_data, t)
            
            # --- Per-component trust from component marginals (top-down assessment) ---
            comp_marginals = self.vertical_assessor.component_marginals  # {component_id: trust}
            
            # Build per-layer trust arrays in component order.
            def layer_trust(layer_key, entities):
                arr = np.zeros(len(entities))
                for i, ent in enumerate(entities):
                    cid = ent.get('entity_id') or ent.get('id') or f"{layer_key}-{i}"
                    arr[i] = comp_marginals.get(cid, 0.5)
                return arr
            
            mec_trust = layer_trust('mec', self.infrastructure_data['mec_servers'])
            cloud_trust = layer_trust('cloud', self.infrastructure_data['cloud_servers'])
            radio_trust = layer_trust('radio', self.infrastructure_data['radio_nodes'])
            wan_trust = layer_trust('wan', self.infrastructure_data.get('wan_nodes', []))
            
# --- Per-device trust: path-aware aggregation of serving component trusts ---
            device_trust = np.zeros(self.num_devices)
            device_paths = self.infrastructure_data.get('device_paths', {})
            r_paths = device_paths.get('radio', np.zeros(self.num_devices, dtype=int))
            m_paths = device_paths.get('mec', np.zeros(self.num_devices, dtype=int))
            # Optional WAN/Cloud use -1 as the explicit ABSENCE sentinel (generator);
            # 0 is a valid component index. Exclude absent layers from the geometric
            # mean (do not clamp -1 to 0).
            c_paths = device_paths.get('cloud', np.full(self.num_devices, -1, dtype=int))
            w_paths = device_paths.get('wan', np.full(self.num_devices, -1, dtype=int))
            uses_wan = device_paths.get('uses_wan')
            uses_cloud = device_paths.get('uses_cloud')
            if uses_wan is None:
                uses_wan = (w_paths >= 0)
            if uses_cloud is None:
                uses_cloud = (c_paths >= 0)
            
            for di in range(self.num_devices):
                # Clamp mandatory radio/mec indices to valid ranges.
                r_idx = min(max(int(r_paths[di]), 0), len(radio_trust) - 1) if len(radio_trust) > 0 else 0
                m_idx = min(max(int(m_paths[di]), 0), len(mec_trust) - 1) if len(mec_trust) > 0 else 0
                # Optional cloud/wan: include only if actually assigned.
                c_used = (c_paths[di] >= 0) and bool(uses_cloud[di]) if len(cloud_trust) > 0 else False
                w_used = (w_paths[di] >= 0) and bool(uses_wan[di]) if len(wan_trust) > 0 else False
                c_idx = min(max(int(c_paths[di]), 0), len(cloud_trust) - 1) if c_used else 0
                w_idx = min(max(int(w_paths[di]), 0), len(wan_trust) - 1) if w_used else 0
                
                # Path-aware aggregation: weighted geometric mean of serving components.
                # Weaker (failed) components pull the path trust down. Absent optional
                # layers are excluded (not treated as component 0).
                r_t = radio_trust[r_idx] if len(radio_trust) > 0 else 0.5
                m_t = mec_trust[m_idx] if len(mec_trust) > 0 else 0.5
                c_t = cloud_trust[c_idx] if (c_used and len(cloud_trust) > 0) else None
                w_t = wan_trust[w_idx] if (w_used and len(wan_trust) > 0) else None
                
                # Weighted geometric mean (serving components all matter; weakest link effect).
                #
                # P5 decision — posterior_service_trust is deliberately NOT
                # blended in here. It is a service-level global summary, so
                # including it pulls every device toward the service mean and
                # measurably weakens path-awareness (measured: drop between a
                # device on a failed MEC vs a healthy MEC falls from -0.195 to
                # -0.146 at w=0.25 and -0.097 at w=0.50). The service
                # posterior is reported through F4/S5/S6 instead, where a global
                # view is the correct question.
                path_vals = [r_t, m_t]
                if c_t is not None:
                    path_vals.append(c_t)
                if w_t is not None:
                    path_vals.append(w_t)
                path_vals = np.array([v for v in path_vals if v is not None and v > 0], dtype=float)
                if len(path_vals) > 0:
                    device_trust[di] = float(np.exp(np.mean(np.log(np.clip(path_vals, 1e-3, 1.0)))))
                else:
                    device_trust[di] = 0.5
            
            # Store results
            self.results['device_trust'][t] = np.clip(device_trust, 0.01, 0.99)
            self.results['mec_trust'][t] = np.clip(mec_trust, 0.01, 0.99)
            self.results['cloud_trust'][t] = np.clip(cloud_trust, 0.01, 0.99)
            self.results['radio_trust'][t] = np.clip(radio_trust, 0.01, 0.99)
            self.results['wan_trust'][t] = np.clip(wan_trust, 0.01, 0.99)
        
        # Store service quality metrics for visualization
        self.results['service_quality_metrics'] = self.service_quality_data
        
        logger.info("Path-aware vertical trust computation completed")

    def _apply_failure_once(self, layer: str, idx: int, time_step: int) -> None:
        """Degrade one infrastructure component at a scheduled time and log the event."""
        ed = self.config.evidence_defaults
        applied_labels = []
        if layer == 'MEC' and idx < len(self.infrastructure_data['mec_servers']):
                mec = self.infrastructure_data['mec_servers'][idx]
                mec['cpu_utilization'] = min(0.99, ed.resolve('component','cpu_utilization',mec,context='mec failure') + 0.2)
                mec['success_rate'] = max(0.05, ed.resolve('component','success_rate',mec,context='mec failure') - 0.6)
                mec['trust_level'] = max(0.05, ed.resolve('trust_baseline','mec',mec,context='mec failure') * 0.4)
                # Degrade formal model parameters
                mec['proc_latency'] = min(200, ed.resolve('component','proc_latency',mec,context='mec failure') * 3)
                label = f"MEC-{idx+1}"
                self.failure_events.append({'layer': 'MEC', 'id': label, 'step': time_step})
                applied_labels.append(label)
        elif layer == 'Cloud' and idx < len(self.infrastructure_data['cloud_servers']):
                cloud = self.infrastructure_data['cloud_servers'][idx]
                cloud['cpu_utilization'] = min(0.98, ed.resolve('component','cpu_utilization',cloud,context='cloud failure') + 0.3)
                cloud['success_rate'] = max(0.50, ed.resolve('component','success_rate',cloud,context='cloud failure') - 0.4)
                cloud['trust_level'] = max(0.10, ed.resolve('trust_baseline','cloud',cloud,context='cloud failure') * 0.5)
                label = f"Cloud-{idx+1}"
                self.failure_events.append({'layer': 'Cloud', 'id': label, 'step': time_step})
                applied_labels.append(label)
        elif layer == 'Radio' and idx < len(self.infrastructure_data['radio_nodes']):
                radio = self.infrastructure_data['radio_nodes'][idx]
                radio['success_rate'] = max(0.20, ed.resolve('component','success_rate',radio,context='radio failure') - 0.5)
                radio['trust_level'] = max(0.05, ed.resolve('trust_baseline','radio',radio,context='radio failure') * 0.5)
                # Degrade formal model parameters
                radio['reliability'] = max(0.3, ed.resolve('component','reliability',radio,context='radio failure') - 0.4)
                radio['packet_loss'] = min(0.2, ed.resolve('component','packet_loss',radio,context='radio failure') + 0.1)
                radio['bandwidth'] = max(10, ed.resolve('component','bandwidth',radio,context='radio failure') * 0.3)
                label = f"Radio-{idx+1}"
                self.failure_events.append({'layer': 'Radio', 'id': label, 'step': time_step})
                applied_labels.append(label)
        elif layer == 'WAN' and idx < len(self.infrastructure_data['wan_nodes']):
                wan = self.infrastructure_data['wan_nodes'][idx]
                wan['packet_loss_rate'] = min(0.5, ed.resolve('component','packet_loss_rate',wan,context='wan failure') + 0.25)
                wan['trust_level'] = max(0.05, ed.resolve('trust_baseline','wan',wan,context='wan failure') * 0.4)
                label = f"WAN-{idx+1}"
                self.failure_events.append({'layer': 'WAN', 'id': label, 'step': time_step})
                applied_labels.append(label)
        if applied_labels:
            logger.info(f"Applied failures at t={time_step}: {applied_labels}")

    def _is_component_failed(self, layer: str, index_zero_based: int, time_step: int) -> bool:
        """Return True if a failure event for this component has occurred at or before time_step."""
        comp_id = f"{layer}-{index_zero_based + 1}"
        for ev in self.failure_events:
            try:
                if ev['layer'] == layer and ev['id'] == comp_id and time_step >= ev['step']:
                    return True
            except Exception:
                continue
        return False
    
    def generate_visualizations(self):
        """Generate visualization plots for vertical trust simulation"""
        logger.info("Generating visualizations...")
        
        # Ensure infrastructure_data exists for device-infrastructure plots
        if not hasattr(self, 'infrastructure_data'):
            logger.debug("Initializing infrastructure_data for device-infrastructure visualizations")
            self.infrastructure_data = self.generate_infrastructure_data()
        
        # Create output directory - use version-specific folder if FIG_VERSION is set
        fig_version = os.environ.get('FIG_VERSION')
        if fig_version:
            output_dir = f"docs/images/{fig_version}/{self.scenario_name}"
            # Also create main folder for compatibility
            main_output_dir = f"docs/images/{self.scenario_name}"
            os.makedirs(main_output_dir, exist_ok=True)
        else:
            output_dir = f"docs/images/{self.scenario_name}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate plots
        InfrastructurePlotter.plot_vertical_trust_evolution_smoothed(self, output_dir)
        InfrastructurePlotter.plot_vertical_trust_evolution_unsmoothed(self, output_dir)  # Add unsmoothed version
        # Compare failed vs normal per layer (averages)
        self._plot_failed_vs_normal_comparison(output_dir)
        # New: event-aligned view around failure onset with uncertainty bands
        self._plot_failed_event_aligned(output_dir)
        self.plot_service_quality_correlation(output_dir)
        self.plot_cross_layer_propagation(output_dir)
        # Policy: S2 shows malfunction-triage panel (no ROC/CM)
        self.plot_malfunction_triage_panel(output_dir)
        # Also write composite realistic_analysis asset expected by docs
        self.plot_realistic_failures_composite(output_dir)
        # Aggregate state-conditional and event-aligned views into a single composite
        self._plot_failed_composite(output_dir)
        
        # Device-to-Infrastructure Trust Visualizations
        # S2 has normal devices only, infrastructure can be normal or failed
        try:
            from visualization import TrustNetworkPlotter
            TrustNetworkPlotter.plot_device_to_device_trust_similarity(
                device_trust=self.results['device_trust'],
                infrastructure_trust={
                    'radio': self.results.get('radio_trust', np.array([])),
                    'mec': self.results.get('mec_trust', np.array([])),
                    'cloud': self.results.get('cloud_trust', np.array([])),
                    'wan': self.results.get('wan_trust', np.array([])),
                },
                device_paths=self.infrastructure_data.get('device_paths', {}),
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
                scenario_name='S2',
            )
            TrustNetworkPlotter.plot_device_to_infrastructure_trust_similarity(
                device_trust=self.results['device_trust'],
                infrastructure_trust={
                    'radio': self.results.get('radio_trust', np.array([])),
                    'mec': self.results.get('mec_trust', np.array([])),
                    'cloud': self.results.get('cloud_trust', np.array([])),
                    'wan': self.results.get('wan_trust', np.array([])),
                },
                device_paths=self.infrastructure_data.get('device_paths', {}),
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
                scenario_name='S2',
            )
        except Exception as e:
            logger.warning(f"Failed to generate device-infrastructure visualizations for S2: {e}")
        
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
    
    def plot_vertical_trust_evolution_smoothed(self, output_dir):
        """Plot smoothed vertical trust evolution with WAN panel and device overlay indicators."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Smoothing parameter (reduced for more realistic fluctuations)
        sigma = 0.5
        
        # Prepare device overlay (used on all subplots)
        device_avg = np.mean(self.results['device_trust'], axis=1)
        device_smoothed = gaussian_filter1d(device_avg, sigma=sigma)
        q10 = np.percentile(self.results['device_trust'], 10, axis=1)
        q90 = np.percentile(self.results['device_trust'], 90, axis=1)

        # WAN panel (top-left): plot all WAN nodes, highlight failed, overlay device avg
        failed_wan = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'WAN'}
        if self.results['wan_trust'].shape[1] > 0:
            wan_mat = self.results['wan_trust']
            colors = sns.color_palette('tab10', n_colors=max(10, wan_mat.shape[1]))
            for i in range(wan_mat.shape[1]):
                series = gaussian_filter1d(wan_mat[:, i], sigma=sigma)
                color = 'red' if i in failed_wan else colors[i % len(colors)]
                label = f'WAN-{i+1}' + (' (failed)' if i in failed_wan else '')
                ax1.plot(series, linewidth=2 if i in failed_wan else 1.6, color=color, alpha=0.95 if i in failed_wan else 0.85, label=label)
        # Device indicator overlay
        ax1.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax1.fill_between(range(len(device_smoothed)), q10, q90, alpha=0.08, color='gray', label='Device 10–90%')
        ax1.set_title('WAN Trust Evolution (Smoothed)')
        ax1.set_ylabel('Trust Value')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # MEC trust (top-right) with failed indices highlighted and device overlay
        failed_mec = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'MEC'}
        for i in range(self.results['mec_trust'].shape[1]):
            mec_id = f"MEC-{i+1}" + (" (failed)" if i in failed_mec else "")
            mec_data = self.results['mec_trust'][:, i]
            mec_smoothed = gaussian_filter1d(mec_data, sigma=sigma)
            color = 'red' if i in failed_mec else None
            ax2.plot(mec_smoothed, linewidth=2, label=mec_id, color=color, alpha=0.9 if color else 1.0)
        ax2.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax2.set_title('MEC Server Trust Evolution (Smoothed)')
        ax2.set_ylabel('Trust Value')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Cloud trust (bottom-left): plot all series with distinct colors, failed in red; band on median; add device overlay
        failed_cloud = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'Cloud'}
        if self.results['cloud_trust'].shape[1] > 0:
            cloud_mat = self.results['cloud_trust']
            median_series = gaussian_filter1d(np.median(cloud_mat, axis=1), sigma=sigma)
            ax3.fill_between(range(len(median_series)), median_series - 0.05, median_series + 0.05, alpha=0.15, color='green', label='Cloud median ±0.05')
            colors = sns.color_palette('Greens', n_colors=max(3, cloud_mat.shape[1]+1))
            for i in range(cloud_mat.shape[1]):
                series = gaussian_filter1d(cloud_mat[:, i], sigma=sigma)
                color = 'red' if i in failed_cloud else colors[min(i+1, len(colors)-1)]
                label = f'Cloud-{i+1}' + (' (failed)' if i in failed_cloud else ' (ok)')
                ax3.plot(series, linewidth=2 if i in failed_cloud else 1.5, color=color, alpha=0.95 if i in failed_cloud else 0.8, label=label)
        ax3.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax3.set_title('Cloud Server Trust Evolution (Smoothed)')
        ax3.set_xlabel('Time Steps')
        ax3.set_ylabel('Trust Value')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Radio trust (bottom-right) with failed highlight and device overlay
        failed_radio = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'Radio'}
        colors = sns.color_palette('tab10', n_colors=max(10, self.results['radio_trust'].shape[1]))
        for i in range(self.results['radio_trust'].shape[1]):
            radio_id = f'Radio-{i+1}' + (' (failed)' if i in failed_radio else '')
            radio_data = self.results['radio_trust'][:, i]
            radio_smoothed = gaussian_filter1d(radio_data, sigma=sigma)
            color = 'red' if i in failed_radio else colors[i % len(colors)]
            ax4.plot(radio_smoothed, linewidth=2 if i in failed_radio else 1.6, label=radio_id, alpha=0.9 if i in failed_radio else 0.85, color=color)
        ax4.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax4.set_title('Radio Node Trust Evolution (Smoothed)')
        ax4.set_xlabel('Time Steps')
        ax4.set_ylabel('Trust Value')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        # Failure step markers on all subplots
        failure_steps = sorted({ev['step'] for ev in self.failure_events})
        for step in failure_steps:
            ax1.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax2.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax3.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax4.axvline(step, color='gray', linestyle=':', alpha=0.4)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/vertical_trust_evolution_smoothed.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_vertical_trust_evolution_unsmoothed(self, output_dir):
        """Plot unsmoothed vertical trust evolution to show natural fluctuations."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # No smoothing - show raw data
        sigma = 0.0

        # Prepare device overlay (used on all subplots)
        device_avg = np.mean(self.results['device_trust'], axis=1)
        device_unsmoothed = device_avg  # No smoothing
        q10 = np.percentile(self.results['device_trust'], 10, axis=1)
        q90 = np.percentile(self.results['device_trust'], 90, axis=1)

        # WAN panel (top-left): plot all WAN nodes, highlight failed, overlay device avg
        failed_wan = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'WAN'}
        if self.results['wan_trust'].shape[1] > 0:
            wan_mat = self.results['wan_trust']
            colors = sns.color_palette('tab10', n_colors=max(10, wan_mat.shape[1]))
            for i in range(wan_mat.shape[1]):
                series = wan_mat[:, i]  # No smoothing
                color = 'red' if i in failed_wan else colors[i % len(colors)]
                label = f'WAN-{i+1}' + (' (failed)' if i in failed_wan else '')
                ax1.plot(series, linewidth=2 if i in failed_wan else 1.6, color=color, alpha=0.95 if i in failed_wan else 0.85, label=label)
        # Device indicator overlay
        ax1.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax1.fill_between(range(len(device_unsmoothed)), q10, q90, alpha=0.08, color='gray', label='Device 10–90%')
        ax1.set_title('WAN Trust Evolution (Unsmoothed)')
        ax1.set_ylabel('Trust Value')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # MEC trust (top-right) with failed indices highlighted and device overlay
        failed_mec = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'MEC'}
        for i in range(self.results['mec_trust'].shape[1]):
            mec_id = f"MEC-{i+1}" + (" (failed)" if i in failed_mec else "")
            mec_data = self.results['mec_trust'][:, i]
            mec_unsmoothed = mec_data  # No smoothing
            color = 'red' if i in failed_mec else None
            ax2.plot(mec_unsmoothed, linewidth=2, label=mec_id, color=color, alpha=0.9 if color else 1.0)
        ax2.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax2.set_title('MEC Server Trust Evolution (Unsmoothed)')
        ax2.set_ylabel('Trust Value')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Cloud trust (bottom-left) with failed indices highlighted and device overlay
        failed_cloud = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'Cloud'}
        if self.results['cloud_trust'].shape[1] > 0:
            cloud_mat = self.results['cloud_trust']
            median_series = np.median(cloud_mat, axis=1)  # No smoothing
            ax3.fill_between(range(len(median_series)), median_series - 0.05, median_series + 0.05, alpha=0.15, color='green', label='Cloud median ±0.05')
            colors = sns.color_palette('Greens', n_colors=max(3, cloud_mat.shape[1]+1))
            for i in range(cloud_mat.shape[1]):
                series = cloud_mat[:, i]  # No smoothing
                color = 'red' if i in failed_cloud else colors[min(i+1, len(colors)-1)]
                label = f'Cloud-{i+1}' + (' (failed)' if i in failed_cloud else ' (ok)')
                ax3.plot(series, linewidth=2 if i in failed_cloud else 1.5, color=color, alpha=0.95 if i in failed_cloud else 0.8, label=label)
        ax3.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax3.set_title('Cloud Server Trust Evolution (Unsmoothed)')
        ax3.set_xlabel('Time Steps')
        ax3.set_ylabel('Trust Value')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Radio trust (bottom-right) with failed indices highlighted and device overlay
        failed_radio = {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == 'Radio'}
        colors = sns.color_palette('tab10', n_colors=max(10, self.results['radio_trust'].shape[1]))
        for i in range(self.results['radio_trust'].shape[1]):
            radio_id = f'Radio-{i+1}' + (' (failed)' if i in failed_radio else '')
            radio_data = self.results['radio_trust'][:, i]
            radio_unsmoothed = radio_data  # No smoothing
            color = 'red' if i in failed_radio else colors[i % len(colors)]
            ax4.plot(radio_unsmoothed, linewidth=2 if i in failed_radio else 1.6, label=radio_id, alpha=0.9 if i in failed_radio else 0.85, color=color)
        ax4.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax4.set_title('Radio Node Trust Evolution (Unsmoothed)')
        ax4.set_xlabel('Time Steps')
        ax4.set_ylabel('Trust Value')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        # Add failure event markers
        for ev in self.failure_events:
            step = ev['step']
            ax1.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax2.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax3.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax4.axvline(step, color='gray', linestyle=':', alpha=0.4)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/vertical_trust_evolution_unsmoothed.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_failed_vs_normal_comparison(self, output_dir):
        """State-conditional comparison of trust trajectories for failed vs normal components.

        Rather than averaging by eventual outcome (which mixes pre-/post-failure periods),
        this implementation computes, at each time t, the average over the set of components
        that are actually in the failed state at t (failure already triggered), and compares it
        with the contemporaneous average over components that have not yet failed.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        layer_names = ['MEC', 'Cloud', 'Radio', 'WAN']
        series_map = {
            'MEC': self.results['mec_trust'],
            'Cloud': self.results['cloud_trust'],
            'Radio': self.results['radio_trust'],
            'WAN': self.results['wan_trust'],
        }
        failed_by_layer = {ln: {int(ev['id'].split('-')[1]) - 1 for ev in self.failure_events if ev['layer'] == ln} for ln in layer_names}

        # Device overlay - FIX: Exclude malfunctioning devices from normal device trust
        if self.results['device_trust'] is not None:
            normal_indices = getattr(self, 'normal_indices', None)
            if normal_indices is not None and len(normal_indices) > 0:
                device_avg = np.mean(self.results['device_trust'][:, normal_indices], axis=1)
            else:
                device_avg = np.mean(self.results['device_trust'], axis=1)
        else:
            device_avg = None
        sigma = 0.5

        for ax, ln in zip(axes.flatten(), layer_names):
            data = series_map[ln]
            if data is None or data.size == 0:
                ax.set_visible(False)
                continue
            # Build per-index failure onset map
            onset_by_idx = {}
            for ev in self.failure_events:
                if ev['layer'] == ln:
                    try:
                        idx = int(ev['id'].split('-')[1]) - 1
                        onset_by_idx[idx] = ev['step']
                    except Exception:
                        continue
            T = data.shape[0]
            # State-conditional means over time
            failed_mean = np.full(T, np.nan)
            normal_mean = np.full(T, np.nan)
            for t in range(T):
                failed_idxs_t = [idx for idx, s in onset_by_idx.items() if t >= s]
                normal_idxs_t = [i for i in range(data.shape[1]) if i not in onset_by_idx or t < onset_by_idx.get(i, T+1)]
                if len(failed_idxs_t) > 0:
                    failed_mean[t] = float(np.mean(data[t, failed_idxs_t]))
                if len(normal_idxs_t) > 0:
                    normal_mean[t] = float(np.mean(data[t, normal_idxs_t]))
            # Light smoothing without leaking future information (one-sided EMA)
            def ema(arr, alpha=0.3):
                out = np.copy(arr)
                prev = np.nan
                for i in range(len(arr)):
                    x = arr[i]
                    if np.isnan(prev):
                        prev = x
                    elif not np.isnan(x):
                        prev = alpha * x + (1 - alpha) * prev
                    out[i] = prev
                return out
            failed_sm = ema(failed_mean)
            normal_sm = ema(normal_mean)
            if np.any(~np.isnan(failed_sm)):
                ax.plot(failed_sm, color='red', linewidth=2, label=f'{ln} failed (state-conditional)')
            if np.any(~np.isnan(normal_sm)):
                ax.plot(normal_sm, color='black', linestyle='--', linewidth=2, label=f'{ln} normal (state-conditional)')
            if device_avg is not None:
                # Highlight the device average prominently (thicker, darker, distinct label)
                ax.plot(gaussian_filter1d(device_avg, sigma=sigma), color='#d62728',
                        linestyle='-', linewidth=3.0, alpha=0.95,
                        label='Device avg (highlighted)', zorder=5)
            for step in sorted({ev['step'] for ev in self.failure_events}):
                ax.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax.set_title(f'{ln}: Failed vs Normal (State-Conditional)')
            ax.set_xlabel('Time Steps')
            ax.set_ylabel('Trust Value')
            ax.grid(True, alpha=0.3)
            ax.legend()

        plt.tight_layout()
        plt.savefig(f"{output_dir}/failed_vs_normal_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_failed_event_aligned(self, output_dir):
        """Event-aligned averages around failure onset (τ = 0) with 10–90% bands per layer."""
        # CRITICAL FIX: Skip if no failure events
        if not self.failure_events or len(self.failure_events) == 0:
            logger.info("Skipping failed_event_aligned plot: no failure events")
            return
        
        layer_names = ['MEC', 'Cloud', 'Radio', 'WAN']
        series_map = {
            'MEC': self.results['mec_trust'],
            'Cloud': self.results['cloud_trust'],
            'Radio': self.results['radio_trust'],
            'WAN': self.results['wan_trust'],
        }
        pre, post = 15, 35
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        has_visible_axes = False
        for ax, ln in zip(axes.flatten(), layer_names):
            data = series_map[ln]
            if data is None or data.size == 0:
                ax.set_visible(False)
                continue
            # Map failure onset per index
            onset = {}
            for ev in self.failure_events:
                if ev['layer'] == ln:
                    try:
                        idx = int(ev['id'].split('-')[1]) - 1
                        onset[idx] = ev['step']
                    except Exception:
                        continue
            if not onset:
                ax.set_visible(False)
                continue
            has_visible_axes = True
            T = data.shape[0]
            window_len = pre + post + 1
            aligned = []
            for idx, t0 in onset.items():
                series = data[:, idx]
                arr = np.full(window_len, np.nan)
                l = max(0, t0 - pre)
                r = min(T - 1, t0 + post)
                left_pad = pre - (t0 - l)
                arr[left_pad:left_pad + (r - l + 1)] = series[l:r+1]
                aligned.append(arr)
            aligned = np.array(aligned)
            valid_by_step = [
                values[np.isfinite(values)]
                for values in aligned.T
            ]
            mean = np.asarray([
                np.mean(values) if len(values) else np.nan
                for values in valid_by_step
            ])
            q10 = np.asarray([
                np.percentile(values, 10) if len(values) else np.nan
                for values in valid_by_step
            ])
            q90 = np.asarray([
                np.percentile(values, 90) if len(values) else np.nan
                for values in valid_by_step
            ])
            tau = np.arange(-pre, post + 1)
            ax.plot(tau, mean, color='red', linewidth=2, label=f'{ln} failed (aligned)')
            ax.fill_between(tau, q10, q90, color='red', alpha=0.15, label='10–90%')
            ax.axvline(0, color='gray', linestyle='--', alpha=0.6, label='Failure onset')
            ax.set_title(f'{ln}: Event-Aligned Failed Average (τ=0 onset)')
            ax.set_xlabel('τ (steps)')
            ax.set_ylabel('Trust Value')
            ax.grid(True, alpha=0.3)
            ax.legend()
        
        # CRITICAL FIX: Only save if there are visible axes
        if has_visible_axes:
            plt.tight_layout()
            plt.savefig(f"{output_dir}/failed_event_aligned.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.close()
            logger.info("Skipping failed_event_aligned plot: no visible axes (no failure events in any layer)")

    def _plot_failed_composite(self, output_dir):
        """Aggregate state-conditional and event-aligned views; annotate turning times (failure onsets)."""
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 6))
        series_map = {
            'MEC': self.results['mec_trust'],
            'Cloud': self.results['cloud_trust'],
            'Radio': self.results['radio_trust'],
            'WAN': self.results['wan_trust'],
        }
        layer_names = ['MEC', 'Cloud', 'Radio', 'WAN']
        layer_colors = {
            'MEC': '#1f77b4',      # Blue
            'Cloud': '#2ca02c',    # Green
            'Radio': '#ff7f0e',    # Orange
            'WAN': '#9467bd'       # Purple
        }
        
        # Left: state-conditional view for ALL layers with failures (FIX: was only showing one layer)
        layers_with_failures = []
        for ln in layer_names:
            data = series_map[ln]
            if data is None or data.size == 0:
                continue
            # Check if this layer has any failure events
            has_failures = any(ev['layer'] == ln for ev in self.failure_events)
            if has_failures:
                layers_with_failures.append(ln)
        
        if not layers_with_failures:
            logger.warning("No layers with failures found for failed_composite plot")
            plt.close()
            return
        
        # Plot state-conditional averages for each layer with failures
        for ln in layers_with_failures:
            data = series_map[ln]
            onset_by_idx = {}
            for ev in self.failure_events:
                if ev['layer'] == ln:
                    try:
                        idx = int(ev['id'].split('-')[1]) - 1
                        onset_by_idx[idx] = ev['step']
                    except Exception:
                        continue
            if not onset_by_idx:
                continue
                
            T = data.shape[0]
            failed_mean = np.full(T, np.nan)
            normal_mean = np.full(T, np.nan)
            for t in range(T):
                failed_idxs_t = [idx for idx, s in onset_by_idx.items() if t >= s]
                normal_idxs_t = [i for i in range(data.shape[1]) if i not in onset_by_idx or t < onset_by_idx.get(i, T+1)]
                if len(failed_idxs_t) > 0:
                    failed_mean[t] = float(np.mean(data[t, failed_idxs_t]))
                if len(normal_idxs_t) > 0:
                    normal_mean[t] = float(np.mean(data[t, normal_idxs_t]))
            
            color = layer_colors.get(ln, 'gray')
            axL.plot(failed_mean, color=color, linewidth=2, linestyle='-', label=f'{ln} failed (state-conditional)')
            axL.plot(normal_mean, color=color, linewidth=1.5, linestyle='--', alpha=0.7, label=f'{ln} normal (state-conditional)')
            
            # Mark failure onset times for this layer
            for step in sorted({ev['step'] for ev in self.failure_events if ev['layer'] == ln}):
                axL.axvline(step, color=color, linestyle=':', alpha=0.4, linewidth=1)
        
        axL.set_title('State-Conditional View (All Layers with Failures)')
        axL.set_xlabel('Time Steps')
        axL.set_ylabel('Trust Value')
        axL.legend(loc='best', fontsize=9)
        axL.grid(True, alpha=0.3)

        # Right: event-aligned aggregate across all layers
        pre, post = 15, 35
        txt_lines = []
        for ln in ['MEC', 'Cloud', 'Radio', 'WAN']:
            mat = series_map[ln]
            if mat is None or mat.size == 0:
                continue
            onset = {}
            for ev in self.failure_events:
                if ev['layer'] == ln:
                    try:
                        onset[int(ev['id'].split('-')[1]) - 1] = ev['step']
                    except Exception:
                        continue
            if not onset:
                continue
            T = mat.shape[0]
            window_len = pre + post + 1
            aligned = []
            steps = sorted(set(onset.values()))
            txt_lines.append(f"{ln}: onsets {steps}")
            for idx, t0 in onset.items():
                arr = np.full(window_len, np.nan)
                l = max(0, t0 - pre)
                r = min(T - 1, t0 + post)
                left_pad = pre - (t0 - l)
                arr[left_pad:left_pad + (r - l + 1)] = mat[l:r+1, idx]
                aligned.append(arr)
            aligned = np.array(aligned)
            valid_by_step = [
                values[np.isfinite(values)]
                for values in aligned.T
            ]
            mean = np.asarray([
                np.mean(values) if len(values) else np.nan
                for values in valid_by_step
            ])
            tau = np.arange(-pre, post + 1)
            axR.plot(tau, mean, linewidth=2, label=ln)
        axR.axvline(0, color='gray', linestyle='--', alpha=0.6, label='Failure onset (τ=0)')
        axR.set_title('Event-Aligned Failed Averages by Layer')
        axR.set_xlabel('τ (steps)')
        axR.set_ylabel('Trust Value')
        axR.grid(True, alpha=0.3)
        axR.legend()
        axR.text(1.02, 0.5, "\n".join(txt_lines), transform=axR.transAxes, va='center', fontsize=9)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/failed_composite.png", dpi=300, bbox_inches='tight')
        plt.close()

    def plot_realistic_failures_composite(self, output_dir=None) -> None:
        """Create an improved composite figure showing failed vs normal averages per layer.
        Shows failed device curves from the beginning (full trajectory) with type-specific colors,
        dotted lines for failed, continuous for normal, and failure trigger points marked with vertical lines.
        """
        # Default to the legacy location when called outside a versioned run.
        output_dir = output_dir or os.path.join('docs', 'images', 'S2_VerticalOnly')
        os.makedirs(output_dir, exist_ok=True)

        # Layer-specific colors (same for normal and failed of same type)
        layer_colors = {
            'MEC': '#1f77b4',      # Blue
            'Cloud': '#2ca02c',    # Green
            'Radio': '#ff7f0e',    # Orange
            'WAN': '#9467bd'       # Purple
        }
        
        sigma = 0.5
        series_map = {
            'MEC': self.results['mec_trust'],
            'Cloud': self.results['cloud_trust'],
            'Radio': self.results['radio_trust'],
            'WAN': self.results['wan_trust'],
        }
        
        # Build failure onset map by layer
        failed_by_layer = {}
        failure_onsets_by_layer = {}
        for ln in ['MEC', 'Cloud', 'Radio', 'WAN']:
            failed_by_layer[ln] = {}
            failure_onsets_by_layer[ln] = []
            for ev in self.failure_events:
                if ev['layer'] == ln:
                    try:
                        idx = int(ev['id'].split('-')[1]) - 1
                        failed_by_layer[ln][idx] = ev['step']
                        failure_onsets_by_layer[ln].append(ev['step'])
                    except Exception:
                        continue
            failure_onsets_by_layer[ln] = sorted(set(failure_onsets_by_layer[ln]))

        # Create single panel figure showing combined view
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        T = self.num_time_steps
        
        # Build mapping of failure steps to specific node IDs for labeling
        failure_labels_by_step = {}
        for ln in ['MEC', 'Cloud', 'Radio', 'WAN']:
            for idx, step in failed_by_layer[ln].items():
                node_id = f'{ln}-{idx+1}'
                if step not in failure_labels_by_step:
                    failure_labels_by_step[step] = []
                failure_labels_by_step[step].append(node_id)
        
        for ln in ['MEC', 'Cloud', 'Radio', 'WAN']:
            mat_layer = series_map[ln]
            if mat_layer is None or mat_layer.size == 0:
                continue
            
            color = layer_colors[ln]
            idx_failed = sorted(list(failed_by_layer[ln].keys()))
            idx_all = list(range(mat_layer.shape[1]))
            idx_normal = [i for i in idx_all if i not in idx_failed]
            
            # Failed average: Show full trajectory from beginning (not state-conditional)
            # This shows the complete trust evolution including pre-failure period
            if idx_failed:
                failed_avg = gaussian_filter1d(np.mean(mat_layer[:, idx_failed], axis=1), sigma=sigma)
                ax.plot(failed_avg, color=color, linestyle=':', linewidth=2.5, alpha=0.9, 
                        label=f'{ln} failed')
            
            # Normal average
            if idx_normal:
                normal_avg = gaussian_filter1d(np.mean(mat_layer[:, idx_normal], axis=1), sigma=sigma)
                ax.plot(normal_avg, color=color, linestyle='-', linewidth=2, alpha=0.9, 
                        label=f'{ln} normal')
        
        # Failure trigger points: Vertical lines with labels showing which nodes failed
        ylim = ax.get_ylim()
        y_range = ylim[1] - ylim[0]
        
        # Sort steps and assign vertical positions to avoid label overlap
        sorted_steps = sorted(failure_labels_by_step.keys())
        label_positions = {}  # step -> y_position
        
        # Calculate positions with spacing to avoid overlap
        base_y = ylim[0] + y_range * 0.05  # Start 5% from bottom
        spacing = y_range * 0.08  # 8% spacing between labels
        for i, step in enumerate(sorted_steps):
            label_positions[step] = base_y + (i % 3) * spacing  # Cycle through 3 positions
        
        for step in sorted_steps:
            # Determine layer color from first node in the list
            # If multiple layers fail at same step, use first one (shouldn't happen in our schedule)
            first_node = failure_labels_by_step[step][0]
            layer = first_node.split('-')[0]
            color = layer_colors[layer]
            
            # Vertical dashed line marking failure trigger point (colored by layer)
            ax.axvline(step, color=color, linestyle='--', alpha=0.7, linewidth=2.5, zorder=1)
            
            # Label showing which nodes failed at this step
            node_list = ', '.join(failure_labels_by_step[step])
            y_label = label_positions[step]
            
            # Create label with colored border matching the layer
            ax.text(step, y_label, f'step {step}\n{node_list}', 
                    ha='center', va='bottom', fontsize=9, color=color, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, 
                             edgecolor=color, linewidth=2),
                    zorder=2)
        
        # Device overlay - make it more distinct with thicker line, solid style, and higher contrast color
        device_avg = np.mean(self.results['device_trust'], axis=1)
        device_smoothed = gaussian_filter1d(device_avg, sigma=sigma)
        q10 = np.percentile(self.results['device_trust'], 10, axis=1)
        q90 = np.percentile(self.results['device_trust'], 90, axis=1)
        q10_smooth = gaussian_filter1d(q10, sigma=sigma)
        q90_smooth = gaussian_filter1d(q90, sigma=sigma)
        ax.fill_between(range(len(device_smoothed)), q10_smooth, q90_smooth, 
                       color='darkgray', alpha=0.2, zorder=0)
        ax.plot(device_smoothed, color='#2c2c2c', linestyle='-', linewidth=3, alpha=0.9, 
                label='Device avg (10-90% band)', zorder=1)
        
        ax.set_title('Infrastructure Trust Evolution: Failed vs Normal Components by Layer', 
                    fontweight='bold', fontsize=13)
        ax.set_xlabel('Time Steps', fontsize=11)
        ax.set_ylabel('Trust Value', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9, ncol=2, framealpha=0.9)
        
        plt.tight_layout()
        out_path = os.path.join(output_dir, 'infrastructure_failure_analysis.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_service_quality_correlation(self, output_dir):
        """Plot service quality correlation analysis with device class distinction"""
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # Get final device trust values
        final_device_trust = self.results['device_trust'][-1]
        
        # Get device class indices
        malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        normal_indices = getattr(self, 'normal_indices', np.setdiff1d(np.arange(self.num_devices), malfunctioning_indices) if len(malfunctioning_indices) > 0 else np.arange(self.num_devices))
        
        # Latency vs Trust (with class coloring)
        if len(normal_indices) > 0:
            ax1.scatter(self.service_quality_data['latency'][normal_indices], final_device_trust[normal_indices], 
                       alpha=0.6, color='green', s=30, label='Normal')
        if len(malfunctioning_indices) > 0:
            ax1.scatter(self.service_quality_data['latency'][malfunctioning_indices], final_device_trust[malfunctioning_indices], 
                       alpha=0.7, color='orange', s=40, marker='s', label='Malfunctioning')
        
        z1 = np.polyfit(self.service_quality_data['latency'], final_device_trust, 1)
        p1 = np.poly1d(z1)
        ax1.plot(self.service_quality_data['latency'], p1(self.service_quality_data['latency']), 
                "r--", alpha=0.8, linewidth=2, label='Trend')
        corr1 = np.corrcoef(self.service_quality_data['latency'], final_device_trust)[0,1]
        ax1.set_xlabel('Latency (ms)')
        ax1.set_ylabel('Trust Value')
        ax1.set_title(f'Latency vs Trust\n(r = {corr1:.3f})')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Availability vs Trust (with class coloring)
        if len(normal_indices) > 0:
            ax2.scatter(self.service_quality_data['availability'][normal_indices], final_device_trust[normal_indices], 
                       alpha=0.6, color='green', s=30, label='Normal')
        if len(malfunctioning_indices) > 0:
            ax2.scatter(self.service_quality_data['availability'][malfunctioning_indices], final_device_trust[malfunctioning_indices], 
                       alpha=0.7, color='orange', s=40, marker='s', label='Malfunctioning')
        
        z2 = np.polyfit(self.service_quality_data['availability'], final_device_trust, 1)
        p2 = np.poly1d(z2)
        ax2.plot(self.service_quality_data['availability'], p2(self.service_quality_data['availability']), 
                "r--", alpha=0.8, linewidth=2, label='Trend')
        corr2 = np.corrcoef(self.service_quality_data['availability'], final_device_trust)[0,1]
        ax2.set_xlabel('Availability')
        ax2.set_ylabel('Trust Value')
        ax2.set_title(f'Availability vs Trust\n(r = {corr2:.3f})')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Throughput vs Trust (with class coloring)
        if len(normal_indices) > 0:
            ax3.scatter(self.service_quality_data['throughput'][normal_indices], final_device_trust[normal_indices], 
                       alpha=0.6, color='green', s=30, label='Normal')
        if len(malfunctioning_indices) > 0:
            ax3.scatter(self.service_quality_data['throughput'][malfunctioning_indices], final_device_trust[malfunctioning_indices], 
                       alpha=0.7, color='orange', s=40, marker='s', label='Malfunctioning')
        
        z3 = np.polyfit(self.service_quality_data['throughput'], final_device_trust, 1)
        p3 = np.poly1d(z3)
        ax3.plot(self.service_quality_data['throughput'], p3(self.service_quality_data['throughput']), 
                "r--", alpha=0.8, linewidth=2, label='Trend')
        corr3 = np.corrcoef(self.service_quality_data['throughput'], final_device_trust)[0,1]
        ax3.set_xlabel('Throughput (Mbps)')
        ax3.set_ylabel('Trust Value')
        ax3.set_title(f'Throughput vs Trust\n(r = {corr3:.3f})')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/service_quality_correlation.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_cross_layer_propagation(self, output_dir):
        """Plot conceptual cross-layer trust propagation"""
        fig, ax = plt.subplots(figsize=(10, 7)) # Reduced size
        
        layers = {
            'Cloud': self.num_cloud_servers,
            'WAN': self.num_wan_nodes, # Added WAN layer
            'MEC': self.num_mec_servers,
            'Radio': self.num_radio_nodes,
            'Device': 3 # Representing a few devices
        }
        
        positions = {}
        y_pos = 1.0
        
        for layer, count in layers.items():
            x_pos = np.linspace(0.1, 0.9, count)
            for i in range(count):
                node_id = f"{layer}_{i}"
                positions[node_id] = (x_pos[i], y_pos)
            y_pos -= 0.2
            
        # Draw nodes
        for node_id, pos in positions.items():
            layer_name = node_id.split('_')[0]
            color = {'Device': 'skyblue', 'Radio': 'lightgreen', 'MEC': 'salmon', 'WAN': 'gold', 'Cloud': 'plum'}[layer_name]
            ax.add_patch(plt.Circle(pos, 0.04, color=color, zorder=3))
            ax.text(pos[0], pos[1], layer_name, ha='center', va='center', fontsize=9)
            
        # Draw connections
        connections = [
            ('Device', 'Radio'),
            ('Radio', 'MEC'),
            ('MEC', 'WAN'), # MEC connects through WAN
            ('WAN', 'Cloud')  # WAN connects to Cloud
        ]
        
        for top_layer, bottom_layer in connections:
            for top_node in [n for n in positions if n.startswith(top_layer)]:
                for bottom_node in [n for n in positions if n.startswith(bottom_layer)]:
                    ax.plot([positions[top_node][0], positions[bottom_node][0]],
                            [positions[top_node][1], positions[bottom_node][1]],
                            color='gray', linestyle='-', linewidth=0.8, alpha=0.6)
        
        ax.set_title('S2 - Cross-Layer Trust Propagation with WAN')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.1)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/cross_layer_propagation.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_malfunction_triage_panel(self, output_dir):
        """Generate malfunction-triage panel (2x3 layout, no overlays)."""
        malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        normal_indices = getattr(self, 'normal_indices', np.setdiff1d(np.arange(self.num_devices), malfunctioning_indices) if len(malfunctioning_indices) > 0 else np.arange(self.num_devices))
        device_trust = self.results.get('device_trust')

        if device_trust is None or device_trust.size == 0:
            logger.warning("plot_malfunction_triage_panel: No device trust data")
            return

        if len(malfunctioning_indices) == 0:
            logger.info("plot_malfunction_triage_panel: No malfunctioning devices to triage")
            malfunctioning_indices = np.array([], dtype=int)
            normal_indices = np.arange(self.num_devices)

        trust_variance = np.var(device_trust, axis=0)
        coordination_scores = np.zeros(self.num_devices)
        for i in range(self.num_devices):
            device_trust_series = device_trust[:, i]
            peer_trusts = device_trust[:, np.setdiff1d(np.arange(self.num_devices), i)]
            if peer_trusts.size > 0:
                correlations = [np.corrcoef(device_trust_series, peer_trusts[:, j])[0, 1]
                                for j in range(min(10, peer_trusts.shape[1]))]
                coordination_scores[i] = np.mean([c for c in correlations if not np.isnan(c)])
            else:
                coordination_scores[i] = 0.0

        trust_drop = device_trust[0] - device_trust[-1]
        variance_norm = (trust_variance - trust_variance.min()) / (trust_variance.max() - trust_variance.min() + 1e-6)
        coordination_norm = 1 - (coordination_scores - coordination_scores.min()) / (coordination_scores.max() - coordination_scores.min() + 1e-6)
        drop_norm = (trust_drop - trust_drop.min()) / (trust_drop.max() - trust_drop.min() + 1e-6)
        malfunction_likelihood = 0.4 * variance_norm + 0.3 * coordination_norm + 0.3 * drop_norm

        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.scatter(coordination_scores[normal_indices], trust_variance[normal_indices],
                    c='green', alpha=0.6, s=40, label='Normal', edgecolors='darkgreen', linewidth=0.5)
        if len(malfunctioning_indices) > 0:
            ax1.scatter(coordination_scores[malfunctioning_indices], trust_variance[malfunctioning_indices],
                        c='orange', alpha=0.8, s=60, marker='s', label='Malfunctioning', edgecolors='darkorange', linewidth=0.5)
        ax1.set_xlabel('Coordination Score (correlation with peers)', fontsize=10)
        ax1.set_ylabel('Trust Variance (over time)', fontsize=10)
        ax1.set_title('Malfunction Signature: Variance vs Coordination', fontsize=11, fontweight='bold', pad=10)
        ax1.legend(fontsize=9, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')

        ax2 = fig.add_subplot(gs[0, 1])
        nd_td = trust_drop[normal_indices]
        nd_td = nd_td[np.isfinite(nd_td)] if nd_td.size else nd_td
        ax2.hist(nd_td, bins=25, alpha=0.7, color='green', label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            md_td = trust_drop[malfunctioning_indices]
            md_td = md_td[np.isfinite(md_td)] if md_td.size else md_td
            ax2.hist(md_td, bins=20, alpha=0.8, color='orange', label='Malfunctioning', edgecolor='darkorange', linewidth=0.8)
        ax2.set_xlabel('Trust Drop (initial - final)', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Trust Degradation Pattern', fontsize=11, fontweight='bold', pad=10)
        ax2.legend(fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')

        ax3 = fig.add_subplot(gs[0, 2])
        nd_ml = malfunction_likelihood[normal_indices]
        nd_ml = nd_ml[np.isfinite(nd_ml)] if nd_ml.size else nd_ml
        ax3.hist(nd_ml, bins=25, alpha=0.7, color='green', label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            md_ml = malfunction_likelihood[malfunctioning_indices]
            md_ml = md_ml[np.isfinite(md_ml)] if md_ml.size else md_ml
            ax3.hist(md_ml, bins=20, alpha=0.8, color='orange', label='Malfunctioning', edgecolor='darkorange', linewidth=0.8)
        ax3.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Triage Threshold', alpha=0.8)
        ax3.set_xlabel('Malfunction Likelihood Score', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.set_title('Malfunction Likelihood Distribution', fontsize=11, fontweight='bold', pad=10)
        ax3.legend(fontsize=9, framealpha=0.9)
        ax3.grid(True, alpha=0.3, axis='y', linestyle='--')

        ax4 = fig.add_subplot(gs[1, 0])
        device_counts = [len(normal_indices), len(malfunctioning_indices)]
        device_labels = [f'Normal\n({len(normal_indices)})', f'Malfunctioning\n({len(malfunctioning_indices)})']
        colors_pie = ['#2ecc71', '#e67e22']
        explode = (0.05, 0.1) if len(malfunctioning_indices) > 0 else (0, 0)
        if sum(device_counts) > 0:
            wedges, texts, autotexts = ax4.pie(device_counts, labels=device_labels, colors=colors_pie,
                                               autopct='%1.1f%%', startangle=90,
                                               textprops={'fontsize': 10, 'weight': 'bold'},
                                               explode=explode, shadow=True)
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontsize(11)
            ax4.set_title('Device Distribution', fontsize=11, fontweight='bold', pad=15)

        ax5 = fig.add_subplot(gs[1, 1])
        flagged = np.sum(malfunction_likelihood > 0.5)
        tp = np.sum(malfunction_likelihood[malfunctioning_indices] > 0.5) if len(malfunctioning_indices) > 0 else 0
        fp = np.sum(malfunction_likelihood[normal_indices] > 0.5)
        metrics_names = ['Total\nFlagged', 'True\nPositives', 'False\nPositives']
        metrics_values = [flagged, tp, fp]
        colors = ['#3498db', '#2ecc71', '#e74c3c']
        bars = ax5.bar(metrics_names, metrics_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax5.set_title('Triage Performance', fontsize=11, fontweight='bold', pad=10)
        ax5.set_ylabel('Device Count', fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y', linestyle='--')
        max_val = max(metrics_values) if metrics_values and max(metrics_values) > 0 else 1
        for bar, value in zip(bars, metrics_values):
            ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_val*0.03,
                     f'{int(value)}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax6 = fig.add_subplot(gs[1, 2])
        if len(malfunctioning_indices) > 0:
            normal_metrics = [
                trust_variance[normal_indices].mean(),
                abs(coordination_scores[normal_indices].mean()),
                abs(trust_drop[normal_indices].mean()),
                malfunction_likelihood[normal_indices].mean()
            ]
            malf_metrics = [
                trust_variance[malfunctioning_indices].mean(),
                abs(coordination_scores[malfunctioning_indices].mean()),
                abs(trust_drop[malfunctioning_indices].mean()),
                malfunction_likelihood[malfunctioning_indices].mean()
            ]
            metric_labels = ['Variance', 'Coordination', 'Trust Drop', 'Likelihood']
            x = np.arange(len(metric_labels))
            width = 0.35
            ax6.bar(x - width/2, normal_metrics, width, label='Normal', color='#2ecc71', alpha=0.8, edgecolor='darkgreen', linewidth=1.2)
            ax6.bar(x + width/2, malf_metrics, width, label='Malfunctioning', color='#e67e22', alpha=0.8, edgecolor='darkorange', linewidth=1.2)
            ax6.set_ylabel('Metric Value', fontsize=10)
            ax6.set_title('Average Metrics Comparison', fontsize=11, fontweight='bold', pad=10)
            ax6.set_xticks(x)
            ax6.set_xticklabels(metric_labels, fontsize=9)
            ax6.legend(fontsize=9, framealpha=0.9)
            ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax6.set_ylim(bottom=0)
        else:
            mean_trust = np.mean(device_trust, axis=1)
            q10 = np.percentile(device_trust, 10, axis=1)
            q90 = np.percentile(device_trust, 90, axis=1)
            time_steps = np.arange(device_trust.shape[0])
            ax6.fill_between(time_steps, q10, q90, color='steelblue', alpha=0.2, label='10–90% device band')
            ax6.plot(time_steps, mean_trust, color='steelblue', linewidth=2, label='Mean device trust')
            for index, event in enumerate(self.failure_events):
                step = event['step']
                if 0 <= step < device_trust.shape[0]:
                    ax6.axvline(
                        step,
                        color='red',
                        linestyle=':',
                        linewidth=1,
                        alpha=0.65,
                        label='Scheduled failure' if index == 0 else None,
                    )
            ax6.set_title('Infrastructure Event Response (all devices)', fontsize=11, fontweight='bold', pad=10)
            ax6.set_xlabel('Time Step', fontsize=9)
            ax6.set_ylabel('Device Trust', fontsize=9)
            ax6.legend(fontsize=8, framealpha=0.9)
            ax6.grid(True, alpha=0.3, axis='y', linestyle='--')

        fig = plt.gcf()
        fig.set_size_inches(21, 13.5)
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.1, top=0.95, wspace=0.3, hspace=0.4)
        plt.savefig(f"{output_dir}/malfunction_triage_panel.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved malfunction triage panel to {output_dir}/malfunction_triage_panel.png")
    
    def save_results(self):
        """Save simulation results to files"""
        output_dir = f"results/{self.scenario_name}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Get version tag from environment (same as S1, S3, S4)
        version_tag = os.environ.get('SIM_VERSION') or os.environ.get('FIG_VERSION')
        seed = self.seed if self.seed is not None else 0
        
        version_output_dir = None
        if version_tag:
            version_output_dir = f"{output_dir}/{version_tag}"
            os.makedirs(version_output_dir, exist_ok=True)
            # Also create main folder for compatibility
            main_output_dir = output_dir
        else:
            main_output_dir = output_dir
        save_shared_outputs = os.environ.get('SAVE_SHARED_OUTPUTS', '1') == '1'

        # Save one representative seed's shared outputs; keep each seed JSON unique.
        if save_shared_outputs:
            data_output_dir = version_output_dir or output_dir
            pd.DataFrame(self.results['device_trust']).to_csv(
                f"{data_output_dir}/device_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['mec_trust']).to_csv(
                f"{data_output_dir}/mec_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['cloud_trust']).to_csv(
                f"{data_output_dir}/cloud_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['radio_trust']).to_csv(
                f"{data_output_dir}/radio_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['wan_trust']).to_csv(
                f"{data_output_dir}/wan_trust_evolution.csv", index=False
            )

        if save_shared_outputs:
            # Keep legacy root CSVs available to existing analysis scripts.
            pd.DataFrame(self.results['device_trust']).to_csv(
                f"{output_dir}/device_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['mec_trust']).to_csv(
                f"{output_dir}/mec_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['cloud_trust']).to_csv(
                f"{output_dir}/cloud_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['radio_trust']).to_csv(
                f"{output_dir}/radio_trust_evolution.csv", index=False
            )
            pd.DataFrame(self.results['wan_trust']).to_csv(
                f"{output_dir}/wan_trust_evolution.csv", index=False
            )

        # Save service quality data with device class labels
        device_class = []
        malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        normal_indices = getattr(self, 'normal_indices', np.setdiff1d(np.arange(self.num_devices), malfunctioning_indices) if len(malfunctioning_indices) > 0 else np.arange(self.num_devices))
        
        for i in range(self.num_devices):
            if i in malfunctioning_indices:
                device_class.append('malfunctioning')
            elif i in normal_indices:
                device_class.append('normal')
            else:
                device_class.append('unknown')
        
        service_quality_df = pd.DataFrame(self.service_quality_data)
        service_quality_df['device_class'] = device_class
        service_quality_file = f"{version_output_dir}/service_quality_metrics.csv" if version_output_dir else f"{output_dir}/service_quality_metrics.csv"
        if save_shared_outputs:
            service_quality_df.to_csv(service_quality_file, index=False)

        # Save infrastructure trust matrix (combined radio, mec, cloud, wan trust)
        if save_shared_outputs:
            infra_trust_parts = []
            for layer in ['radio_trust', 'mec_trust', 'cloud_trust', 'wan_trust']:
                if layer in self.results and self.results[layer] is not None:
                    infra_trust_parts.append(pd.DataFrame(self.results[layer]))
            if infra_trust_parts:
                infra_trust_matrix = pd.concat(infra_trust_parts, axis=1)
                matrix_file = f"{version_output_dir}/infrastructure_trust_matrix.csv" if version_output_dir else f"{output_dir}/infrastructure_trust_matrix.csv"
                infra_trust_matrix.to_csv(matrix_file, index=False)

        # Compute vertical-only metrics: device-level trust drop % and time-to-recovery
        device_mean_series = np.mean(self.results['device_trust'], axis=1) if self.results['device_trust'] is not None else np.array([])
        vertical_trust_drop_pct = 0.0
        recovery_time_steps = 0.0
        if device_mean_series.size > 0:
            baseline = float(device_mean_series[0])
            min_mean = float(np.min(device_mean_series))
            vertical_trust_drop_pct = float(max(0.0, (baseline - min_mean) / baseline)) if baseline > 0 else 0.0
            # Recovery threshold at 95% of baseline
            threshold = 0.95 * baseline
            last_failure_step = max([e.get('step', self.evidence_defaults.get('interaction','time_step')) for e in self.failure_events], default=0)
            rec_idx = None
            for t in range(int(last_failure_step), len(device_mean_series)):
                if device_mean_series[t] >= threshold:
                    rec_idx = t
                    break
            if rec_idx is not None:
                recovery_time_steps = float(max(0, rec_idx - int(last_failure_step)))
            else:
                recovery_time_steps = float(max(0, len(device_mean_series) - int(last_failure_step)))

        # Save summary statistics
        summary = {
            'scenario': self.scenario_name,
            'num_devices': self.num_devices,
            'num_time_steps': self.num_time_steps,
            'num_mec_servers': self.num_mec_servers,
            'num_cloud_servers': self.num_cloud_servers,
            'num_radio_nodes': self.num_radio_nodes,
            'num_wan_nodes': self.num_wan_nodes,
            'final_avg_device_trust': np.mean(self.results['device_trust'][-1]),
            'latency_correlation': np.corrcoef(self.service_quality_data['latency'], 
                                             self.results['device_trust'][-1])[0,1],
            'availability_correlation': np.corrcoef(self.service_quality_data['availability'], 
                                                   self.results['device_trust'][-1])[0,1],
            'throughput_correlation': np.corrcoef(self.service_quality_data['throughput'], 
                                                self.results['device_trust'][-1])[0,1],
            'vertical_trust_drop_pct': vertical_trust_drop_pct,
            'recovery_time_steps': recovery_time_steps,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add per-class metrics if available
        if hasattr(self, 'malfunctioning_indices'):
            malfunctioning_indices = self.malfunctioning_indices
            normal_indices = getattr(self, 'normal_indices', np.setdiff1d(np.arange(self.num_devices), malfunctioning_indices) if len(malfunctioning_indices) > 0 else np.arange(self.num_devices))
            final_trust = self.results['device_trust'][-1]
            
            summary['num_malfunctioning'] = len(malfunctioning_indices)
            summary['avg_trust_normal'] = float(np.mean(final_trust[normal_indices])) if len(normal_indices) > 0 else 0.0
            summary['avg_trust_malfunctioning'] = float(np.mean(final_trust[malfunctioning_indices])) if len(malfunctioning_indices) > 0 else 0.0
            summary['avg_latency_normal'] = float(np.mean(self.service_quality_data['latency'][normal_indices])) if len(normal_indices) > 0 else 0.0
            summary['avg_latency_malfunctioning'] = float(np.mean(self.service_quality_data['latency'][malfunctioning_indices])) if len(malfunctioning_indices) > 0 else 0.0
            summary['avg_availability_normal'] = float(np.mean(self.service_quality_data['availability'][normal_indices])) if len(normal_indices) > 0 else 0.0
            summary['avg_availability_malfunctioning'] = float(np.mean(self.service_quality_data['availability'][malfunctioning_indices])) if len(malfunctioning_indices) > 0 else 0.0
            summary['avg_throughput_normal'] = float(np.mean(self.service_quality_data['throughput'][normal_indices])) if len(normal_indices) > 0 else 0.0
            summary['avg_throughput_malfunctioning'] = float(np.mean(self.service_quality_data['throughput'][malfunctioning_indices])) if len(malfunctioning_indices) > 0 else 0.0
        
        summary_file = f"{version_output_dir}/simulation_summary.csv" if version_output_dir else f"{output_dir}/simulation_summary.csv"
        if save_shared_outputs:
            pd.DataFrame([summary]).to_csv(summary_file, index=False)
        
        # Save seed-specific JSON file (like S1, S3, S4)
        if version_tag:
            seed_json_file = f"{version_output_dir}/seed-{seed}.json"
            metrics_dict = {
                'scenario': self.scenario_name,
                'version': version_tag,
                'seed': int(seed),
                'metrics': {k: v for k, v in summary.items()
                           if isinstance(v, (int, float, bool)) or
                           (isinstance(v, (list, np.ndarray)) and len(v) == 0)},
                'timestamp': datetime.now().isoformat()
            }
            
            # Save ALL device type indices for aggregation and visualization
            if hasattr(self, 'normal_indices'):
                metrics_dict['normal_indices'] = self.normal_indices.tolist() if isinstance(self.normal_indices, np.ndarray) else list(self.normal_indices)
            if hasattr(self, 'malfunctioning_indices'):
                metrics_dict['malfunctioning_indices'] = self.malfunctioning_indices.tolist() if isinstance(self.malfunctioning_indices, np.ndarray) else list(self.malfunctioning_indices)
            # S2 has no adversaries
            if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
                metrics_dict['adversary_indices'] = self.adversary_indices.tolist() if isinstance(self.adversary_indices, np.ndarray) else list(self.adversary_indices)
            
            with open(seed_json_file, 'w', encoding='utf-8') as f:
                json.dump(metrics_dict, f, indent=2)

        # Save failure events if present
        if save_shared_outputs and len(self.failure_events) > 0:
            events_file = f"{version_output_dir}/events_failures.csv" if version_output_dir else f"{output_dir}/events_failures.csv"
            pd.DataFrame(self.failure_events).to_csv(events_file, index=False)
            events_json_file = f"{version_output_dir}/events_failures.json" if version_output_dir else f"{output_dir}/events_failures.json"
            with open(events_json_file, 'w', encoding='utf-8') as f:
                json.dump({'failures': self.failure_events}, f, indent=2)
        
        # Save device paths and failure exposure for analysis
        if version_tag:
            self._save_analysis_data(version_output_dir, seed)

        # T3.3: provenance manifest for this run (per-seed file + aggregate).
        from simulation_scenarios.evidence_scaffold import write_provenance
        from simulation_scenarios.provenance import build_extra_from_run

        out_dir_for_manifest = version_output_dir or output_dir
        seed_json_path = f"{out_dir_for_manifest}/seed-{seed}.json"
        extra = build_extra_from_run(
            config=self.config,
            device_data=getattr(self, "device_data", None),
            infrastructure_data=getattr(self, "infrastructure_data", None),
            failure_schedule=getattr(self, "failure_events", None),
            output_paths={"seed_json": seed_json_path},
        )
        write_provenance(
            self.config, self.scenario_name, seed,
            version_tag or "dev",
            out_dir_for_manifest,
            extra=extra,
        )

        logger.info(f"Results saved to {version_output_dir if version_output_dir else output_dir}")

    def _save_analysis_data(self, version_output_dir: str, seed: int):
        """Save device paths and failure exposure for post-hoc analysis."""
        # Device paths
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
                dt = self.results.get('device_trust')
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
            except Exception as exc:  # pragma: no cover
                logger.debug("factorization analysis skipped: %s", exc)
            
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
    
    def run_simulation(self):
        """Run the complete vertical-only trust simulation"""
        logger.info(f"Starting {self.scenario_name} simulation...")
        
        try:
            # Step 1: Generate synthetic data
            logger.info("Step 1: Generating synthetic data...")
            self.generate_synthetic_data()
            logger.info("✓ Synthetic data generation completed")
            
            # Step 2: Compute vertical trust
            logger.info("Step 2: Computing vertical trust...")
            self.compute_vertical_trust()
            logger.info("✓ Vertical trust computation completed")
            
            # Step 3: Generate visualizations (skip during optimization or middle seeds)
            skip_visualizations = os.environ.get('SKIP_VISUALIZATIONS', '0') == '1'
            if not skip_visualizations:
                # Only generate images for first and last seed when NUM_SEEDS > 1
                seed_index = int(os.environ.get('SEED_INDEX', '1'))
                total_seeds = int(os.environ.get('TOTAL_SEEDS', '1'))
                should_generate_images = (total_seeds == 1) or (seed_index == 1) or (seed_index == total_seeds)
                
                if should_generate_images:
                    logger.info(f"Step 3: Generating visualizations (seed {seed_index}/{total_seeds})...")
                    self.generate_visualizations()
                    logger.info("✓ Visualizations generated")
                else:
                    logger.info(f"Step 3: Skipping visualizations (seed {seed_index}/{total_seeds}, only first/last generate images)")
            else:
                logger.info("Step 3: Skipping visualizations (optimization mode)")
            
            # Step 4: Save results
            logger.info("Step 4: Saving results...")
            self.save_results()
            logger.info("✓ Results saved")
            
            logger.info(f"{self.scenario_name} simulation completed successfully!")
            
            # Print summary
            print(f"\n{'='*60}")
            print(f"S2 - VERTICAL ONLY SIMULATION SUMMARY")
            print(f"{'='*60}")
            print(f"Devices: {self.num_devices}")
            print(f"Time Steps: {self.num_time_steps}")
            print(f"Infrastructure Components: {self.num_mec_servers} MEC, {self.num_cloud_servers} Cloud, {self.num_radio_nodes} Radio, {self.num_wan_nodes} WAN")
            print(f"Final Average Device Trust: {np.mean(self.results['device_trust'][-1]):.3f}")
            print(f"Service Quality Correlations:")
            print(f"  - Latency: {np.corrcoef(self.service_quality_data['latency'], self.results['device_trust'][-1])[0,1]:.3f}")
            print(f"  - Availability: {np.corrcoef(self.service_quality_data['availability'], self.results['device_trust'][-1])[0,1]:.3f}")
            print(f"  - Throughput: {np.corrcoef(self.service_quality_data['throughput'], self.results['device_trust'][-1])[0,1]:.3f}")
            print(f"{'='*60}")
            
            return True
            
        except Exception as e:
            logger.error(f"Simulation failed: {str(e)}", exc_info=True)
            print(f"\n❌ Simulation failed with error: {str(e)}")
            print("Check the logs for more details.")
            return False

def main():
    """Main function to run S2 - Vertical Only Simulation"""
    
    # Detect mode from environment variables
    quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
    
    # Create a configuration instance
    config = SimulationConfig(quick_mode=quick_mode)
    
    # Create and run simulation
    sim = VerticalOnlySimulation(config=config)
    success = sim.run_simulation()
    
    if success:
        print("\n✅ S2 - Vertical Only Simulation completed successfully!")
    else:
        print("\n❌ S2 - Vertical Only Simulation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 