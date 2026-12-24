#!/usr/bin/env python3
"""
S4 - AdversarialSim: Adversarial Trust Simulation
This scenario tests framework robustness under various attack scenarios including
Sybil attacks, bad-mouthing, collusion, on-off attacks, and selective targeting.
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
from collections import deque
from scipy.ndimage import gaussian_filter1d
from scipy import stats
from typing import Optional, Dict, Any

# Set up paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import configuration and utilities
from config import SimulationConfig

# Import trust computation modules
from trust_computation.crf_horizontal_trust import HorizontalTrustComputation
from trust_computation.factor_graph_vertical_trust import VerticalTrustComputation
import numpy as np
from adversary_detection.adversary_detection import AdversaryDetection
from simulation_data.copula_data_generator import TrueCopulaDataGenerator
from simulation_scenarios.behavior_observation import BehaviorObserver

# Import extracted utility modules
from adversary_detection import AttackPatternGenerator, DefenseMechanism
from simulation_data import ServiceQualityGenerator, InfrastructureDataGenerator
from adversary_detection import DetectionPenaltyHelper, LightweightDetectionHelper
from simulation_scenarios.trust_computation_utils import TrustConvergenceHelper, TrustInterdependenceAnalyzer
from visualization import AdversarialPlotter

# Set up logging
from utils.logging_config import get_logger
logger = get_logger('AdversarialSimulation')

class AdversarialSimulation:
    """S4 - Adversarial Trust Simulation"""
    
    def __init__(self, config: SimulationConfig, seed=None):
        """Initializes the simulation with a configuration object.
        
        Args:
            config: Simulation configuration object
            seed: Random seed for reproducibility (optional)
        """
        self.config = config
        self.num_devices = self.config.num_devices
        self.num_time_steps = self.config.num_time_steps
        self.adversary_ratio = self.config.adversary_ratio
        self.scenario_name = "S4_Adversarial"
        self.seed = seed
        
        # Calculate number of adversaries
        self.num_adversaries = int(self.num_devices * self.adversary_ratio)
        
        # Attack types
        self.attack_types = ['sybil', 'bad_mouthing', 'collusion', 'on_off', 'selective']
        
        # Joint trust weights (learned from preliminary experiments: 70% horizontal, 30% vertical)
        scenario_params = self.config.get_scenario_params('S4')
        self.horizontal_weight = scenario_params.get('horizontal_weight', self.config.deployment_params.get('horizontal_weight', 0.7))
        self.vertical_weight = scenario_params.get('vertical_weight', self.config.deployment_params.get('vertical_weight', 0.3))
        logger.info(f"Joint trust weights: horizontal={self.horizontal_weight:.2f}, vertical={self.vertical_weight:.2f}")
        
        # Infrastructure components
        self.num_mec_servers = self.config.num_mec_servers
        self.num_cloud_servers = self.config.num_cloud_servers
        # Dynamic radio and WAN nodes from Tier 3 config
        infra_topology = self.config.model_cfg.get('infrastructure_topology', {})
        radio_cfg = infra_topology.get('radio_nodes', {})
        wan_cfg = infra_topology.get('wan_nodes', {})
        radio_divisor = radio_cfg.get('divisor', 20)
        radio_min = radio_cfg.get('minimum', 5)
        wan_divisor = wan_cfg.get('divisor', 50)
        wan_min = wan_cfg.get('minimum', 2)
        self.num_radio_nodes = max(radio_min, self.num_devices // radio_divisor)
        self.num_wan_nodes = max(wan_min, self.num_devices // wan_divisor)  # Dynamic WAN nodes
        
        # Note: S4 (HybridResilience) uses temporary infrastructure stress only (not permanent failures)
        # Permanent infrastructure failures are validated in S2 (VerticalTrust)
        # Temporary stress (MEC overload, cloud latency spikes, WAN packet loss) is handled
        # by infrastructure behavior analysis (separate script generating combined_trust_qos_attack.png)
        self.failure_events = []  # Empty - no permanent failures in S4
        
        # Results storage
        self.results = {
            'trust_evolution': None,
            'horizontal_trust': None,
            'vertical_trust': None,
            'joint_trust': None,
            'attack_timeline': None,
            'defense_performance': None,
            'network_resilience': None,
            'adversary_detection': None,
            'trust_interdependence': None  # For S3-style visualizations
        }
        
        # Initialize behavior observer for behavior-based trust computation
        self.behavior_observer = BehaviorObserver(self.config, self.num_devices)

        # P21-A: Runtime-observable interaction log (ordinary peer interactions only).
        # Built from observed communication events; NEVER contains attack/ground-truth
        # metadata (no attacker/target/type/severity). Feeds the D22-compliant
        # interaction graph G for M'11-M'14.
        self.interaction_events: list = []
        
        mode_str = "QUICK MODE" if self.config.quick_mode else "FULL MODE"
        logger.info(f"Initialized {self.scenario_name} simulation with {self.num_devices} devices, {self.num_adversaries} adversaries ({mode_str})")
    
    def generate_synthetic_data(self):
        """Generate synthetic data for adversarial simulation"""
        logger.info("Generating synthetic data for adversarial simulation...")
        
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        
        # Generate device data
        self.device_data = generator.generate_device_data(self.num_devices)
        
        # Initialize malfunctioning devices (can overlap with adversaries)
        malf_config = getattr(self.config, 'malfunctioning_device_config', {})
        scenario_overrides = malf_config.get('scenario_overrides', {})
        s4_override = scenario_overrides.get('S4', {})
        malfunctioning_ratio = s4_override.get('malfunctioning_ratio', malf_config.get('malfunctioning_ratio', 0.08))
        num_malfunctioning = int(self.num_devices * malfunctioning_ratio)
        
        # Sequential assignment: normal -> pure_malfunctioning -> malicious_malfunctioning -> pure_adversary
        # First select adversaries
        self.adversary_indices = np.random.choice(self.num_devices, self.num_adversaries, replace=False)
        # Then select malfunctioning devices (can include some adversaries)
        self.malfunctioning_indices = np.random.choice(self.num_devices, num_malfunctioning, replace=False)
        # Devices that are both adversarial and malfunctioning
        self.malicious_malfunctioning_indices = np.intersect1d(self.adversary_indices, self.malfunctioning_indices)
        # Pure adversaries (malicious but not malfunctioning)
        self.pure_adversary_indices = np.setdiff1d(self.adversary_indices, self.malfunctioning_indices)
        # Pure malfunctioning (malfunctioning but not malicious)
        self.pure_malfunctioning_indices = np.setdiff1d(self.malfunctioning_indices, self.adversary_indices)
        # Normal devices (neither adversarial nor malfunctioning)
        self.normal_indices = np.setdiff1d(np.arange(self.num_devices), np.union1d(self.adversary_indices, self.malfunctioning_indices))
        
        # Now reorder indices to be sequential by type: normal -> pure_malfunctioning -> malicious_malfunctioning -> pure_adversary
        # This creates a mapping from old index to new index
        n = self.num_devices
        type_order = []
        # Normal first
        type_order.extend(sorted(self.normal_indices))
        # Pure malfunctioning
        type_order.extend(sorted(self.pure_malfunctioning_indices))
        # Malicious malfunctioning (both)
        type_order.extend(sorted(self.malicious_malfunctioning_indices))
        # Pure adversary last
        type_order.extend(sorted(self.pure_adversary_indices))
        
        # Create permutation mapping
        old_to_new = {old: new for new, old in enumerate(type_order)}
        new_to_old = type_order
        
        # Apply permutation to all index arrays
        def remap(indices):
            return np.array([old_to_new[i] for i in sorted(indices)], dtype=int)
        
        self.normal_indices = remap(self.normal_indices)
        self.pure_malfunctioning_indices = remap(self.pure_malfunctioning_indices)
        self.malicious_malfunctioning_indices = remap(self.malicious_malfunctioning_indices)
        self.pure_adversary_indices = remap(self.pure_adversary_indices)
        self.adversary_indices = remap(self.adversary_indices)
        self.malfunctioning_indices = remap(self.malfunctioning_indices)
        
        # Also need to reorder device_data, infrastructure device_paths, service_quality, etc.
        # This will be done in a _reorder_device_indices method called after this
        self._device_reorder_map = new_to_old  # new_index -> old_index for reordering data arrays
        
        # Generate infrastructure data (for vertical trust and permanent failures)
        infra_generator = InfrastructureDataGenerator(
            self.num_mec_servers, self.num_cloud_servers, 
            self.num_radio_nodes, self.num_wan_nodes
        )
        self.infrastructure_data = infra_generator.generate_infrastructure_data()
        
        # Generate attack patterns
        attack_generator = AttackPatternGenerator(self.config, self.adversary_indices, self.num_devices)
        self.attack_patterns = attack_generator.generate_attack_patterns()
        
        # Initialize defense mechanisms
        self.defense = DefenseMechanism(self.config)
        self.defense_mechanisms = self.defense.defense_mechanisms  # Keep for backward compatibility
        
        logger.info(f"Generated data for {len(self.device_data)} devices with {len(self.adversary_indices)} adversaries")
        
        # Reorder all device-indexed arrays to match sequential type ordering
        self._reorder_device_arrays()

    def _reorder_device_arrays(self):
        """Reorder all device-indexed arrays according to the sequential type ordering."""
        if not hasattr(self, '_device_reorder_map') or self._device_reorder_map is None:
            return
        
        # new_index -> old_index mapping
        reorder_map = self._device_reorder_map
        n = self.num_devices
        
        # Reorder device_data (list of dicts)
        if hasattr(self, 'device_data') and self.device_data:
            old_data = self.device_data
            self.device_data = [old_data[reorder_map[i]] for i in range(n)]
        
        # Reorder infrastructure device_paths
        if hasattr(self, 'infrastructure_data') and self.infrastructure_data:
            device_paths = self.infrastructure_data.get('device_paths', {})
            for layer in ['radio', 'mec', 'wan', 'cloud']:
                if layer in device_paths and len(device_paths[layer]) == n:
                    old_paths = device_paths[layer]
                    device_paths[layer] = np.array([old_paths[reorder_map[i]] for i in range(n)], dtype=int)
        
        # Reorder service_quality_data arrays
        if hasattr(self, 'service_quality_data') and self.service_quality_data:
            for key in ['latency', 'availability', 'throughput']:
                if key in self.service_quality_data and len(self.service_quality_data[key]) == n:
                    old_vals = self.service_quality_data[key]
                    self.service_quality_data[key] = np.array([old_vals[reorder_map[i]] for i in range(n)])
        
        # Clear the reorder map after use
        self._device_reorder_map = None

    # Removed: generate_infrastructure_data() - now using InfrastructureDataGenerator
    
    def generate_service_quality_data(self):
        """Generate service quality metrics with adversary and malfunction device degradation"""
        qos_generator = ServiceQualityGenerator(self.config, self.num_devices)
        service_quality = qos_generator.generate_base_service_quality()
        
        # Apply adversary QoS degradation
        if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
            service_quality = qos_generator.apply_adversary_qos_degradation(
                service_quality, self.adversary_indices
            )
        
        # Apply malfunctioning QoS degradation
        if hasattr(self, 'malfunctioning_indices') and len(self.malfunctioning_indices) > 0:
            service_quality = qos_generator.apply_malfunctioning_qos_degradation(
                service_quality, self.malfunctioning_indices
            )
        
        self.service_quality_data = service_quality
        logger.info(f"Generated service quality data for {self.num_devices} devices")
        return service_quality
    
    # Removed: generate_attack_patterns() - now using AttackPatternGenerator
    # Removed: generate_defense_mechanisms() - now using DefenseMechanism
    
    def simulate_adversarial_evolution(self):
        """Simulate trust evolution under adversarial conditions with joint trust"""
        logger.info("Simulating trust evolution under adversarial conditions with joint trust...")
        
        # Track simulation start time for progress reporting
        simulation_start_time = time.time()
        
        # Initialize trust computation modules
        htc = HorizontalTrustComputation()
        vtc = VerticalTrustComputation(self.config)
        
        # Prepare infrastructure data for vertical trust
        infra_data = []
        for mec in self.infrastructure_data['mec_servers']:
            infra_data.append(mec)
        for cloud in self.infrastructure_data['cloud_servers']:
            infra_data.append(cloud)
        for radio in self.infrastructure_data['radio_nodes']:
            infra_data.append(radio)
        for wan in self.infrastructure_data['wan_nodes']:
            infra_data.append(wan)
        
        vtc.initialize_graph(self.device_data, infra_data)
        
        # Horizontal trust is computed on-the-fly in update_horizontal_trust_step
        # No initialization needed - HorizontalTrustComputation computes trust directly
        
        # Initialize arrays for trust evolution
        horizontal_trust_evolution = []
        vertical_trust_evolution = []
        joint_trust_evolution = []
        attack_timeline = []
        
        # Maintain recent history for real-time detection and collusion analysis
        self.trust_history = deque(maxlen=self.defense_mechanisms.get('collusion_window', 5) + 1)
        self.real_time_flags = []  # Per-step record of flags

        # P21-A: reset observable interaction log at the start of each run
        self.interaction_events = []
        
        # Initialize trust values from config (Tier 2) - Unbiased random initialization
        trust_evol_cfg = self.config.adversarial_scenario_config['trust_evolution']
        # Use same distribution for all devices (unbiased)
        init_range = trust_evol_cfg.get('initial_trust_range', [0.4, 0.6])
        # Check if initialization policy overrides the range
        if hasattr(self.config, 'joint_trust_scenario_config'):
            init_policy = self.config.joint_trust_scenario_config.get('initialization_policy', {})
            if init_policy.get('devices') == 'unbiased_random':
                init_range = init_policy.get('initial_trust_range', init_range)
        current_horizontal_trust = np.random.uniform(init_range[0], init_range[1], self.num_devices)
        current_vertical_trust = np.random.uniform(init_range[0], init_range[1], self.num_devices)
        current_joint_trust = (self.horizontal_weight * current_horizontal_trust + 
                               self.vertical_weight * current_vertical_trust)
        
        # Generate service quality data (with adversary QoS degradation)
        self.generate_service_quality_data()
        
        # Initialize adversary detection module for real-time detection
        from adversary_detection.adversary_detection import AdversaryDetection
        self.adversary_detector = AdversaryDetection(self.config, scenario_code='S4')
        
        # Get attack period from config
        attack_start_step, attack_end_step = self.config.get_attack_period()
        
        for t in range(self.num_time_steps):
            # Note: Permanent infrastructure failures are NOT applied in S4
            # S4 focuses on temporary infrastructure stress (handled by infrastructure behavior analysis)
            # Permanent failures are validated separately in S2 (VerticalTrust)
            
            # Save previous trust to history for delta-based detection
            self.trust_history.append(current_joint_trust.copy())
            self._time_step = t
            
            # Progress reporting with time remaining estimate (at end of each step)
            elapsed = time.time() - simulation_start_time
            percentage = ((t + 1) / self.num_time_steps) * 100
            current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            if t > 0:
                # Calculate estimated time remaining
                avg_time_per_step = elapsed / (t + 1)
                remaining_steps = self.num_time_steps - (t + 1)
                estimated_remaining = avg_time_per_step * remaining_steps
                
                # Format time remaining
                if estimated_remaining < 60:
                    time_str = f"{estimated_remaining:.1f}s"
                elif estimated_remaining < 3600:
                    time_str = f"{estimated_remaining/60:.1f}m"
                else:
                    hours = int(estimated_remaining // 3600)
                    minutes = int((estimated_remaining % 3600) // 60)
                    time_str = f"{hours}h {minutes}m"
                
                logger.info(f"[{current_time}] Progress: {percentage:.1f}% ({t+1}/{self.num_time_steps}) - Time step {t+1} completed - ETA: {time_str}")
            else:
                logger.info(f"[{current_time}] Progress: {percentage:.1f}% ({t+1}/{self.num_time_steps}) - Time step {t+1} completed - Starting simulation...")
            
            # MANUSCRIPT COMPLIANCE: Update service quality data to maintain persistent poor QoS
            # "Adversaries show gradual decline" - attacks cause persistent QoS degradation
            # Update QoS for adversaries to maintain attack-induced degradation
            if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
                # Update QoS for adversaries to maintain attack-induced degradation (from Tier 2 config)
                attack_qos_cfg = self.config.adversarial_scenario_config.get('attack_qos_degradation', {})
                adv_degrad_prob = attack_qos_cfg.get('adversary_degradation_probability', 0.35)
                latency_cfg = attack_qos_cfg.get('latency_attack', {})
                availability_cfg = attack_qos_cfg.get('availability_attack', {})
                throughput_cfg = attack_qos_cfg.get('throughput_attack', {})
                
                if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
                    for adv_idx in self.adversary_indices:
                        if np.random.rand() < adv_degrad_prob:
                            attack_type = np.random.rand()
                            latency_prob = latency_cfg.get('probability', 0.4)
                            availability_prob = availability_cfg.get('probability', 0.3)
                            if attack_type < latency_prob:
                                # Latency attack (jamming)
                                latency_range = latency_cfg.get('increase_range', [10, 30])
                                max_latency = latency_cfg.get('max_latency', 200)
                                self.service_quality_data['latency'][adv_idx] += np.random.uniform(latency_range[0], latency_range[1])
                                self.service_quality_data['latency'][adv_idx] = min(max_latency, self.service_quality_data['latency'][adv_idx])
                            elif attack_type < latency_prob + availability_prob:
                                # Availability attack
                                avail_range = availability_cfg.get('degradation_range', [0.92, 0.98])
                                min_availability = availability_cfg.get('min_availability', 0.5)
                                self.service_quality_data['availability'][adv_idx] *= np.random.uniform(avail_range[0], avail_range[1])
                                self.service_quality_data['availability'][adv_idx] = max(min_availability, self.service_quality_data['availability'][adv_idx])
                            else:
                                # Throughput attack
                                throughput_range = throughput_cfg.get('degradation_range', [0.85, 0.95])
                                min_throughput = throughput_cfg.get('min_throughput', 30)
                                self.service_quality_data['throughput'][adv_idx] *= np.random.uniform(throughput_range[0], throughput_range[1])
                                self.service_quality_data['throughput'][adv_idx] = max(min_throughput, self.service_quality_data['throughput'][adv_idx])
                
                # Update QoS for malfunctioning devices (from Tier 2 config)
                malf_prob = attack_qos_cfg.get('malfunction_perturbation_probability', 0.3)
                malf_avail_cfg = attack_qos_cfg.get('malfunction_availability', {})
                malf_latency_cfg = attack_qos_cfg.get('malfunction_latency', {})
                malf_throughput_cfg = attack_qos_cfg.get('malfunction_throughput', {})
                
                if hasattr(self, 'malfunctioning_indices') and len(self.malfunctioning_indices) > 0:
                    for malf_idx in self.malfunctioning_indices:
                        if np.random.rand() < malf_prob:
                            perturbation_type = np.random.rand()
                            avail_prob = malf_avail_cfg.get('probability', 0.33)
                            latency_prob = malf_latency_cfg.get('probability', 0.33)
                            if perturbation_type < avail_prob:
                                # Availability perturbation
                                avail_range = malf_avail_cfg.get('degradation_range', [0.9, 1.0])
                                min_avail = malf_avail_cfg.get('min_availability', 0.3)
                                self.service_quality_data['availability'][malf_idx] *= np.random.uniform(avail_range[0], avail_range[1])
                                self.service_quality_data['availability'][malf_idx] = max(min_avail, self.service_quality_data['availability'][malf_idx])
                            elif perturbation_type < avail_prob + latency_prob:
                                # Latency perturbation
                                latency_range = malf_latency_cfg.get('increase_range', [10, 50])
                                max_latency = malf_latency_cfg.get('max_latency', 300)
                                self.service_quality_data['latency'][malf_idx] += np.random.uniform(latency_range[0], latency_range[1])
                                self.service_quality_data['latency'][malf_idx] = min(max_latency, self.service_quality_data['latency'][malf_idx])
                            else:
                                # Throughput perturbation
                                throughput_range = malf_throughput_cfg.get('degradation_range', [0.85, 1.0])
                                min_throughput = malf_throughput_cfg.get('min_throughput', 20)
                                self.service_quality_data['throughput'][malf_idx] *= np.random.uniform(throughput_range[0], throughput_range[1])
                                self.service_quality_data['throughput'][malf_idx] = max(min_throughput, self.service_quality_data['throughput'][malf_idx])
            
            # Apply attacks only within the specified period (for behavior generation)
            if t >= attack_start_step and t < attack_end_step:
                attack_events = self.apply_attacks(t, current_joint_trust)
                attack_timeline.append(attack_events)
            else:
                attack_events = []
                attack_timeline.append([])  # No attacks outside the window
            
            # Compute horizontal trust
            updated_horizontal = self.update_horizontal_trust_step(t, current_horizontal_trust)
            
            # Compute vertical trust (with infrastructure failures affecting QoS)
            updated_vertical = self.update_vertical_trust_step(t, current_vertical_trust, vtc)
            
            # Apply defenses to joint trust
            current_joint_trust = (self.horizontal_weight * updated_horizontal + 
                                  self.vertical_weight * updated_vertical)
            defended_joint_trust = self.defense.apply_defenses(current_joint_trust, attack_events, self.trust_history, self)
            
            # DETECTION-BASED: Apply penalties based on detection results (not labels)
            # Perform real-time detection if we have enough history
            # OPTIMIZATION: Use lightweight detection + run every N steps
            # Lightweight detection uses only fast criteria (trust_deviation, variance_anomaly, peer_isolation)
            # Skips expensive calculations (trend with polyfit, coordination, variance_signature)
            # This reduces per-call time from ~2-3 seconds to ~0.2-0.3 seconds
            # Detection frequency: from Tier 2 config (configurable via REALTIME_DETECTION_INTERVAL env var)
            realtime_cfg = self.config.detection_algorithm_config.get('realtime_detection', {})
            detection_interval = int(os.environ.get('REALTIME_DETECTION_INTERVAL', 
                                                    str(realtime_cfg.get('interval', 5))))
            min_history = realtime_cfg.get('minimum_history_length', 3)
            if len(self.trust_history) >= min_history and t % detection_interval == 0:
                detection_result = self._get_realtime_detection_result(t, current_joint_trust)
                if detection_result is not None:
                    defended_joint_trust = DetectionPenaltyHelper.apply_detection_based_penalties(
                        defended_joint_trust, 
                        detection_result.detected_indices,
                        detection_result.anomaly_scores
                    )
            
            # Update trust based on interactions
            updated_joint_trust = self.update_trust_step(t, defended_joint_trust)
            
            # Store trust evolution
            horizontal_trust_evolution.append(updated_horizontal.copy())
            vertical_trust_evolution.append(updated_vertical.copy())
            joint_trust_evolution.append(updated_joint_trust.copy())
            
            # Update for next iteration
            current_horizontal_trust = updated_horizontal
            current_vertical_trust = updated_vertical
            current_joint_trust = updated_joint_trust
        
        # Store results
        self.results['horizontal_trust'] = np.array(horizontal_trust_evolution)
        self.results['vertical_trust'] = np.array(vertical_trust_evolution)
        self.results['joint_trust'] = np.array(joint_trust_evolution)
        self.results['trust_evolution'] = self.results['joint_trust']  # Main trust evolution is joint trust
        self.results['attack_timeline'] = attack_timeline
        # P21-A: persist the D22-compliant observable interaction log (no attack metadata)
        self.results['interaction_events'] = list(getattr(self, 'interaction_events', []))
        self.results['adversary_indices'] = self.adversary_indices
        self.results['malfunctioning_indices'] = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        self.results['malicious_malfunctioning_indices'] = getattr(self, 'malicious_malfunctioning_indices', np.array([], dtype=int))
        self.results['pure_adversary_indices'] = getattr(self, 'pure_adversary_indices', np.array([], dtype=int))
        self.results['pure_malfunctioning_indices'] = getattr(self, 'pure_malfunctioning_indices', np.array([], dtype=int))
        self.results['normal_indices'] = getattr(self, 'normal_indices', np.array([], dtype=int))
        # Save real-time flags for visualization (deltaT spikes and collusion detection)
        self.results['real_time_flags'] = getattr(self, 'real_time_flags', [])
        
        # Analyze defense performance
        self.analyze_defense_performance()
        
        # Analyze network resilience
        self.analyze_network_resilience()
        
        # Analyze trust interdependence (for S3-style visualizations)
        self.analyze_trust_interdependence()
        
        # Detect adversaries using proper adversary detection module
        self.detect_adversaries_with_roc()
        
        logger.info(f"Adversarial simulation completed for {self.num_time_steps} time steps")
    
    def apply_attacks(self, time_step, current_trust):
        """
        Apply adversarial attacks at current time step.
        NOTE: This function generates attack behavior for simulation purposes.
        Trust penalties are applied separately based on detection results (not labels).
        """
        attack_events = []
        
        # NOTE: Attack generation uses device type labels for simulation purposes only.
        # Trust penalties are applied in _apply_detection_based_penalties() based on detection results.
        
        for adv_idx in self.adversary_indices:
            pattern = self.attack_patterns[adv_idx]
            
            if pattern['type'] == 'sybil':
                # Sybil attack: create multiple fake identities
                if time_step % pattern['identity_switch_interval'] == 0:
                    sybil_cfg = self.config.adversarial_scenario_config['attack_patterns']['sybil']
                    attack_events.append({
                        'attacker': adv_idx,
                        'type': 'sybil',
                        'impact': 'identity_switch',
                        'severity': 0.8
                    })
                    # NOTE: Trust reduction is now handled by detection-based penalties
                    # This attack event is logged for behavior tracking only
            
            elif pattern['type'] == 'bad_mouthing':
                # Bad-mouthing attack: spread false negative information (Tier 2)
                bad_mouth_cfg = self.config.adversarial_scenario_config['attack_patterns']['bad_mouthing']
                activation_prob = bad_mouth_cfg['activation_probability']
                reduction_factor = bad_mouth_cfg['trust_reduction_factor']
                for target in pattern['target_devices']:
                    if np.random.rand() < activation_prob:
                        attack_events.append({
                            'attacker': adv_idx,
                            'type': 'bad_mouthing',
                            'target': target,
                            'severity': pattern['false_rating_intensity']
                        })
                        # NOTE: Trust reduction is now handled by detection-based penalties
                        # This attack event is logged for behavior tracking only
            
            elif pattern['type'] == 'collusion':
                # Collusion attack: coordinate with other adversaries
                if len(pattern['colluding_partners']) > 0:
                    attack_events.append({
                        'attacker': adv_idx,
                        'type': 'collusion',
                        'partners': pattern['colluding_partners'],
                        'severity': pattern['coordination_strength']
                    })
                    # NOTE: Trust manipulation is now handled by detection-based penalties
                    # Collusion will be detected and penalized based on detection results
            
            elif pattern['type'] == 'on_off':
                # On-off attack: alternate between good and bad behavior (Tier 2)
                on_off_cfg = self.config.adversarial_scenario_config['attack_patterns']['on_off']
                cycle_length = pattern['good_behavior_duration'] + pattern['bad_behavior_duration']
                cycle_position = time_step % cycle_length
                
                if cycle_position >= pattern['good_behavior_duration']:
                    # Bad behavior phase
                    attack_events.append({
                        'attacker': adv_idx,
                        'type': 'on_off',
                        'phase': 'bad',
                        'severity': 0.7
                    })
                    # NOTE: Trust penalties are now handled by detection-based penalties
                    # This attack event is logged for behavior tracking only
                else:
                    # Good behavior phase - no boost (trust updates are behavior-based)
                    attack_events.append({
                        'attacker': adv_idx,
                        'type': 'on_off',
                        'phase': 'good',
                        'severity': 0.3
                    })
            
            elif pattern['type'] == 'selective':
                # Selective attack: target specific devices based on criteria (Tier 2)
                selective_cfg = self.config.adversarial_scenario_config['attack_patterns']['selective']
                if pattern['target_criteria'] == 'high_trust':
                    high_trust_devices = np.where(current_trust > selective_cfg['target_threshold'])[0]
                    if len(high_trust_devices) > 0 and np.random.rand() < pattern['attack_probability']:
                        target = np.random.choice(high_trust_devices)
                        attack_events.append({
                            'attacker': adv_idx,
                            'type': 'selective',
                            'target': target,
                            'severity': 0.6
                        })
                        # NOTE: Trust reduction is now handled by detection-based penalties
                        # This attack event is logged for behavior tracking only
        
        return attack_events
    
    # Removed: apply_defenses() - now using DefenseMechanism.apply_defenses()
    # Note: flags_for_step tracking moved to DefenseMechanism if needed
    
    def update_trust_step(self, time_step, current_trust):
        """Update trust for a single time step - BEHAVIOR-BASED (no device type knowledge)"""
        # Get attack period
        attack_start_step, attack_end_step = self.config.get_attack_period()
        is_before_attack = time_step < attack_start_step
        is_during_attack = attack_start_step <= time_step < attack_end_step
        
        # MANUSCRIPT COMPLIANCE: Trust evolution based on observed QoS behavior
        # Use device characteristics and QoS to determine interaction factors
        interaction_factors = np.zeros(self.num_devices)
        service_quality = getattr(self, 'service_quality_data', None)
        
        for i, device in enumerate(self.device_data):
            # Base interaction factor from device reliability (Tier 2)
            trust_evol_cfg = self.config.adversarial_scenario_config['trust_evolution']
            base_factor = device['reliability']
            
            # Adjust based on observed QoS (behavior-based)
            if service_quality is not None:
                qos_metrics = self.behavior_observer.compute_qos_metrics(i, service_quality)
                overall_qos = qos_metrics['overall_qos']
                
                # Interaction factor adjustments based on QoS (from Tier 2 config)
                interaction_adj = trust_evol_cfg.get('interaction_factor_adjustments', {})
                poor_threshold = interaction_adj.get('poor_qos_threshold', 0.60)
                poor_factor = interaction_adj.get('poor_qos_factor', 0.75)
                moderate_threshold = interaction_adj.get('moderate_qos_threshold', 0.65)
                moderate_factor = interaction_adj.get('moderate_qos_factor', 0.85)
                excellent_threshold = interaction_adj.get('excellent_qos_threshold', 0.75)
                excellent_factor = interaction_adj.get('excellent_qos_factor', 1.10)
                good_threshold = interaction_adj.get('good_qos_threshold', 0.70)
                good_factor = interaction_adj.get('good_qos_factor', 1.05)
                
                if overall_qos < poor_threshold:
                    base_factor *= poor_factor
                elif overall_qos < moderate_threshold:
                    base_factor *= moderate_factor
                elif overall_qos > excellent_threshold:
                    base_factor *= excellent_factor
                elif overall_qos > good_threshold:
                    base_factor *= good_factor
            
            # Add small realistic variation
            variation = np.random.normal(0, trust_evol_cfg['interaction_variation_std'])
            interaction_factors[i] = np.clip(base_factor + variation, *trust_evol_cfg['interaction_factor_range'])
        
        updated_trust = current_trust * interaction_factors
        
        # BEHAVIOR-BASED: Apply trust recovery based on observed behavior (not device type)
        trust_evol_cfg = self.config.adversarial_scenario_config['trust_evolution']
        
        # Check if device shows good behavior (high trust, good QoS)
        for i in range(self.num_devices):
            # Recovery rate multipliers based on QoS (from Tier 2 config)
            recovery_mult = trust_evol_cfg.get('recovery_multipliers', {})
            malf_mult = recovery_mult.get('malfunctioning_behavior', 0.5)
            poor_qos_threshold = recovery_mult.get('poor_qos_threshold', 0.65)
            poor_qos_mult = recovery_mult.get('poor_qos_multiplier', 0.5)
            normal_mult = recovery_mult.get('normal_recovery_multiplier', 1.0)
            
            recovery_rate_multiplier = normal_mult  # Default: normal recovery
            
            # Recovery applies to devices with low trust (observed behavior, not label)
            if updated_trust[i] < trust_evol_cfg['recovery_threshold']:
                if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
                    qos_metrics = self.behavior_observer.compute_qos_metrics(i, self.service_quality_data)
                    overall_qos = qos_metrics['overall_qos']
                    
                    if self.behavior_observer.is_malfunctioning_behavior(i, self.service_quality_data):
                        recovery_rate_multiplier = malf_mult
                    elif overall_qos < poor_qos_threshold:
                        recovery_rate_multiplier = poor_qos_mult
                    else:
                        recovery_rate_multiplier = normal_mult
                else:
                    recovery_rate_multiplier = normal_mult
            
                if self.defense_mechanisms['recovery_mechanism']:
                    updated_trust[i] += trust_evol_cfg['recovery_rate'] * recovery_rate_multiplier
        
        # BEHAVIOR-BASED: Trust degradation based on observed malfunctioning behavior (poor QoS)
        # Not based on device type labels
        if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
            for i in range(self.num_devices):
                if self.behavior_observer.is_malfunctioning_behavior(i, self.service_quality_data):
                    # Device shows malfunctioning behavior - apply degradation
                    malf_config = getattr(self.config, 'malfunctioning_device_config', {})
                    malf_modes = malf_config.get('malfunction_modes', {})
                    dropout_cfg = malf_modes.get('dropout', {})
                    
                    if np.random.rand() < dropout_cfg.get('probability', 0.3):
                        severity = np.random.uniform(*dropout_cfg.get('severity_range', (0.1, 0.4)))
                        # Degradation based on observed behavior severity
                        updated_trust[i] *= (1 - severity * 0.3)
        
        return np.clip(updated_trust, 0, 1)
    
    def _get_realtime_detection_result(self, time_step, current_trust):
        """
        Get real-time detection result for penalty application.
        OPTIMIZED: Uses lightweight detection with only essential criteria to reduce computation time.
        Can be disabled via S4_USE_LIGHTWEIGHT_DETECTION environment variable.
        
        Args:
            time_step: Current time step
            current_trust: Current trust values
            
        Returns:
            DetectionResult or None if not enough data
        """
        if not hasattr(self, 'adversary_detector') or len(self.trust_history) < 3:
            return None
        
        # Check if lightweight detection is enabled (from Tier 2 config)
        realtime_cfg = self.config.detection_algorithm_config.get('realtime_detection', {})
        use_lightweight_default = realtime_cfg.get('use_lightweight', True)
        use_lightweight = os.environ.get('S4_USE_LIGHTWEIGHT_DETECTION', 
                                         '1' if use_lightweight_default else '0') == '1'
        
        try:
            # Build trust history matrix for detection
            trust_matrix = np.array(list(self.trust_history) + [current_trust])
            
            if use_lightweight:
                # OPTIMIZATION: Use lightweight real-time detection
                # Skip expensive calculations (trend with polyfit, coordination, variance_signature)
                # Use only fast criteria: trust_deviation, variance_anomaly, peer_isolation
                # This reduces computation time from ~2-3 seconds to ~0.2-0.3 seconds per call
                
                # Calculate lightweight criteria directly (skip expensive ones)
                num_devices = trust_matrix.shape[1]
                criteria_scores = {}
                
                # 1. Trust Deviation (fast)
                final_trust = trust_matrix[-1]
                trust_mean, trust_std = np.mean(final_trust), np.std(final_trust)
                deviation_threshold = trust_mean - 2 * trust_std
                criteria_scores['trust_deviation'] = LightweightDetectionHelper.sigmoid_normalize_lightweight(
                    final_trust, deviation_threshold, trust_std, invert=True
                )
                
                # 2. Variance Anomaly (fast) - from Tier 2 config
                lightweight_cfg = self.config.detection_algorithm_config.get('lightweight_detection', {})
                variance_mult = lightweight_cfg.get('variance_threshold_multiplier', 1.5)
                trust_variance = np.var(trust_matrix, axis=0)
                var_mean, var_std = np.mean(trust_variance), np.std(trust_variance)
                variance_threshold = var_mean + variance_mult * var_std
                criteria_scores['variance_anomaly'] = LightweightDetectionHelper.sigmoid_normalize_lightweight(
                    trust_variance, variance_threshold, var_std
                )
                
                # 3. Peer Isolation (medium speed, but essential)
                isolation_scores = LightweightDetectionHelper.calculate_lightweight_isolation(final_trust)
                isolation_mean, isolation_std = np.mean(isolation_scores), np.std(isolation_scores)
                criteria_scores['peer_isolation'] = LightweightDetectionHelper.sigmoid_normalize_lightweight(
                    isolation_scores, isolation_mean + isolation_std, isolation_std
                )
                
                # Compute anomaly scores with reduced weights (from Tier 2 config)
                lightweight_weights = lightweight_cfg.get('weights', {})
                weights = {
                    'trust_deviation': lightweight_weights.get('trust_deviation', 0.40),
                    'variance_anomaly': lightweight_weights.get('variance_anomaly', 0.35),
                    'peer_isolation': lightweight_weights.get('peer_isolation', 0.25)
                }
                anomaly_scores = np.zeros(num_devices)
                for criterion, score in criteria_scores.items():
                    if criterion in weights:
                        anomaly_scores += weights[criterion] * score
                
                # Use adaptive threshold (from Tier 2 config)
                sensitivity_k = lightweight_cfg.get('sensitivity_factor', 1.5)
                stability_eps = lightweight_cfg.get('stability_epsilon', 1e-6)
                mean_score = np.mean(anomaly_scores)
                std_score = np.std(anomaly_scores)
                stability = 1.0 - min(1.0, std_score / (mean_score + stability_eps))
                detection_threshold = mean_score + sensitivity_k * std_score * (1 - stability)
                
                detected_indices = np.where(anomaly_scores > detection_threshold)[0]
                detection_rate = len(detected_indices) / num_devices
                
                # Create lightweight DetectionResult
                from adversary_detection.adversary_detection import DetectionResult
                detection_result = DetectionResult(
                    detected_indices=detected_indices,
                    anomaly_scores=anomaly_scores,
                    criteria_scores=criteria_scores,
                    detection_threshold=detection_threshold,
                    detection_rate=detection_rate,
                    performance_metrics=None,
                    roc_curves=None
                )
                
                return detection_result
            else:
                # Use full detection with all criteria (slower but more accurate)
                # This is the original implementation with all 7+ criteria
                detection_result = self.adversary_detector.detect_adversaries(
                    trust_evolution=trust_matrix,
                    horizontal_trust=None,  # Not needed for S4 real-time
                    vertical_trust=None,
                    ground_truth=None,  # No ground truth in real-time (correct parameter name)
                    # D22: pass the runtime-observable interaction log accumulated so far
                    interaction_events=getattr(self, 'interaction_events', None)
                )
                return detection_result
        except Exception as e:
            logger.warning(f"Real-time detection failed at step {time_step}: {e}")
            return None
    
    # Removed: _sigmoid_normalize_lightweight() - now using LightweightDetectionHelper.sigmoid_normalize_lightweight()
    # Removed: _calculate_lightweight_isolation() - now using LightweightDetectionHelper.calculate_lightweight_isolation()
    # Removed: _apply_detection_based_penalties() - now using DetectionPenaltyHelper.apply_detection_based_penalties()
    # Removed: _compute_penalty_from_anomaly() - now using DetectionPenaltyHelper.compute_penalty_from_anomaly()
    
    def update_horizontal_trust_step(self, time_step, previous_trust):
        """Update horizontal trust for a single time step - BEHAVIOR-BASED (no device type knowledge)"""
        current_trust = previous_trust.copy()
        
        # Trust evolution parameters (from Tier 2 config)
        trust_evol_cfg = self.config.adversarial_scenario_config['trust_evolution']
        TRUST_UPDATE_MAGNITUDE = trust_evol_cfg.get('trust_update_magnitude', 0.01)
        INTERACTION_FREQUENCY = trust_evol_cfg.get('interaction_frequency', 0.3)
        
        # QoS-based convergence parameters
        qos_conv = trust_evol_cfg.get('qos_convergence', {})
        qos_boost = trust_evol_cfg.get('qos_boost', {})
        qos_degrad = trust_evol_cfg.get('qos_degradation', {})
        
        # BEHAVIOR-BASED: Device reinforcement based on observed behavior (not device type)
        # STRENGTHENED: More aggressive positive reinforcement for good QoS devices
        if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
            for device_id in range(self.num_devices):
                qos_metrics = self.behavior_observer.compute_qos_metrics(device_id, self.service_quality_data)
                overall_qos = qos_metrics['overall_qos']
                
                # QoS-based trust boost (from Tier 2 config)
                excellent_cfg = qos_boost.get('excellent_qos_threshold', 0.75)
                excellent_target = qos_boost.get('excellent_target', 0.8)
                excellent_prob = qos_boost.get('excellent_probability', 0.90)
                excellent_factor = qos_boost.get('excellent_boost_factor', 0.030)
                
                good_cfg = qos_boost.get('good_qos_threshold', 0.70)
                good_target = qos_boost.get('good_target', 0.7)
                good_prob = qos_boost.get('good_probability', 0.80)
                good_factor = qos_boost.get('good_boost_factor', 0.025)
                
                fair_cfg = qos_boost.get('fair_qos_threshold', 0.65)
                fair_target = qos_boost.get('fair_target', 0.65)
                fair_prob = qos_boost.get('fair_probability', 0.70)
                fair_factor = qos_boost.get('fair_boost_factor', 0.020)
                
                moderate_fair_target = qos_boost.get('moderate_fair_target', 0.6)
                moderate_fair_prob = qos_boost.get('moderate_fair_probability', 0.5)
                moderate_fair_factor = qos_boost.get('moderate_fair_boost_factor', 0.012)
                
                legacy_prob = qos_boost.get('legacy_fallback_probability', 0.3)
                legacy_factor = qos_boost.get('legacy_fallback_boost_factor', 0.005)
                
                if overall_qos > excellent_cfg and current_trust[device_id] < excellent_target:
                    if np.random.rand() < excellent_prob:
                        boost = excellent_factor * (excellent_target - current_trust[device_id])
                        current_trust[device_id] += boost
                elif overall_qos > good_cfg and current_trust[device_id] < good_target:
                    if np.random.rand() < good_prob:
                        boost = good_factor * (good_target - current_trust[device_id])
                        current_trust[device_id] += boost
                elif overall_qos > fair_cfg and current_trust[device_id] < fair_target:
                    if np.random.rand() < fair_prob:
                        boost = fair_factor * (fair_target - current_trust[device_id])
                        current_trust[device_id] += boost
                elif overall_qos > fair_cfg and current_trust[device_id] < moderate_fair_target:
                    if np.random.rand() < moderate_fair_prob:
                        boost = moderate_fair_factor * (moderate_fair_target - current_trust[device_id])
                        current_trust[device_id] += boost
                elif current_trust[device_id] > 0.5:  # Legacy: fallback for devices without QoS data
                    if np.random.rand() < legacy_prob:
                        boost = legacy_factor * (1.0 - current_trust[device_id])
                        current_trust[device_id] += boost
        
        # BEHAVIOR-BASED: Trust degradation based on observed malfunctioning behavior (poor QoS)
        if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
            for device_id in range(self.num_devices):
                qos_metrics = self.behavior_observer.compute_qos_metrics(device_id, self.service_quality_data)
                overall_qos = qos_metrics['overall_qos']
                
                # QoS-based trust degradation (from Tier 2 config)
                very_poor_threshold = qos_degrad.get('very_poor_qos_threshold', 0.50)
                very_poor_prob = qos_degrad.get('very_poor_probability', 0.4)
                very_poor_range = qos_degrad.get('very_poor_degradation_range', [0.003, 0.008])
                
                poor_threshold = qos_degrad.get('poor_qos_threshold', 0.65)
                poor_prob = qos_degrad.get('poor_probability', 0.3)
                poor_range = qos_degrad.get('poor_degradation_range', [0.002, 0.005])
                
                if overall_qos < very_poor_threshold:
                    if np.random.rand() < very_poor_prob:
                        degradation = np.random.uniform(very_poor_range[0], very_poor_range[1])
                        current_trust[device_id] -= degradation
                elif overall_qos < poor_threshold:
                    if np.random.rand() < poor_prob:
                        degradation = np.random.uniform(poor_range[0], poor_range[1])
                        current_trust[device_id] -= degradation
        
                # QoS-based trust convergence (from Tier 2 config)
                normal_threshold = qos_conv.get('normal_qos_threshold', 0.70)
                normal_range = qos_conv.get('normal_target_range', [0.6, 0.8])
                normal_center = qos_conv.get('normal_target_center', 0.7)
                normal_factor = qos_conv.get('normal_convergence_factor', 0.150)
                normal_above_factor = qos_conv.get('normal_above_target_factor', 0.003)
                normal_within_factor = qos_conv.get('normal_within_range_factor', 0.015)
                normal_tolerance = qos_conv.get('normal_within_range_tolerance', 0.05)
                
                moderate_threshold = qos_conv.get('moderate_qos_threshold', 0.65)
                moderate_target = qos_conv.get('moderate_target', 0.6)
                moderate_factor = qos_conv.get('moderate_convergence_factor', 0.080)
                
                fair_threshold = qos_conv.get('fair_qos_threshold', 0.60)
                fair_target = qos_conv.get('fair_target', 0.55)
                fair_factor = qos_conv.get('fair_convergence_factor', 0.015)
                
                adv_threshold = qos_conv.get('adversary_qos_threshold', 0.65)
                adv_max_trust = qos_conv.get('adversary_max_trust', 0.4)
                adv_multiplier = qos_conv.get('adversary_qos_multiplier', 1.2)
                adv_factor = qos_conv.get('adversary_convergence_factor', 0.020)
                adv_cont_threshold = qos_conv.get('adversary_continuous_degradation_threshold', 0.3)
                adv_cont_factor = qos_conv.get('adversary_continuous_degradation_factor', 0.015)
                
                # Normal device convergence
                if overall_qos > normal_threshold:
                    if current_trust[device_id] < normal_range[0]:
                        convergence_factor = normal_factor * (normal_range[0] - current_trust[device_id])
                        current_trust[device_id] += convergence_factor
                    elif current_trust[device_id] > normal_range[1]:
                        convergence_factor = normal_above_factor * (current_trust[device_id] - normal_range[1])
                        current_trust[device_id] -= convergence_factor
                    else:
                        if abs(current_trust[device_id] - normal_center) > normal_tolerance:
                            convergence_factor = normal_within_factor * np.sign(normal_center - current_trust[device_id])
                            current_trust[device_id] += convergence_factor
                elif overall_qos > moderate_threshold:
                    if current_trust[device_id] < moderate_target:
                        convergence_factor = moderate_factor * (moderate_target - current_trust[device_id])
                        current_trust[device_id] += convergence_factor
                elif overall_qos > fair_threshold:
                    if current_trust[device_id] < fair_target:
                        convergence_factor = fair_factor * (fair_target - current_trust[device_id])
                        current_trust[device_id] += convergence_factor
                
                # Adversary capping
                if overall_qos < adv_threshold:
                    max_trust_for_adv = min(overall_qos * adv_multiplier, adv_max_trust)
                    if current_trust[device_id] > max_trust_for_adv:
                        convergence_factor = adv_factor * (current_trust[device_id] - max_trust_for_adv)
                        current_trust[device_id] -= convergence_factor
                    if current_trust[device_id] > adv_max_trust:
                        current_trust[device_id] = adv_max_trust
                    if current_trust[device_id] > adv_cont_threshold:
                        convergence_factor = adv_cont_factor * (current_trust[device_id] - adv_cont_threshold)
                        current_trust[device_id] -= convergence_factor
        
        # Peer interactions
        # P21-A: these are ORDINARY observed peer-communication events. We persist
        # them as a runtime-observable interaction log (source/target only). This is
        # NOT an attack log: device_a/device_b are symmetric peers (no initiator
        # distinction), and no attack metadata is ever recorded. Weight is the
        # interaction count (1 per event); it must NOT be derived from trust-update
        # magnitude, which would risk leaking internal trust quantities.
        step_interactions = []
        num_interactions = np.random.poisson(self.num_devices * INTERACTION_FREQUENCY)
        for _ in range(num_interactions):
            device_a = np.random.randint(0, self.num_devices)
            device_b = np.random.randint(0, self.num_devices)
            if device_a != device_b:
                trust_diff = current_trust[device_a] - current_trust[device_b]
                update = TRUST_UPDATE_MAGNITUDE * np.sign(trust_diff)
                current_trust[device_a] += update
                current_trust[device_b] -= update
                step_interactions.append({
                    "time": int(time_step),
                    "src": int(device_a),
                    "dst": int(device_b),
                })
        if not hasattr(self, 'interaction_events'):
            self.interaction_events = []
        self.interaction_events.extend(step_interactions)

        return np.clip(current_trust, 0, 1)
    
    def update_vertical_trust_step(self, time_step, previous_trust, vtc):
        """Update vertical trust for a single time step (with infrastructure failures)"""
        current_trust = previous_trust.copy()
        
        # STRENGTHENED: Use actual QoS from service_quality_data if available
        if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
            # Compute actual QoS for each device
            quality_factors = np.zeros(self.num_devices)
            for i in range(self.num_devices):
                qos_metrics = self.behavior_observer.compute_qos_metrics(i, self.service_quality_data)
                quality_factors[i] = qos_metrics['overall_qos']
        else:
            # Fallback to random QoS
            quality_factors = np.random.uniform(0.7, 1.0, self.num_devices)
        
        # Infrastructure failure impact (affects QoS)
        # Note: S4 does not use permanent infrastructure failures (validated separately in S2)
        # Temporary infrastructure stress is handled by infrastructure behavior analysis
        failure_impact = np.ones(self.num_devices)  # No permanent failures in S4
        
        # Combine QoS and failure impacts
        quality_factor = quality_factors * failure_impact
        
        # STRENGTHENED: More aggressive trust update based on QoS
        # Update vertical trust based on QoS (stronger influence)
        current_trust = current_trust * 0.82 + quality_factor * 0.18  # STRENGTHENED: 0.85/0.15 → 0.82/0.18
        
        # STRENGTHENED: Apply convergence logic for normal and adversary devices
        if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
            for i in range(self.num_devices):
                qos_metrics = self.behavior_observer.compute_qos_metrics(i, self.service_quality_data)
                overall_qos = qos_metrics['overall_qos']
                
                # Normal devices with good QoS converge to 0.6-0.8
                if overall_qos > 0.75:
                    target_trust_range = (0.6, 0.8)
                    if current_trust[i] < target_trust_range[0]:
                        # ROUND 5: Even more aggressive growth (match horizontal trust)
                        convergence_factor = 0.060 * (target_trust_range[0] - current_trust[i])  # ROUND 6: 0.050 → 0.060 (publication-ready)
                        current_trust[i] += convergence_factor
                    elif current_trust[i] > target_trust_range[1]:
                        convergence_factor = 0.003 * (current_trust[i] - target_trust_range[1])
                        current_trust[i] -= convergence_factor
                    else:
                        # Within target range - ROUND 4: Boost toward center (0.7)
                        target_center = 0.7
                        if abs(current_trust[i] - target_center) > 0.05:
                            convergence_factor = 0.015 * np.sign(target_center - current_trust[i])  # ROUND 4: 0.012 → 0.015
                            current_trust[i] += convergence_factor
                elif overall_qos > 0.70:  # Moderate QoS - boost toward 0.6
                    if current_trust[i] < 0.6:
                        convergence_factor = 0.020 * (0.6 - current_trust[i])  # STRENGTHENED: 0.015 → 0.020
                        current_trust[i] += convergence_factor
                elif overall_qos > 0.65:  # Fair QoS - boost toward 0.55
                    if current_trust[i] < 0.55:
                        convergence_factor = 0.015 * (0.55 - current_trust[i])
                        current_trust[i] += convergence_factor
                
                # FIXED: Adversaries with poor QoS capped at QoS * 1.2, max 0.5 (reduced from 0.6)
                if overall_qos < 0.65:
                    max_trust_for_adv = min(overall_qos * 1.2, 0.5)  # FIXED: Reduced cap from 0.6 to 0.5
                    if current_trust[i] > max_trust_for_adv:
                        convergence_factor = 0.010 * (current_trust[i] - max_trust_for_adv)  # FIXED: Increased from 0.005 to 0.010 (2x stronger)
                        current_trust[i] -= convergence_factor
                    # FIXED: Hard cap at 0.5 (reduced from 0.6)
                    if current_trust[i] > 0.5:
                        current_trust[i] = 0.5
                    # FIXED: Also push down if trust is above 0.4 (more aggressive)
                    if current_trust[i] > 0.4:
                        convergence_factor = 0.008 * (current_trust[i] - 0.4)
                        current_trust[i] -= convergence_factor
        
        # Infrastructure stress (temporary) - already handled in S4's temporary stress
        # This is for permanent failures only
        
        return np.clip(current_trust, 0, 1)
    
    def _apply_failure_once(self, layer: str, idx: int, time_step: int) -> None:
        """Degrade one infrastructure component at a scheduled time and log the event."""
        if not hasattr(self, 'infrastructure_data') or self.infrastructure_data is None:
            logger.warning(f"Cannot apply failure: infrastructure_data not initialized")
            return
        
        applied_labels = []
        if layer == 'MEC' and idx < len(self.infrastructure_data['mec_servers']):
            mec = self.infrastructure_data['mec_servers'][idx]
            mec['cpu_utilization'] = min(0.99, mec.get('cpu_utilization', 0.9) + 0.2)
            mec['success_rate'] = max(0.05, mec.get('success_rate', 0.9) - 0.6)
            mec['trust_level'] = max(0.05, mec.get('trust_level', 0.6) * 0.4)
            mec['proc_latency'] = min(200, mec.get('proc_latency', 30) * 3)
            label = f"MEC-{idx+1}"
            self.failure_events.append({'layer': 'MEC', 'id': label, 'step': time_step})
            applied_labels.append(label)
        elif layer == 'Cloud' and idx < len(self.infrastructure_data['cloud_servers']):
            cloud = self.infrastructure_data['cloud_servers'][idx]
            cloud['cpu_utilization'] = min(0.98, cloud.get('cpu_utilization', 0.5) + 0.3)
            cloud['success_rate'] = max(0.50, cloud.get('success_rate', 0.98) - 0.4)
            cloud['trust_level'] = max(0.10, cloud.get('trust_level', 0.9) * 0.5)
            label = f"Cloud-{idx+1}"
            self.failure_events.append({'layer': 'Cloud', 'id': label, 'step': time_step})
            applied_labels.append(label)
        elif layer == 'Radio' and idx < len(self.infrastructure_data['radio_nodes']):
            radio = self.infrastructure_data['radio_nodes'][idx]
            radio['success_rate'] = max(0.20, radio.get('success_rate', 0.8) - 0.5)
            radio['trust_level'] = max(0.05, radio.get('trust_level', 0.7) * 0.5)
            radio['reliability'] = max(0.3, radio.get('reliability', 0.9) - 0.4)
            radio['packet_loss'] = min(0.2, radio.get('packet_loss', 0.03) + 0.1)
            radio['bandwidth'] = max(10, radio.get('bandwidth', 100) * 0.3)
            label = f"Radio-{idx+1}"
            self.failure_events.append({'layer': 'Radio', 'id': label, 'step': time_step})
            applied_labels.append(label)
        elif layer == 'WAN' and idx < len(self.infrastructure_data['wan_nodes']):
            wan = self.infrastructure_data['wan_nodes'][idx]
            wan['packet_loss_rate'] = min(0.5, wan.get('packet_loss_rate', 0.05) + 0.25)
            wan['trust_level'] = max(0.05, wan.get('trust_level', 0.8) * 0.4)
            label = f"WAN-{idx+1}"
            self.failure_events.append({'layer': 'WAN', 'id': label, 'step': time_step})
            applied_labels.append(label)
        if applied_labels:
            logger.info(f"Applied failures at t={time_step}: {applied_labels}")
    
    def analyze_defense_performance(self):
        """Analyze defense mechanism performance"""
        logger.info("Analyzing defense performance...")
        
        # Calculate detection metrics
        final_trust = self.results['trust_evolution'][-1]
        
        # True positives: adversaries with low trust
        true_positives = np.sum(final_trust[self.adversary_indices] < self.defense_mechanisms['trust_threshold'])
        
        # False positives: normal devices with low trust (exclude malfunctioning from normal count)
        malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        normal_indices = getattr(self, 'normal_indices', np.array([], dtype=int))
        false_positives = np.sum(final_trust[normal_indices] < self.defense_mechanisms['trust_threshold'])
        
        # False negatives: adversaries with high trust
        false_negatives = np.sum(final_trust[self.adversary_indices] >= self.defense_mechanisms['trust_threshold'])
        
        # True negatives: normal devices with high trust
        true_negatives = np.sum(final_trust[normal_indices] >= self.defense_mechanisms['trust_threshold'])
        
        # Calculate metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        self.results['defense_performance'] = {
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'true_negatives': true_negatives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
        
        logger.info(f"Defense performance - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1_score:.3f}")
    
    def analyze_network_resilience(self):
        """Analyze network resilience under attacks"""
        logger.info("Analyzing network resilience...")
        
        # Calculate network connectivity (Tier 2)
        final_trust = self.results['trust_evolution'][-1]
        connectivity_threshold = self.config.real_time_defense_config['defense_thresholds']['connectivity_threshold']
        connected_devices = np.sum(final_trust >= connectivity_threshold)
        network_connectivity = connected_devices / self.num_devices
        
        # Calculate trust degradation
        initial_trust = np.mean(self.results['trust_evolution'][0])
        final_trust_avg = np.mean(final_trust)
        trust_degradation = (initial_trust - final_trust_avg) / initial_trust
        
        # Calculate attack impact
        normal_indices = getattr(self, 'normal_indices', np.array([], dtype=int))
        normal_trust_avg = np.mean(final_trust[normal_indices]) if len(normal_indices) > 0 else 0.0
        adversary_trust_avg = np.mean(final_trust[self.adversary_indices])
        
        self.results['network_resilience'] = {
            'network_connectivity': network_connectivity,
            'trust_degradation': trust_degradation,
            'normal_trust_avg': normal_trust_avg,
            'adversary_trust_avg': adversary_trust_avg,
            'trust_separation': normal_trust_avg - adversary_trust_avg
        }
        
        logger.info(f"Network resilience - Connectivity: {network_connectivity:.3f}, Trust degradation: {trust_degradation:.3f}")
    
    def detect_adversaries_with_roc(self):
        """Detect adversaries using proper AdversaryDetection module with ROC generation"""
        logger.info("Detecting adversaries using proper AdversaryDetection module...")
        
        # Initialize the adversary detection module (scenario-specific overrides enabled)
        detector = AdversaryDetection(self.config, scenario_code='S4')
        
        # Create ground truth array
        ground_truth = np.zeros(self.num_devices, dtype=bool)
        ground_truth[self.adversary_indices] = True
        
        # Run detection with ROC curve generation
        # Pass horizontal and vertical trust separately to enable cross-layer feature computation
        horizontal_trust = self.results.get('horizontal_trust')
        vertical_trust = self.results.get('vertical_trust')
        detection_result = detector.detect_adversaries(
            trust_evolution=self.results['trust_evolution'],
            horizontal_trust=horizontal_trust,
            vertical_trust=vertical_trust,
            ground_truth=ground_truth,
            # D22: pass ONLY the runtime-observable interaction log, never attack_events
            interaction_events=self.results.get('interaction_events', None)
        )
        
        # Store results in the expected format
        self.results['adversary_detection'] = {
            'detected_adversaries': detection_result.detected_indices.tolist(),
            'true_adversaries': list(self.adversary_indices),
            'anomaly_scores': detection_result.anomaly_scores,
            'criteria_scores': detection_result.criteria_scores,
            'detection_threshold': detection_result.detection_threshold,
            'detection_rate': detection_result.detection_rate,
            'performance_metrics': detection_result.performance_metrics,  # Store full metrics dict for plotting
            'precision': detection_result.performance_metrics['precision'] if detection_result.performance_metrics else 0.0,
            'recall': detection_result.performance_metrics['recall'] if detection_result.performance_metrics else 0.0,
            'f1_score': detection_result.performance_metrics['f1_score'] if detection_result.performance_metrics else 0.0,
            'auc_roc': detection_result.roc_curves['roc_curve']['auc'] if detection_result.roc_curves else 0.0,
            'auc_pr': detection_result.roc_curves['pr_curve']['auc'] if detection_result.roc_curves else 0.0,
            'roc_curves': detection_result.roc_curves
        }
        
        logger.info(f"Adversary detection - Precision: {self.results['adversary_detection']['precision']:.3f}, "
                   f"Recall: {self.results['adversary_detection']['recall']:.3f}, "
                   f"F1: {self.results['adversary_detection']['f1_score']:.3f}, "
                   f"AUC-ROC: {self.results['adversary_detection']['auc_roc']:.3f}, "
                   f"AUC-PR: {self.results['adversary_detection']['auc_pr']:.3f}")
    
    def generate_visualizations(self):
        """Generate visualization plots for adversarial simulation"""
        logger.info("Generating visualizations...")
        
        # Check if this is the last seed - if so, aggregate from all seeds
        seed_index = int(os.environ.get('SEED_INDEX', '1'))
        total_seeds = int(os.environ.get('TOTAL_SEEDS', '1'))
        version_tag = os.environ.get('SIM_VERSION') or os.environ.get('FIG_VERSION')
        
        # Aggregate detection and defense data if last seed
        aggregated_data = None
        original_detection = None
        original_defense = None
        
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
                original_defense = self.results.get('defense_performance', {}).copy()
                
                # Update with aggregated data
                if 'adversary_detection' not in self.results:
                    self.results['adversary_detection'] = {}
                self.results['adversary_detection'].update(aggregated_data['adversary_detection'])
                
                if 'defense_performance' not in self.results:
                    self.results['defense_performance'] = {}
                self.results['defense_performance'].update(aggregated_data.get('defense_performance', {}))
                
                # Update network resilience from aggregated data
                if 'network_resilience' in aggregated_data:
                    self.results['network_resilience'] = aggregated_data['network_resilience']
                
                # CRITICAL: Set top-level flag for visualization functions
                self.results['_is_aggregated'] = True
                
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

        # Generate plots - save to primary output directory
        # Standard trust evolution plots (S1-style)
        AdversarialPlotter.plot_trust_evolution(self, output_dir)  # NEW: Standard trust evolution
        AdversarialPlotter.plot_trust_correlation(self, output_dir)  # NEW: Trust correlation heatmap
        AdversarialPlotter.plot_trust_network(self, output_dir)  # NEW: Trust network graph
        
        # S4-specific plots
        AdversarialPlotter.plot_trust_evolution_attacks(self, output_dir)  # Trust evolution, attack timeline, network resilience
        AdversarialPlotter.plot_attack_impact_distribution(self, output_dir)
        AdversarialPlotter.plot_defense_performance_metrics(self, output_dir)  # Defense performance metrics (Precision, Recall, F1, effectiveness over time)
        AdversarialPlotter.plot_adversary_detection_performance(self, output_dir)  # Adversary detection performance (ROC, PR, CM, metrics)
        AdversarialPlotter.plot_per_seed_metrics_distribution(self, output_dir)  # Per-seed metrics distribution with confidence intervals
        
        # Plot network resilience (needs aggregated data if available)
        AdversarialPlotter.plot_network_resilience(self, output_dir)
        
        # Real-time defense visualizations: deltaT spike overlays and collusion correlation heatmaps
        try:
            AdversarialPlotter.plot_deltaT_spike_overlays(self, output_dir)
        except Exception as e:
            logger.warning(f"plot_deltaT_spike_overlays failed: {e}")
        try:
            AdversarialPlotter.plot_collusion_correlation_heatmaps(self, output_dir)
        except Exception as e:
            logger.warning(f"plot_collusion_correlation_heatmaps failed: {e}")
        
        # Restore original data if we aggregated (after all plots are done)
        if aggregated_data is not None and original_detection is not None:
            self.results['adversary_detection'] = original_detection
            if original_defense is not None:
                self.results['defense_performance'] = original_defense
        # Policy: S4 shows both ROC/CM/PR (adversary) AND malfunction-triage panel
        self.plot_malfunction_triage_panel(output_dir)
        # S3-style visualizations: Cross-layer features and trust interdependence
        # NOTE: These are optional for S4 and may not be as meaningful as in S3
        try:
            self.plot_cross_layer_features(output_dir)
        except Exception as e:
            logger.warning(f"plot_cross_layer_features failed: {e}")
        # Trust interdependence is primarily for S3 (joint trust scenario)
        # For S4, it's optional and may not be as meaningful
        try:
            ti = self.results.get('trust_interdependence')
            if ti is not None:
                # Only plot if we have meaningful data (not just empty/zero correlations)
                correlations = ti.get('time_correlations', np.array([]))
                if correlations is not None and len(correlations) > 0 and np.std(correlations) > 0.01:
                    self.plot_trust_interdependence(output_dir)
                else:
                    logger.info("Skipping trust_interdependence plot: data not meaningful for S4 adversarial scenario")
        except Exception as e:
            logger.warning(f"plot_trust_interdependence failed: {e}")
        try:
            self.plot_adversary_detection_joint(output_dir)
        except Exception as e:
            logger.warning(f"plot_adversary_detection_joint failed: {e}")
        # Note: Infrastructure failure analysis (permanent failures) is NOT generated for S4
        # S4 focuses on temporary infrastructure stress, validated separately from permanent failures (S2)
        # Temporary stress effects are shown in combined_trust_qos_attack.png (generated by infrastructure behavior analysis)
        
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
    
    def analyze_trust_interdependence(self):
        """Analyze interdependence between horizontal and vertical trust (S3-style)"""
        logger.info("Analyzing trust interdependence...")
        
        horizontal_trust = self.results.get('horizontal_trust')
        vertical_trust = self.results.get('vertical_trust')
        
        if horizontal_trust is None or vertical_trust is None:
            logger.warning("Cannot analyze trust interdependence: horizontal_trust or vertical_trust is None")
            return
        
        # Use TrustInterdependenceAnalyzer
        interdependence_metrics = TrustInterdependenceAnalyzer.analyze_correlation(
            horizontal_trust, vertical_trust, self.num_time_steps, self.num_devices
        )
        
        self.results['trust_interdependence'] = interdependence_metrics
        logger.info(f"Trust interdependence analysis completed. Mean correlation: {interdependence_metrics['mean_correlation']:.3f}")
    
    def plot_cross_layer_features(self, output_dir: str) -> None:
        """Visualize cross-layer features broken down by behavioral device type (S3-style).
        
        Panels:
          - hv_divergence_level by behavioral type (boxplots)
          - hv_divergence_trend by behavioral type (boxplots)
          - hv_slope_mismatch by behavioral type (boxplots)
          - layer_weighted_isolation vs peer_isolation scatter by behavioral type
        
        NOTE: For S4 (Manuscript #2: Adversary Detection), malfunctioning devices are excluded
        from this diagram as they are excluded from detection analysis per separation strategy.
        """
        det = self.results.get('adversary_detection')
        if not det or 'criteria_scores' not in det or not det['criteria_scores']:
            logger.warning("plot_cross_layer_features: No criteria_scores available; attempting fallback computation from horizontal/vertical trust")
            # Continue to fallback computation instead of returning early
        
        cs = det['criteria_scores']
        # Prefer raw values for visualization (more interpretable), fall back to normalized
        hv_divergence_level_raw = cs.get('hv_divergence_level_raw', cs.get('hv_divergence_level', []))
        hv_divergence_trend_raw = cs.get('hv_divergence_trend_raw', cs.get('hv_divergence_trend', []))
        hv_slope_mismatch_raw = cs.get('hv_slope_mismatch_raw', cs.get('hv_slope_mismatch', []))
        layer_weighted_isolation_raw = cs.get('layer_weighted_isolation_raw', cs.get('layer_weighted_isolation', []))
        peer_isolation_raw = cs.get('peer_isolation_raw', cs.get('peer_isolation', [])) if 'peer_isolation' in cs or 'peer_isolation_raw' in cs else None
        
        # Convert to numpy arrays and check if empty
        hv_divergence_level = np.asarray(hv_divergence_level_raw) if hv_divergence_level_raw is not None and len(hv_divergence_level_raw) > 0 else np.array([])
        hv_divergence_trend = np.asarray(hv_divergence_trend_raw) if hv_divergence_trend_raw is not None and len(hv_divergence_trend_raw) > 0 else np.array([])
        hv_slope_mismatch = np.asarray(hv_slope_mismatch_raw) if hv_slope_mismatch_raw is not None and len(hv_slope_mismatch_raw) > 0 else np.array([])
        layer_weighted_isolation = np.asarray(layer_weighted_isolation_raw) if layer_weighted_isolation_raw is not None and len(layer_weighted_isolation_raw) > 0 else np.array([])
        peer_isolation = np.asarray(peer_isolation_raw) if peer_isolation_raw is not None and len(peer_isolation_raw) > 0 else None
        
        # FALLBACK: If cross-layer features are missing or empty, compute them from horizontal/vertical trust
        horizontal_trust = self.results.get('horizontal_trust')
        vertical_trust = self.results.get('vertical_trust')
        
        if (horizontal_trust is not None and vertical_trust is not None and 
            len(horizontal_trust) > 0 and len(vertical_trust) > 0):
            
            # Ensure horizontal_trust and vertical_trust are 2D arrays (time_steps x devices)
            if len(horizontal_trust.shape) == 1:
                horizontal_trust = horizontal_trust.reshape(1, -1)
            if len(vertical_trust.shape) == 1:
                vertical_trust = vertical_trust.reshape(1, -1)
            
            # Compute cross-layer features if missing or empty
            # ENH-4.1: Fallback computation matches simulation-time computation
            # NOTE: Actual computation uses normalized divergence: |H-V| / (avg_trust + epsilon)
            # This fallback uses simplified absolute difference for visualization only
            # For exact match, would need sigmoid normalization, but this is acceptable for visualization
            if hv_divergence_level.size == 0 or np.all(hv_divergence_level == 0):
                # HV Divergence Level: normalized absolute difference (matching simulation-time computation)
                final_h = horizontal_trust[-1]
                final_v = vertical_trust[-1]
                hv_divergence_absolute = np.abs(final_h - final_v)
                avg_trust = (final_h + final_v) / 2.0
                epsilon = 1e-3
                hv_divergence_level = hv_divergence_absolute / (avg_trust + epsilon)  # Normalized like simulation-time
                logger.info(f"Computed hv_divergence_level from horizontal/vertical trust (normalized, shape: {hv_divergence_level.shape})")
            
            if (hv_divergence_trend.size == 0 or np.all(hv_divergence_trend == 0)) and horizontal_trust.shape[0] > 1:
                # HV Divergence Trend: total change in divergence over time
                divergences = []
                for t in range(horizontal_trust.shape[0]):
                    h_t = horizontal_trust[t]
                    v_t = vertical_trust[t]
                    divergences.append(np.abs(h_t - v_t))
                if len(divergences) > 1:
                    hv_divergence_trend = np.array(divergences[-1]) - np.array(divergences[0])
                else:
                    hv_divergence_trend = np.zeros(self.num_devices)
                logger.info(f"Computed hv_divergence_trend from horizontal/vertical trust (shape: {hv_divergence_trend.shape})")
            
            if (hv_slope_mismatch.size == 0 or np.all(hv_slope_mismatch == 0)) and horizontal_trust.shape[0] > 2:
                # HV Slope Mismatch: difference in slopes of H and V trust
                slopes_h = []
                slopes_v = []
                time_steps = np.arange(horizontal_trust.shape[0])
                for d in range(min(self.num_devices, horizontal_trust.shape[1])):
                    h_series = horizontal_trust[:, d]
                    v_series = vertical_trust[:, d]
                    slope_h, _, _, _, _ = stats.linregress(time_steps, h_series)
                    slope_v, _, _, _, _ = stats.linregress(time_steps, v_series)
                    slopes_h.append(slope_h)
                    slopes_v.append(slope_v)
                # Pad to num_devices if needed
                while len(slopes_h) < self.num_devices:
                    slopes_h.append(0.0)
                    slopes_v.append(0.0)
                hv_slope_mismatch = np.abs(np.array(slopes_h[:self.num_devices]) - np.array(slopes_v[:self.num_devices]))
                logger.info(f"Computed hv_slope_mismatch from horizontal/vertical trust (shape: {hv_slope_mismatch.shape})")
            
            if (layer_weighted_isolation.size == 0 or np.all(layer_weighted_isolation == 0)) and peer_isolation is not None and peer_isolation.size > 0:
                # Layer-Weighted Isolation: peer isolation weighted by vertical trust
                final_v = vertical_trust[-1]
                if len(peer_isolation) == len(final_v):
                    layer_weighted_isolation = peer_isolation * final_v
                    logger.info(f"Computed layer_weighted_isolation from peer_isolation and vertical trust (shape: {layer_weighted_isolation.shape})")
                else:
                    logger.warning(f"Peer isolation length ({len(peer_isolation)}) doesn't match vertical trust length ({len(final_v)})")
            
            # Fallback for peer_isolation if missing
            if peer_isolation is None or (isinstance(peer_isolation, np.ndarray) and peer_isolation.size == 0):
                # Compute peer_isolation from trust evolution
                trust_evolution = self.results.get('trust_evolution')
                if trust_evolution is not None and trust_evolution.size > 0:
                    # Ensure 2D array
                    if len(trust_evolution.shape) == 1:
                        trust_evolution = trust_evolution.reshape(1, -1)
                    # Compute peer isolation as inverse of trust correlation
                    # Use final time step trust values
                    final_trust = trust_evolution[-1]
                    if len(final_trust) > 1:
                        # Compute correlation matrix (all devices with all devices)
                        trust_matrix = trust_evolution.T  # Shape: (num_devices, num_time_steps)
                        if trust_matrix.shape[0] > 1 and trust_matrix.shape[1] > 1:
                            try:
                                trust_corr = np.corrcoef(trust_matrix)
                                # Isolation = 1 - average correlation with other devices
                                peer_isolation = 1.0 - np.mean(trust_corr, axis=1)
                                # Ensure non-negative
                                peer_isolation = np.maximum(peer_isolation, 0.0)
                                logger.info(f"Computed peer_isolation from trust evolution (shape: {peer_isolation.shape})")
                            except Exception as e:
                                logger.warning(f"Failed to compute peer_isolation from trust evolution: {e}")
                                peer_isolation = np.zeros(self.num_devices)
                        else:
                            peer_isolation = np.zeros(self.num_devices)
                    else:
                        peer_isolation = np.zeros(self.num_devices)
                else:
                    peer_isolation = np.zeros(self.num_devices)
                    logger.warning("No trust_evolution available for peer_isolation fallback")
        
        # Get behavioral type indices (check both results and object attributes)
        normal_indices = self.results.get('normal_indices', np.array([], dtype=int))
        if len(normal_indices) == 0:
            normal_indices = getattr(self, 'normal_indices', np.array([], dtype=int))
        malfunctioning_indices = self.results.get('malfunctioning_indices', np.array([], dtype=int))
        if len(malfunctioning_indices) == 0:
            malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        adversary_indices = self.results.get('adversary_indices', np.array([], dtype=int))
        if len(adversary_indices) == 0:
            adversary_indices = getattr(self, 'adversary_indices', np.array([], dtype=int))
        
        # Behavioral type colors
        type_colors = {
            'normal': '#22c55e',           # Green
            'malfunctioning': '#f59e0b',   # Orange/Amber
            'adversary': '#ef4444'         # Red
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        ax1, ax2 = axes[0]
        ax3, ax4 = axes[1]
        
        # Helper function to get data by behavioral type
        def get_data_by_type(data_array, type_indices):
            if len(type_indices) == 0 or len(data_array) == 0:
                return np.array([])
            valid_indices = type_indices[type_indices < len(data_array)]
            if len(valid_indices) == 0:
                return np.array([])
            return data_array[valid_indices]
        
        # 1. HV Divergence Level by Behavioral Type
        data_by_type = []
        labels_by_type = []
        colors_by_type = []
        
        if len(normal_indices) > 0:
            normal_data = get_data_by_type(hv_divergence_level, normal_indices)
            if len(normal_data) > 0:
                data_by_type.append(normal_data)
                labels_by_type.append(f"Normal\n(n={len(normal_data)})")
                colors_by_type.append(type_colors['normal'])
        
        # Exclude malfunctioning devices for S4 (Manuscript #2: Adversary Detection)
        # Malfunctioning devices are excluded from detection analysis per separation strategy
        # if len(malfunctioning_indices) > 0:
        #     malf_data = get_data_by_type(hv_divergence_level, malfunctioning_indices)
        #     if len(malf_data) > 0:
        #         data_by_type.append(malf_data)
        #         labels_by_type.append(f"Malfunctioning\n(n={len(malf_data)})")
        #         colors_by_type.append(type_colors['malfunctioning'])
        
        if len(adversary_indices) > 0:
            adv_data = get_data_by_type(hv_divergence_level, adversary_indices)
            if len(adv_data) > 0:
                data_by_type.append(adv_data)
                labels_by_type.append(f"Adversary\n(n={len(adv_data)})")
                colors_by_type.append(type_colors['adversary'])
        
        if data_by_type:
            bp = ax1.boxplot(data_by_type, tick_labels=labels_by_type, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_by_type):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax1.set_ylabel('HV Divergence Level', fontsize=11)
            ax1.set_title('HV Divergence Level by Behavioral Type', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.axhline(0.3, color='green', linestyle='--', alpha=0.5, label='Good threshold')
            ax1.axhline(0.6, color='red', linestyle='--', alpha=0.5, label='Suspicious threshold')
            ax1.legend()
        else:
            ax1.text(0.5, 0.5, 'No data available', ha='center', va='center')
            ax1.set_title('HV Divergence Level by Behavioral Type', fontsize=12, fontweight='bold')
        
        # 2. HV Divergence Trend by Behavioral Type
        data_by_type = []
        labels_by_type = []
        colors_by_type = []
        
        if len(normal_indices) > 0:
            normal_data = get_data_by_type(hv_divergence_trend, normal_indices)
            if len(normal_data) > 0:
                data_by_type.append(normal_data)
                labels_by_type.append(f"Normal\n(n={len(normal_data)})")
                colors_by_type.append(type_colors['normal'])
        
        # Exclude malfunctioning devices for S4 (Manuscript #2: Adversary Detection)
        # if len(malfunctioning_indices) > 0:
        #     malf_data = get_data_by_type(hv_divergence_trend, malfunctioning_indices)
        #     if len(malf_data) > 0:
        #         data_by_type.append(malf_data)
        #         labels_by_type.append(f"Malfunctioning\n(n={len(malf_data)})")
        #         colors_by_type.append(type_colors['malfunctioning'])
        
        if len(adversary_indices) > 0:
            adv_data = get_data_by_type(hv_divergence_trend, adversary_indices)
            if len(adv_data) > 0:
                data_by_type.append(adv_data)
                labels_by_type.append(f"Adversary\n(n={len(adv_data)})")
                colors_by_type.append(type_colors['adversary'])
        
        if data_by_type:
            bp = ax2.boxplot(data_by_type, tick_labels=labels_by_type, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_by_type):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax2.set_ylabel('HV Divergence Trend (Total Change)', fontsize=11)
            ax2.set_title('HV Divergence Trend by Behavioral Type', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(0, color='black', linestyle='-', alpha=0.3)
            if data_by_type:
                all_trends = np.concatenate(data_by_type)
                trend_75th = np.percentile(all_trends, 75)
                ax2.axhline(trend_75th, color='red', linestyle='--', alpha=0.5, 
                           label=f'75th percentile ({trend_75th:.2f})')
            ax2.legend()
        else:
            ax2.text(0.5, 0.5, 'No data available', ha='center', va='center')
            ax2.set_title('HV Divergence Trend by Behavioral Type', fontsize=12, fontweight='bold')
        
        # 3. HV Slope Mismatch by Behavioral Type
        data_by_type = []
        labels_by_type = []
        colors_by_type = []
        
        if len(normal_indices) > 0:
            normal_data = get_data_by_type(hv_slope_mismatch, normal_indices)
            if len(normal_data) > 0:
                data_by_type.append(normal_data)
                labels_by_type.append(f"Normal\n(n={len(normal_data)})")
                colors_by_type.append(type_colors['normal'])
        
        # Exclude malfunctioning devices for S4 (Manuscript #2: Adversary Detection)
        # if len(malfunctioning_indices) > 0:
        #     malf_data = get_data_by_type(hv_slope_mismatch, malfunctioning_indices)
        #     if len(malf_data) > 0:
        #         data_by_type.append(malf_data)
        #         labels_by_type.append(f"Malfunctioning\n(n={len(malf_data)})")
        #         colors_by_type.append(type_colors['malfunctioning'])
        
        if len(adversary_indices) > 0:
            adv_data = get_data_by_type(hv_slope_mismatch, adversary_indices)
            if len(adv_data) > 0:
                data_by_type.append(adv_data)
                labels_by_type.append(f"Adversary\n(n={len(adv_data)})")
                colors_by_type.append(type_colors['adversary'])
        
        if data_by_type:
            bp = ax3.boxplot(data_by_type, tick_labels=labels_by_type, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_by_type):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax3.set_ylabel('HV Slope Mismatch (Total Difference)', fontsize=11)
            ax3.set_title('HV Slope Mismatch by Behavioral Type', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            if data_by_type:
                all_mismatches = np.concatenate(data_by_type)
                mismatch_25th = np.percentile(all_mismatches, 25)
                mismatch_75th = np.percentile(all_mismatches, 75)
                ax3.axhline(mismatch_25th, color='green', linestyle='--', alpha=0.5, 
                           label=f'25th percentile ({mismatch_25th:.2f})')
                ax3.axhline(mismatch_75th, color='red', linestyle='--', alpha=0.5, 
                           label=f'75th percentile ({mismatch_75th:.2f})')
            ax3.legend()
        else:
            ax3.text(0.5, 0.5, 'No data available', ha='center', va='center')
            ax3.set_title('HV Slope Mismatch by Behavioral Type', fontsize=12, fontweight='bold')
        
        # 4. Layer-Weighted Isolation vs Peer Isolation (scatter by behavioral type)
        ax4.set_title('Isolation Patterns by Behavioral Type', fontsize=12, fontweight='bold')
        if layer_weighted_isolation.size > 0 and peer_isolation is not None and np.asarray(peer_isolation).size > 0:
            peer_iso = np.asarray(peer_isolation).flatten()
            layer_iso = layer_weighted_isolation.flatten()
            
            # Check if peer isolation has meaningful variation
            peer_iso_range = np.max(peer_iso) - np.min(peer_iso)
            if peer_iso_range < 0.01:
                logger.warning(f"Peer isolation has very narrow range ({peer_iso_range:.6f}), adding jitter for visualization")
                jitter = (layer_iso - np.min(layer_iso)) / (np.max(layer_iso) - np.min(layer_iso) + 1e-6) * 0.01
                peer_iso_plot = peer_iso + jitter - 0.005
            else:
                peer_iso_plot = peer_iso
            
            # Plot by behavioral type
            if len(normal_indices) > 0:
                normal_mask = np.isin(np.arange(len(peer_iso)), normal_indices) & (np.arange(len(peer_iso)) < len(peer_iso))
                if np.any(normal_mask):
                    ax4.scatter(peer_iso_plot[normal_mask], layer_iso[normal_mask], 
                               alpha=0.6, s=50, label='Normal', color=type_colors['normal'],
                               edgecolors='black', linewidth=0.5)
            
            # Exclude malfunctioning devices for S4 (Manuscript #2: Adversary Detection)
            # if len(malfunctioning_indices) > 0:
            #     malf_mask = np.isin(np.arange(len(peer_iso)), malfunctioning_indices) & (np.arange(len(peer_iso)) < len(peer_iso))
            #     if np.any(malf_mask):
            #         ax4.scatter(peer_iso_plot[malf_mask], layer_iso[malf_mask], 
            #                    alpha=0.6, s=50, label='Malfunctioning', color=type_colors['malfunctioning'],
            #                    edgecolors='black', linewidth=0.5)
            
            if len(adversary_indices) > 0:
                adv_mask = np.isin(np.arange(len(peer_iso)), adversary_indices) & (np.arange(len(peer_iso)) < len(peer_iso))
                if np.any(adv_mask):
                    ax4.scatter(peer_iso_plot[adv_mask], layer_iso[adv_mask], 
                               alpha=0.6, s=50, label='Adversary', color=type_colors['adversary'],
                               edgecolors='black', linewidth=0.5)
            
            ax4.set_xlabel('Peer Isolation', fontsize=11)
            ax4.set_ylabel('Layer-Weighted Isolation', fontsize=11)
            ax4.grid(True, alpha=0.3)
            ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            if peer_iso_range < 0.01:
                ax4.text(0.02, 0.98, 'Note: Peer isolation range very narrow,\njitter applied for visualization', 
                        transform=ax4.transAxes, fontsize=8, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            else:
                ax4.text(0.5, 0.5, 'Insufficient data for scatter', ha='center', va='center')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/cross_layer_features.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_trust_interdependence(self, output_dir):
        """Plot trust interdependence analysis with enhanced visualizations (S3-style)"""
        ti = self.results.get('trust_interdependence')
        if ti is None:
            logger.info("plot_trust_interdependence: No trust_interdependence data; skipping.")
            return
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3, height_ratios=[2, 1])
        
        correlations = ti.get('time_correlations', np.array([]))
        if correlations is None or len(correlations) == 0:
            logger.info("plot_trust_interdependence: Empty correlations; skipping.")
            plt.close()
            return
        overall_corr = ti.get('mean_correlation', float(np.mean(correlations)))
        corr_stability = ti.get('correlation_stability', 0.0)
        
        # Main plot: Smoothed correlation with confidence bands
        ax1 = fig.add_subplot(gs[0, :])
        
        # Apply smoothing (sigma=1.0 for correlation - correlation values are noisier than trust values,
        # but reduced from 2.0 for consistency with other diagrams while still providing noise reduction)
        from scipy.ndimage import gaussian_filter1d
        smoothed_corr = gaussian_filter1d(correlations, sigma=1.0)
        
        # Calculate rolling statistics for confidence bands
        window_size = 10
        rolling_mean = np.convolve(correlations, np.ones(window_size)/window_size, mode='same')
        rolling_std = np.array([np.std(correlations[max(0,i-window_size//2):min(len(correlations),i+window_size//2)]) 
                               for i in range(len(correlations))])
        
        time_steps = np.arange(len(correlations))
        
        # Plot raw correlation (light, semi-transparent)
        ax1.plot(time_steps, correlations, 'purple', alpha=0.2, linewidth=0.5, label='Raw H-V Correlation')
        
        # Plot smoothed correlation
        ax1.plot(time_steps, smoothed_corr, 'purple', linewidth=2.5, label='Smoothed H-V Correlation')
        
        # Add confidence bands (±1 std)
        ax1.fill_between(time_steps, rolling_mean - rolling_std, rolling_mean + rolling_std,
                        alpha=0.2, color='purple', label='±1 Std Dev')
        
        # Horizontal reference lines
        ax1.axhline(y=overall_corr, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean Correlation ({overall_corr:.3f})')
        ax1.axhline(y=0, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Zero Correlation')
        
        # Identify correlation phases (positive/negative periods)
        positive_mask = smoothed_corr > 0
        negative_mask = smoothed_corr < 0
        
        # Highlight positive correlation periods
        for i in range(len(time_steps) - 1):
            if positive_mask[i] and positive_mask[i+1]:
                ax1.axvspan(i, i+1, alpha=0.05, color='green')
        
        # Highlight negative correlation periods
        for i in range(len(time_steps) - 1):
            if negative_mask[i] and negative_mask[i+1]:
                ax1.axvspan(i, i+1, alpha=0.05, color='red')
        
        ax1.set_title('Trust Interdependence Analysis: Horizontal-Vertical Correlation Over Time', 
                     fontsize=12, fontweight='bold')
        ax1.set_xlabel('Time Steps', fontsize=11)
        ax1.set_ylabel('Correlation Coefficient', fontsize=11)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='upper right', fontsize=9)
        # Set y-axis limits with proper bounds (ensure positive correlations are visible)
        y_min = min(correlations.min(), -0.1) if correlations.min() < 0 else 0.0
        y_max = max(correlations.max(), 0.1)
        ax1.set_ylim([y_min, y_max])
        
        # Subplot 1: Correlation Distribution Histogram
        ax2 = fig.add_subplot(gs[1, 0])
        # Use adaptive binning to handle edge cases
        if len(correlations) > 0:
            # Determine appropriate number of bins based on data range and size
            data_range = correlations.max() - correlations.min()
            unique_values = len(np.unique(correlations))
            
            if data_range > 1e-6:  # Non-zero range
                # Use fewer bins if data range is small or data is sparse
                # Ensure we don't have more bins than unique values
                num_bins = min(30, max(5, unique_values), len(correlations))
                if num_bins < 2:
                    num_bins = 2
                try:
                    ax2.hist(correlations, bins=num_bins, alpha=0.7, color='purple', edgecolor='black')
                except ValueError:
                    # Fallback: use unique values as bins
                    if unique_values > 1:
                        ax2.hist(correlations, bins=unique_values, alpha=0.7, color='purple', edgecolor='black')
                else:
                        # Single value: show as vertical line
                        ax2.axvline(correlations[0], color='purple', linewidth=2)
                        ax2.set_xlim(correlations[0] - 0.1, correlations[0] + 0.1)
            else:
                # All values are the same (or very close)
                ax2.axvline(correlations[0], color='purple', linewidth=2, label=f'Constant: {correlations[0]:.3f}')
                ax2.set_xlim(correlations[0] - 0.1, correlations[0] + 0.1)
        else:
            ax2.text(0.5, 0.5, 'No correlation data', ha='center', va='center', transform=ax2.transAxes)
        ax2.axvline(overall_corr, color='red', linestyle='--', linewidth=2, label=f'Mean: {overall_corr:.3f}')
        ax2.axvline(np.median(correlations), color='blue', linestyle='--', linewidth=2, 
                   label=f'Median: {np.median(correlations):.3f}')
        ax2.set_xlabel('Correlation Value', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Correlation Distribution', fontsize=10, fontweight='bold')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Subplot 2: Statistical Summary
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axis('off')
        
        # Calculate additional statistics
        corr_std = np.std(correlations)
        corr_min = correlations.min()
        corr_max = correlations.max()
        positive_ratio = np.sum(correlations > 0) / len(correlations)
        strong_pos_ratio = np.sum(correlations > 0.1) / len(correlations)
        strong_neg_ratio = np.sum(correlations < -0.1) / len(correlations)
        
        stats_text = [
            "Statistical Summary",
            "=" * 35,
            f"Mean Correlation: {overall_corr:.3f}",
            f"Median Correlation: {np.median(correlations):.3f}",
            f"Std Deviation: {corr_std:.3f}",
            f"Range: [{corr_min:.3f}, {corr_max:.3f}]",
            "",
            "Correlation Phases:",
            f"Positive Periods: {positive_ratio*100:.1f}%",
            f"Strong Positive (>0.1): {strong_pos_ratio*100:.1f}%",
            f"Strong Negative (<-0.1): {strong_neg_ratio*100:.1f}%",
            "",
            f"Stability: {corr_stability:.3f}"
        ]
        
        ax3.text(0.1, 0.95, '\n'.join(stats_text), transform=ax3.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/trust_interdependence.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_adversary_detection_joint(self, output_dir):
        """Plot adversary detection performance for joint trust (S3-style)"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Get detection results
        detection_result = self.results.get('adversary_detection')
        if not detection_result:
            logger.warning("plot_adversary_detection_joint: No detection results available")
            plt.close()
            return
        
        anomaly_scores = detection_result.get('anomaly_scores', np.array([]))
        # Handle both detected_adversaries (TP only) and detected_indices (TP + FP)
        detected_adversaries = detection_result.get('detected_adversaries', [])
        detected_indices_all = detection_result.get('detected_indices', [])
        # Use detected_adversaries if available (TP only), else detected_indices (TP + FP)
        detected_indices = detected_adversaries if detected_adversaries else detected_indices_all
        ground_truth = np.zeros(self.num_devices, dtype=bool)
        if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
            ground_truth[self.adversary_indices] = True
        
        if len(anomaly_scores) == 0:
            logger.warning("plot_adversary_detection_joint: No anomaly scores available")
            plt.close()
            return
        
        # Plot 1: Anomaly Score Distribution
        normal_scores = [anomaly_scores[i] for i in range(len(anomaly_scores)) if not ground_truth[i]]
        adversary_scores = [anomaly_scores[i] for i in range(len(anomaly_scores)) if ground_truth[i]]
        
        if normal_scores:
            ax1.hist(normal_scores, bins=20, alpha=0.7, color='blue', label='Normal Devices', density=True)
        if adversary_scores:
            ax1.hist(adversary_scores, bins=20, alpha=0.7, color='red', label='Adversarial Devices', density=True)
        
        ax1.set_title('Anomaly Score Distribution')
        ax1.set_xlabel('Anomaly Score')
        ax1.set_ylabel('Density')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Detection Performance Metrics (with AUCs)
        # Try to get performance_metrics from detection_result, compute if missing
        metrics = detection_result.get('performance_metrics')
        if not metrics and len(anomaly_scores) > 0 and np.sum(ground_truth) > 0:
            # Compute metrics if not available
            from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
            threshold = detection_result.get('detection_threshold', np.percentile(anomaly_scores, 75) if len(anomaly_scores) > 0 else 0.5)
            y_pred = (anomaly_scores >= threshold).astype(int)
            y_true = ground_truth.astype(int)
            metrics = {
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'f1_score': f1_score(y_true, y_pred, zero_division=0),
                'accuracy': accuracy_score(y_true, y_pred)
            }
        
        if metrics:
            metric_names = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
            metric_values = [metrics.get('precision', 0), metrics.get('recall', 0), 
                           metrics.get('f1_score', 0), metrics.get('accuracy', 0)]
            
            bars = ax2.bar(metric_names, metric_values, color=['green', 'blue', 'purple', 'orange'], alpha=0.7)
            ax2.set_title('Detection Performance Metrics')
            ax2.set_ylabel('Score')
            ax2.set_ylim(0, 1)
            ax2.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, metric_values):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{value:.3f}', ha='center', va='bottom')
            
            # Compute ROC/PR AUCs
            from sklearn.metrics import roc_curve, precision_recall_curve, auc
            y_true = ground_truth.astype(int)
            y_score = anomaly_scores
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            prec, rec, _ = precision_recall_curve(y_true, y_score)
            pr_auc = auc(rec, prec)
            ax2.text(0.95, 0.05, f'ROC AUC={roc_auc:.3f}\nPR AUC={pr_auc:.3f}', ha='right', va='bottom', transform=ax2.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        else:
            ax2.text(0.5, 0.5, 'No performance metrics available', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Detection Performance Metrics')
            ax2.grid(True, alpha=0.3)
        
        # Plot 3: Trust vs Anomaly Score Correlation
        # S4 uses trust_evolution, S3 uses joint_trust - check trust_evolution first
        joint_trust_final = self.results.get('trust_evolution', self.results.get('joint_trust'))
        # If still None, try to compute from horizontal_trust and vertical_trust
        if joint_trust_final is None:
            horizontal_trust = self.results.get('horizontal_trust')
            vertical_trust = self.results.get('vertical_trust')
            if horizontal_trust is not None and vertical_trust is not None:
                # Ensure 2D arrays
                if len(horizontal_trust.shape) == 1:
                    horizontal_trust = horizontal_trust.reshape(1, -1)
                if len(vertical_trust.shape) == 1:
                    vertical_trust = vertical_trust.reshape(1, -1)
                # Compute joint trust (weighted average) - S4 uses h_weight=0.37, v_weight=0.63
                h_weight = 0.37
                v_weight = 0.63
                joint_trust_final = h_weight * horizontal_trust + v_weight * vertical_trust
                logger.info("Computed joint_trust from horizontal_trust and vertical_trust for scatter plot")
        if joint_trust_final is not None and len(joint_trust_final) > 0:
            joint_trust_final = joint_trust_final[-1]  # Final time step trust values
            ax3.scatter(joint_trust_final, anomaly_scores, 
                       c=['red' if ground_truth[i] else 'blue' for i in range(len(anomaly_scores))], 
                       alpha=0.6, s=50)
            ax3.set_title('Trust vs Anomaly Score')
            ax3.set_xlabel('Final Joint Trust Value')
            ax3.set_ylabel('Anomaly Score')
            ax3.grid(True, alpha=0.3)
            
            # Add detection threshold line if available
            if 'detection_threshold' in detection_result:
                ax3.axhline(y=detection_result['detection_threshold'], color='red', linestyle='--', 
                           label=f'Threshold: {detection_result["detection_threshold"]:.3f}')
                ax3.legend()
        else:
            ax3.text(0.5, 0.5, 'No trust data available', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Trust vs Anomaly Score')
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Detection Summary Statistics + Confusion Matrix counts
        total_devices = len(anomaly_scores)
        num_ground_truth_adversaries = int(np.sum(ground_truth))
        num_detected = len(detected_indices)
        detection_rate = detection_result.get('detection_rate', num_detected / total_devices if total_devices > 0 else 0)
        
        summary_labels = ['Total Devices', 'Ground Truth\nAdversaries', 'Detected\nAdversaries', 'Detection Rate']
        summary_values = [total_devices, num_ground_truth_adversaries, num_detected, detection_rate * 100]
        
        bars = ax4.bar(summary_labels, summary_values, color=['gray', 'red', 'orange', 'green'], alpha=0.7)
        ax4.set_title('Detection Summary Statistics')
        ax4.set_ylabel('Count / Percentage')
        ax4.grid(True, alpha=0.3)
        # Confusion counts
        from sklearn.metrics import confusion_matrix
        y_score = anomaly_scores
        threshold = detection_result.get('detection_threshold', np.percentile(y_score, 75) if len(y_score) > 0 else 0.5)
        y_pred = (y_score >= threshold)
        y_true = ground_truth.astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        ax4.text(0.95, 0.95, f"TN={cm[0,0]}  FP={cm[0,1]}\nFN={cm[1,0]}  TP={cm[1,1]}", ha='right', va='top', transform=ax4.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, summary_values)):
            if i == 3:  # Detection rate in percentage
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                        f'{value:.1f}%', ha='center', va='bottom')
            else:
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                        f'{int(value)}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/adversary_detection_joint.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_malfunction_triage_panel(self, output_dir):
        """Generate malfunction-triage panel for S4 with a clean 2x3 layout (no overlays)."""
        malfunctioning_indices = getattr(self, 'malfunctioning_indices', np.array([], dtype=int))
        normal_indices = getattr(self, 'normal_indices', np.array([], dtype=int))
        trust_evolution = self.results.get('trust_evolution')
        
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_malfunction_triage_panel: No trust evolution data")
            return
        
        if len(malfunctioning_indices) == 0:
            logger.info("plot_malfunction_triage_panel: No malfunctioning devices to triage")
            malfunctioning_indices = np.array([], dtype=int)
        
        # Calculate variance signature (trust variance over time)
        trust_variance = np.var(trust_evolution, axis=0)
        
        # Calculate coordination metric (correlation with peer trust evolution)
        coordination_scores = np.zeros(self.num_devices)
        for i in range(self.num_devices):
            device_trust_series = trust_evolution[:, i]
            peer_trusts = trust_evolution[:, np.setdiff1d(np.arange(self.num_devices), i)]
            if peer_trusts.size > 0:
                correlations = [np.corrcoef(device_trust_series, peer_trusts[:, j])[0, 1] 
                              for j in range(min(10, peer_trusts.shape[1]))]
                coordination_scores[i] = np.mean([c for c in correlations if not np.isnan(c)])
            else:
                coordination_scores[i] = 0.0
        
        # Calculate QoS degradation proxy (trust drop from initial)
        trust_drop = trust_evolution[0] - trust_evolution[-1]
        
        # Malfunction likelihood score
        variance_norm = (trust_variance - trust_variance.min()) / (trust_variance.max() - trust_variance.min() + 1e-6)
        coordination_norm = 1 - (coordination_scores - coordination_scores.min()) / (coordination_scores.max() - coordination_scores.min() + 1e-6)
        drop_norm = (trust_drop - trust_drop.min()) / (trust_drop.max() - trust_drop.min() + 1e-6)
        malfunction_likelihood = 0.4 * variance_norm + 0.3 * coordination_norm + 0.3 * drop_norm
        
        # Create triage panel (2x3)
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

        # Top row: diagnostics
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.scatter(coordination_scores[normal_indices], trust_variance[normal_indices], c='green', alpha=0.6, s=40, label='Normal', edgecolors='darkgreen', linewidth=0.5)
        if len(malfunctioning_indices) > 0:
            ax1.scatter(coordination_scores[malfunctioning_indices], trust_variance[malfunctioning_indices], c='orange', alpha=0.8, s=60, marker='s', label='Malfunctioning', edgecolors='darkorange', linewidth=0.5)
        if len(self.adversary_indices) > 0:
            ax1.scatter(coordination_scores[self.adversary_indices], trust_variance[self.adversary_indices], c='red', alpha=0.7, s=50, marker='^', label='Adversary', edgecolors='darkred', linewidth=0.5)
        ax1.set_xlabel('Coordination Score (correlation with peers)', fontsize=10)
        ax1.set_ylabel('Trust Variance (over time)', fontsize=10)
        ax1.set_title('Malfunction Signature: Variance vs Coordination', fontsize=11, fontweight='bold', pad=10)
        ax1.legend(fontsize=9, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.hist(trust_drop[normal_indices], bins=25, alpha=0.7, color='green', label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            ax2.hist(trust_drop[malfunctioning_indices], bins=20, alpha=0.8, color='orange', label='Malfunctioning', edgecolor='darkorange', linewidth=0.8)
        if len(self.adversary_indices) > 0:
            ax2.hist(trust_drop[self.adversary_indices], bins=20, alpha=0.7, color='red', label='Adversary', edgecolor='darkred', linewidth=0.8)
        ax2.set_xlabel('Trust Drop (initial - final)', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Trust Degradation Pattern', fontsize=11, fontweight='bold', pad=10)
        ax2.legend(fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')

        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(malfunction_likelihood[normal_indices], bins=25, alpha=0.7, color='green', label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            ax3.hist(malfunction_likelihood[malfunctioning_indices], bins=20, alpha=0.8, color='orange', label='Malfunctioning', edgecolor='darkorange', linewidth=0.8)
        if len(self.adversary_indices) > 0:
            ax3.hist(malfunction_likelihood[self.adversary_indices], bins=20, alpha=0.7, color='red', label='Adversary', edgecolor='darkred', linewidth=0.8)
        ax3.axvline(x=0.5, color='black', linestyle='--', linewidth=2, alpha=0.8, label='Triage Threshold')
        ax3.set_xlabel('Malfunction Likelihood Score', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.set_title('Malfunction Likelihood Distribution', fontsize=11, fontweight='bold', pad=10)
        ax3.legend(fontsize=9, framealpha=0.9)
        ax3.grid(True, alpha=0.3, axis='y', linestyle='--')

        # Bottom row: summaries
        ax4 = fig.add_subplot(gs[1, 0])
        device_counts = [len(normal_indices), len(malfunctioning_indices), len(self.adversary_indices)]
        device_labels = [f'Normal\n({len(normal_indices)})', f'Malfunctioning\n({len(malfunctioning_indices)})', f'Adversary\n({len(self.adversary_indices)})']
        colors_pie = ['#2ecc71', '#e67e22', '#e74c3c']
        explode = (0.03, 0.06, 0.06)
        if sum(device_counts) > 0:
            wedges, texts, autotexts = ax4.pie(device_counts, labels=device_labels, colors=colors_pie,
                                               autopct='%1.1f%%', startangle=90,
                                               textprops={'fontsize': 10, 'weight': 'bold'}, explode=explode, shadow=True)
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
        normal_metrics = [
            trust_variance[normal_indices].mean() if len(normal_indices) > 0 else 0,
            abs(coordination_scores[normal_indices].mean()) if len(normal_indices) > 0 else 0,
            abs(trust_drop[normal_indices].mean()) if len(normal_indices) > 0 else 0,
            malfunction_likelihood[normal_indices].mean() if len(normal_indices) > 0 else 0
        ]
        malf_metrics = [
            trust_variance[malfunctioning_indices].mean() if len(malfunctioning_indices) > 0 else 0,
            abs(coordination_scores[malfunctioning_indices].mean()) if len(malfunctioning_indices) > 0 else 0,
            abs(trust_drop[malfunctioning_indices].mean()) if len(malfunctioning_indices) > 0 else 0,
            malfunction_likelihood[malfunctioning_indices].mean() if len(malfunctioning_indices) > 0 else 0
        ]
        adv_metrics = [
            trust_variance[self.adversary_indices].mean() if len(self.adversary_indices) > 0 else 0,
            abs(coordination_scores[self.adversary_indices].mean()) if len(self.adversary_indices) > 0 else 0,
            abs(trust_drop[self.adversary_indices].mean()) if len(self.adversary_indices) > 0 else 0,
            malfunction_likelihood[self.adversary_indices].mean() if len(self.adversary_indices) > 0 else 0
        ]
        metric_labels = ['Variance', 'Coordination', 'Trust Drop', 'Likelihood']
        x = np.arange(len(metric_labels))
        width = 0.25
        ax6.bar(x - width, normal_metrics, width, label='Normal', color='#2ecc71', alpha=0.8, edgecolor='darkgreen', linewidth=1.2)
        ax6.bar(x, malf_metrics, width, label='Malfunctioning', color='#e67e22', alpha=0.8, edgecolor='darkorange', linewidth=1.2)
        ax6.bar(x + width, adv_metrics, width, label='Adversary', color='#e74c3c', alpha=0.85, edgecolor='darkred', linewidth=1.2)
        ax6.set_ylabel('Metric Value', fontsize=10)
        ax6.set_title('Average Metrics Comparison', fontsize=11, fontweight='bold', pad=10)
        ax6.set_xticks(x)
        ax6.set_xticklabels(metric_labels, fontsize=9)
        ax6.legend(fontsize=9, framealpha=0.9)
        ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax6.set_ylim(bottom=0)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/malfunction_triage_panel.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved malfunction triage panel to {output_dir}/malfunction_triage_panel.png")
    
    def save_results(self):
        """Save simulation results to files"""
        # Check for version-specific directory
        sim_version = os.environ.get('SIM_VERSION')
        if sim_version:
            output_dir = f"results/{self.scenario_name}/{sim_version}"
        else:
            output_dir = f"results/{self.scenario_name}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save trust evolution data (joint trust)
        pd.DataFrame(self.results['trust_evolution']).to_csv(
            f"{output_dir}/trust_evolution.csv", index=False
        )
        
        # Save horizontal and vertical trust evolution (needed for trust_interdependence analysis)
        if self.results.get('horizontal_trust') is not None:
            pd.DataFrame(self.results['horizontal_trust']).to_csv(
                f"{output_dir}/horizontal_trust_evolution.csv", index=False
            )
        if self.results.get('vertical_trust') is not None:
            pd.DataFrame(self.results['vertical_trust']).to_csv(
                f"{output_dir}/vertical_trust_evolution.csv", index=False
            )
        
        # Save adversary detection results
        detection_results = pd.DataFrame({
            'device_id': range(self.num_devices),
            'anomaly_scores': self.results['adversary_detection']['anomaly_scores'],
            'is_true_adversary': [i in self.adversary_indices for i in range(self.num_devices)],
            'is_detected_adversary': [i in self.results['adversary_detection']['detected_adversaries'] 
                                    for i in range(self.num_devices)]
        })
        detection_results.to_csv(f"{output_dir}/adversary_detection.csv", index=False)
        
        # Save attack timeline
        attack_timeline_df = []
        for t, timeline in enumerate(self.results['attack_timeline']):
            for event in timeline:
                event_record = {'time_step': t}
                event_record.update(event)
                attack_timeline_df.append(event_record)
        
        if attack_timeline_df:
            pd.DataFrame(attack_timeline_df).to_csv(f"{output_dir}/attack_timeline.csv", index=False)
        
        # Save summary statistics
        summary = {
            'scenario': self.scenario_name,
            'num_devices': self.num_devices,
            'num_time_steps': self.num_time_steps,
            'num_adversaries': self.num_adversaries,
            'adversary_ratio': self.adversary_ratio,
            'defense_precision': self.results['defense_performance']['precision'],
            'defense_recall': self.results['defense_performance']['recall'],
            'defense_f1_score': self.results['defense_performance']['f1_score'],
            'detection_precision': self.results['adversary_detection']['precision'],
            'detection_recall': self.results['adversary_detection']['recall'],
            'detection_f1_score': self.results['adversary_detection']['f1_score'],
            'auc_roc': self.results['adversary_detection']['auc_roc'],
            'auc_pr': self.results['adversary_detection']['auc_pr'],
            'detection_rate': self.results['adversary_detection']['detection_rate'],
            'network_connectivity': self.results['network_resilience']['network_connectivity'],
            'trust_degradation': self.results['network_resilience']['trust_degradation'],
            'normal_trust_avg': self.results['network_resilience']['normal_trust_avg'],
            'adversary_trust_avg': self.results['network_resilience']['adversary_trust_avg'],
            'final_trust_mean': np.mean(self.results['trust_evolution'][-1]),
            'timestamp': datetime.now().isoformat()
        }
        
        pd.DataFrame([summary]).to_csv(f"{output_dir}/simulation_summary.csv", index=False)
        
        # Save seed-specific JSON file for LaTeX export
        seed = self.seed if self.seed is not None else 0
        version_tag = os.environ.get('SIM_VERSION') or os.environ.get('FIG_VERSION')
        
        if version_tag:
            seed_json_path = f"{output_dir}/seed-{seed}.json"
            metrics_dict = {
                'scenario': self.scenario_name,
                'version': version_tag,
                'seed': int(seed) if str(seed).isdigit() else 0,
                'metrics': {
                    'auc_roc': summary.get('auc_roc', 0.0),
                    'auc_pr': summary.get('auc_pr', 0.0),
                    'detection_precision': summary.get('detection_precision', 0.0),
                    'detection_recall': summary.get('detection_recall', 0.0),
                    'detection_f1_score': summary.get('detection_f1_score', 0.0),
                    'detection_rate': summary.get('detection_rate', 0.0),
                    'network_connectivity': summary.get('network_connectivity', 0.0),
                    'trust_degradation': summary.get('trust_degradation', 0.0),
                    'normal_trust_avg': summary.get('normal_trust_avg', 0.0),
                    'adversary_trust_avg': summary.get('adversary_trust_avg', 0.0),
                    'final_trust_mean': summary.get('final_trust_mean', 0.0),
                    'num_devices': summary.get('num_devices', 0),
                    'num_time_steps': summary.get('num_time_steps', 0),
                    'num_adversaries': summary.get('num_adversaries', 0),
                    'adversary_ratio': summary.get('adversary_ratio', 0.0)
                }
            }
            
            # Also save detection data for aggregation (anomaly_scores, roc_curves, etc.)
            det = self.results.get('adversary_detection', {})
            if det:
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
                            'auc': roc_data.get('auc', 0.0)
                        }
                    if 'pr_curve' in roc_curves:
                        pr_data = roc_curves['pr_curve']
                        metrics_dict['roc_curves']['pr_curve'] = {
                            'precision': pr_data.get('precision', []).tolist() if isinstance(pr_data.get('precision'), np.ndarray) else pr_data.get('precision', []),
                            'recall': pr_data.get('recall', []).tolist() if isinstance(pr_data.get('recall'), np.ndarray) else pr_data.get('recall', []),
                            'auc': pr_data.get('auc', 0.0)
                        }
                
                # Save detection threshold
                metrics_dict['detection_threshold'] = det.get('detection_threshold', 0.4)
                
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
            
            # Save real_time_flags for deltaT spike overlays and collusion correlation heatmaps
            real_time_flags = self.results.get('real_time_flags', [])
            if real_time_flags:
                # Convert numpy arrays to lists for JSON serialization
                metrics_dict['real_time_flags'] = []
                for step_flags in real_time_flags:
                    if isinstance(step_flags, dict):
                        serialized_flags = {}
                        for key, value in step_flags.items():
                            if isinstance(value, np.ndarray):
                                serialized_flags[key] = value.tolist()
                            elif isinstance(value, (list, tuple)):
                                serialized_flags[key] = list(value)
                            else:
                                serialized_flags[key] = value
                        metrics_dict['real_time_flags'].append(serialized_flags)
                    else:
                        metrics_dict['real_time_flags'].append(step_flags)
            
            # Save ALL device type indices for aggregation and visualization
            if hasattr(self, 'normal_indices'):
                metrics_dict['normal_indices'] = self.normal_indices.tolist() if isinstance(self.normal_indices, np.ndarray) else list(self.normal_indices)
            if hasattr(self, 'malfunctioning_indices'):
                metrics_dict['malfunctioning_indices'] = self.malfunctioning_indices.tolist() if isinstance(self.malfunctioning_indices, np.ndarray) else list(self.malfunctioning_indices)
            if hasattr(self, 'adversary_indices'):
                metrics_dict['adversary_indices'] = self.adversary_indices.tolist() if isinstance(self.adversary_indices, np.ndarray) else list(self.adversary_indices)
            # S4-specific: save pure and malicious variants
            if hasattr(self, 'pure_adversary_indices'):
                metrics_dict['pure_adversary_indices'] = self.pure_adversary_indices.tolist() if isinstance(self.pure_adversary_indices, np.ndarray) else list(self.pure_adversary_indices)
            if hasattr(self, 'pure_malfunctioning_indices'):
                metrics_dict['pure_malfunctioning_indices'] = self.pure_malfunctioning_indices.tolist() if isinstance(self.pure_malfunctioning_indices, np.ndarray) else list(self.pure_malfunctioning_indices)
            if hasattr(self, 'malicious_malfunctioning_indices'):
                metrics_dict['malicious_malfunctioning_indices'] = self.malicious_malfunctioning_indices.tolist() if isinstance(self.malicious_malfunctioning_indices, np.ndarray) else list(self.malicious_malfunctioning_indices)
            
            # Save defense performance data
            defense_perf = self.results.get('defense_performance', {})
            if defense_perf:
                metrics_dict['defense_performance'] = {
                    'precision': defense_perf.get('precision', 0.0),
                    'recall': defense_perf.get('recall', 0.0),
                    'f1_score': defense_perf.get('f1_score', 0.0),
                    'true_positives': int(defense_perf.get('true_positives', 0)),
                    'false_positives': int(defense_perf.get('false_positives', 0)),
                    'true_negatives': int(defense_perf.get('true_negatives', 0)),
                    'false_negatives': int(defense_perf.get('false_negatives', 0))
                }
            
            # Save network resilience data for aggregation
            network_resilience = self.results.get('network_resilience', {})
            if network_resilience:
                metrics_dict['network_resilience'] = {
                    'network_connectivity': network_resilience.get('network_connectivity', 0.0),
                    'trust_degradation': network_resilience.get('trust_degradation', 0.0),
                    'normal_trust_avg': network_resilience.get('normal_trust_avg', 0.0),
                    'adversary_trust_avg': network_resilience.get('adversary_trust_avg', 0.0),
                    'trust_separation': network_resilience.get('trust_separation', 0.0)
                }
            
            with open(seed_json_path, 'w') as f:
                json.dump(metrics_dict, f, indent=2)
            logger.info(f"Saved seed JSON to {seed_json_path}")
        
        logger.info(f"Results saved to {output_dir}")
    
    def _aggregate_detection_data_from_all_seeds(self, version_tag: str, seed_start: int, total_seeds: int) -> Optional[Dict[str, Any]]:
        """
        Aggregate detection and defense data from all seed JSON files.
        Uses the visualization module's aggregation function.
        
        Args:
            version_tag: Version tag to locate seed JSON files
            seed_start: Starting seed number
            total_seeds: Total number of seeds to aggregate
            
        Returns:
            Dictionary with aggregated adversary_detection and defense_performance data,
            or None if aggregation fails
        """
        from visualization.result_aggregation import aggregate_s4_detection_data
        
        return aggregate_s4_detection_data(version_tag, self.scenario_name, seed_start, total_seeds, self.num_devices)
    
    def _aggregate_detection_data_from_all_seeds_old(self, version_tag: str, total_seeds: int) -> Optional[Dict[str, Any]]:
        """
        Aggregate detection and defense data from all seed JSON files.
        
        Args:
            version_tag: Version tag to locate seed JSON files
            total_seeds: Total number of seeds to aggregate
            
        Returns:
            Dictionary with aggregated adversary_detection and defense_performance data,
            or None if aggregation fails
        """
        import json
        from pathlib import Path
        from typing import Optional, Dict, Any
        
        try:
            # Determine seed range from self.seed or environment fallback
            current_seed = self.seed if self.seed is not None else 1001
            seed_start_env = os.environ.get('SEED_START')
            if seed_start_env:
                seed_start = int(seed_start_env)
            else:
                # Back-calculate from current seed
                seed_start = current_seed - (total_seeds - 1)
            
            version_dir = Path(f"results/{self.scenario_name}/{version_tag}")
            if not version_dir.exists():
                logger.warning(f"Version directory not found: {version_dir}")
                return None
            
            all_anomaly_scores = []
            all_ground_truth = []
            all_roc_curves = []
            all_pr_curves = []
            all_thresholds = []
            all_defense_perf = []
            
            # Load data from all seeds
            for seed_num in range(seed_start, seed_start + total_seeds):
                seed_file = version_dir / f"seed-{seed_num}.json"
                csv_file = version_dir / f"adversary_detection_seed_{seed_num}.csv"
                
                # Try to load from JSON first, then fall back to CSV if JSON doesn't have anomaly_scores
                scores = None
                ground_truth = None
                threshold = None
                roc_data = None
                pr_data = None
                defense_perf = None
                
                # Load from JSON
                if seed_file.exists():
                    try:
                        with open(seed_file, 'r') as f:
                            seed_data = json.load(f)
                        
                        # Extract anomaly scores
                        if 'anomaly_scores' in seed_data:
                            scores = np.array(seed_data['anomaly_scores'])
                        
                        # Extract ground truth
                        if 'adversary_indices' in seed_data:
                            adv_indices = np.array(seed_data['adversary_indices'])
                            if scores is not None:
                                ground_truth = np.zeros(len(scores), dtype=bool)
                                ground_truth[adv_indices] = True
                        
                        # Extract ROC curves
                        if 'roc_curves' in seed_data:
                            roc_data = seed_data['roc_curves']
                        
                        # Extract threshold
                        if 'detection_threshold' in seed_data:
                            threshold = seed_data['detection_threshold']
                        
                        # Extract defense performance
                        if 'defense_performance' in seed_data:
                            defense_perf = seed_data['defense_performance']
                    except Exception as e:
                        logger.warning(f"Failed to load seed {seed_num} JSON: {e}")
                
                # Fall back to CSV if JSON doesn't have anomaly_scores
                if scores is None and csv_file.exists():
                    try:
                        import pandas as pd
                        df = pd.read_csv(csv_file)
                        if 'anomaly_scores' in df.columns:
                            scores = df['anomaly_scores'].values
                        if 'is_true_adversary' in df.columns:
                            ground_truth = df['is_true_adversary'].values.astype(bool)
                    except Exception as e:
                        logger.warning(f"Failed to load seed {seed_num} CSV: {e}")
                
                # If still no scores, try the main CSV file (last seed's data) - only for last seed
                # Note: This will only give us one seed's data, not aggregated
                if scores is None:
                    main_csv = version_dir / "adversary_detection.csv"
                    if main_csv.exists() and seed_num == seed_start + total_seeds - 1:
                        try:
                            import pandas as pd
                            df = pd.read_csv(main_csv)
                            if 'anomaly_scores' in df.columns:
                                scores = df['anomaly_scores'].values
                            if 'is_true_adversary' in df.columns:
                                ground_truth = df['is_true_adversary'].values.astype(bool)
                            logger.info(f"Loaded detection data from main CSV for seed {seed_num} (single seed, not aggregated)")
                        except Exception as e:
                            logger.warning(f"Failed to load main CSV: {e}")
                
                if scores is not None:
                    all_anomaly_scores.append(scores)
                if ground_truth is not None:
                    all_ground_truth.append(ground_truth)
                if roc_data and 'roc_curve' in roc_data:
                    all_roc_curves.append(roc_data['roc_curve'])
                if roc_data and 'pr_curve' in roc_data:
                    all_pr_curves.append(roc_data['pr_curve'])
                if threshold is not None:
                    all_thresholds.append(threshold)
                if defense_perf is not None:
                    all_defense_perf.append(defense_perf)
            
            if len(all_anomaly_scores) == 0:
                logger.warning("No anomaly scores found in any seed files or CSV files")
                logger.warning("Note: S4 seed JSON files created before aggregation feature was added don't contain anomaly_scores.")
                logger.warning("To get aggregated results, re-run the simulation to save detection data to JSON files.")
                return None
            
            # Aggregate: average anomaly scores across seeds
            aggregated_scores = np.mean(all_anomaly_scores, axis=0)
            
            # Ground truth: majority vote
            if len(all_ground_truth) > 0:
                min_length = min(len(gt) for gt in all_ground_truth)
                all_ground_truth_aligned = [gt[:min_length] for gt in all_ground_truth]
                aggregated_ground_truth = np.mean(all_ground_truth_aligned, axis=0) > 0.5
            else:
                aggregated_ground_truth = np.zeros(self.num_devices, dtype=bool)
                if hasattr(self, 'adversary_indices'):
                    aggregated_ground_truth[self.adversary_indices] = True
            
            # Aggregate ROC curves: average FPR/TPR and Precision/Recall
            aggregated_roc_curve = None
            aggregated_pr_curve = None
            if len(all_roc_curves) > 0:
                # Interpolate ROC curves to common FPR points
                from scipy.interpolate import interp1d
                fpr_common = np.linspace(0, 1, 100)
                tpr_values = []
                for roc in all_roc_curves:
                    fpr = np.array(roc.get('fpr', []))
                    tpr = np.array(roc.get('tpr', []))
                    if len(fpr) > 1 and len(tpr) > 1:
                        interp = interp1d(fpr, tpr, kind='linear', bounds_error=False, fill_value=(0, 1))
                        tpr_interp = interp(fpr_common)
                        tpr_values.append(tpr_interp)
                
                if tpr_values:
                    tpr_mean = np.mean(tpr_values, axis=0)
                    from sklearn.metrics import auc
                    roc_auc = auc(fpr_common, tpr_mean)
                    aggregated_roc_curve = {
                        'fpr': fpr_common.tolist(),
                        'tpr': tpr_mean.tolist(),
                        'auc': float(roc_auc)
                    }
            
            if len(all_pr_curves) > 0:
                # Interpolate PR curves to common recall points
                from scipy.interpolate import interp1d
                recall_common = np.linspace(0, 1, 100)
                precision_values = []
                for pr in all_pr_curves:
                    recall = np.array(pr.get('recall', []))
                    precision = np.array(pr.get('precision', []))
                    if len(recall) > 1 and len(precision) > 1:
                        interp = interp1d(recall, precision, kind='linear', bounds_error=False, fill_value=(0, 0))
                        precision_interp = interp(recall_common)
                        precision_values.append(precision_interp)
                
                if precision_values:
                    precision_mean = np.mean(precision_values, axis=0)
                    from sklearn.metrics import auc
                    pr_auc = auc(recall_common, precision_mean)
                    aggregated_pr_curve = {
                        'recall': recall_common.tolist(),
                        'precision': precision_mean.tolist(),
                        'auc': float(pr_auc)
                    }
            
            # Compute aggregated metrics from aggregated scores
            aggregated_threshold = np.mean(all_thresholds) if len(all_thresholds) > 0 else 0.4
            y_pred = (aggregated_scores >= aggregated_threshold)
            y_true = aggregated_ground_truth.astype(int)
            
            tp = int(np.sum(y_pred & y_true))
            fp = int(np.sum(y_pred & ~aggregated_ground_truth))
            tn = int(np.sum(~y_pred & ~aggregated_ground_truth))
            fn = int(np.sum(~y_pred & aggregated_ground_truth))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            # Compute AUCs from aggregated scores
            from sklearn.metrics import roc_curve, precision_recall_curve, auc
            fpr, tpr, _ = roc_curve(aggregated_ground_truth, aggregated_scores)
            roc_auc = auc(fpr, tpr)
            prec, rec, _ = precision_recall_curve(aggregated_ground_truth, aggregated_scores)
            pr_auc = auc(rec, prec)
            
            aggregated_detection = {
                'anomaly_scores': aggregated_scores,
                'detected_adversaries': np.where(y_pred)[0].tolist(),
                'true_adversaries': np.where(aggregated_ground_truth)[0].tolist(),
                'detection_threshold': float(aggregated_threshold),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'auc_roc': float(roc_auc),
                'auc_pr': float(pr_auc),
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn,
                'roc_curves': {}
            }
            
            if aggregated_roc_curve:
                aggregated_detection['roc_curves']['roc_curve'] = aggregated_roc_curve
            if aggregated_pr_curve:
                aggregated_detection['roc_curves']['pr_curve'] = aggregated_pr_curve
            
            # Aggregate defense performance
            aggregated_defense = None
            if len(all_defense_perf) > 0:
                defense_precision = np.mean([d.get('precision', 0.0) for d in all_defense_perf])
                defense_recall = np.mean([d.get('recall', 0.0) for d in all_defense_perf])
                defense_f1 = np.mean([d.get('f1_score', 0.0) for d in all_defense_perf])
                defense_tp = int(np.mean([d.get('true_positives', 0) for d in all_defense_perf]))
                defense_fp = int(np.mean([d.get('false_positives', 0) for d in all_defense_perf]))
                defense_tn = int(np.mean([d.get('true_negatives', 0) for d in all_defense_perf]))
                defense_fn = int(np.mean([d.get('false_negatives', 0) for d in all_defense_perf]))
                
                aggregated_defense = {
                    'precision': float(defense_precision),
                    'recall': float(defense_recall),
                    'f1_score': float(defense_f1),
                    'true_positives': defense_tp,
                    'false_positives': defense_fp,
                    'true_negatives': defense_tn,
                    'false_negatives': defense_fn
                }
            
            logger.info(f"Successfully aggregated {len(all_anomaly_scores)} seeds")
            
            return {
                'adversary_detection': aggregated_detection,
                'defense_performance': aggregated_defense or self.results.get('defense_performance', {})
            }
        
        except Exception as e:
            logger.error(f"Failed to aggregate detection data: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run_simulation(self):
        """Run the complete adversarial trust simulation"""
        logger.info(f"Starting {self.scenario_name} simulation...")
        
        try:
            # Step 1: Generate synthetic data
            logger.info("Step 1: Generating synthetic data...")
            self.generate_synthetic_data()
            logger.info("✓ Synthetic data generation completed")
            
            # Step 2: Simulate adversarial evolution
            logger.info("Step 2: Simulating adversarial evolution...")
            self.simulate_adversarial_evolution()
            logger.info("✓ Adversarial simulation completed")
            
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
            print(f"S4 - ADVERSARIAL SIMULATION SUMMARY")
            print(f"{'='*60}")
            print(f"Devices: {self.num_devices}")
            print(f"Time Steps: {self.num_time_steps}")
            print(f"Adversaries: {self.num_adversaries} ({self.adversary_ratio:.1%})")
            print(f"Attack Types: {', '.join(self.attack_types)}")
            print(f"Defense Performance:")
            print(f"  - Precision: {self.results['defense_performance']['precision']:.3f}")
            print(f"  - Recall: {self.results['defense_performance']['recall']:.3f}")
            print(f"  - F1-Score: {self.results['defense_performance']['f1_score']:.3f}")
            print(f"Adversary Detection:")
            print(f"  - Precision: {self.results['adversary_detection']['precision']:.3f}")
            print(f"  - Recall: {self.results['adversary_detection']['recall']:.3f}")
            print(f"  - F1-Score: {self.results['adversary_detection']['f1_score']:.3f}")
            print(f"  - AUC-ROC: {self.results['adversary_detection']['auc_roc']:.3f}")
            print(f"  - AUC-PR: {self.results['adversary_detection']['auc_pr']:.3f}")
            print(f"  - Detection Rate: {self.results['adversary_detection']['detection_rate']:.1%}")
            print(f"Network Resilience:")
            print(f"  - Connectivity: {self.results['network_resilience']['network_connectivity']:.3f}")
            print(f"  - Normal Trust Avg: {self.results['network_resilience']['normal_trust_avg']:.3f}")
            print(f"  - Adversary Trust Avg: {self.results['network_resilience']['adversary_trust_avg']:.3f}")
            print(f"{'='*60}")
            
            return True
            
        except Exception as e:
            logger.error(f"Simulation failed: {str(e)}", exc_info=True)
            print(f"\n❌ Simulation failed with error: {str(e)}")
            print("Check the logs for more details.")
            return False

def main():
    """Main function to run S4 - Adversarial Simulation"""
    
    # Detect mode from environment variables
    quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
    
    # Create a configuration instance
    config = SimulationConfig(quick_mode=quick_mode)
    
    # Create and run simulation
    sim = AdversarialSimulation(config=config)
    success = sim.run_simulation()
    
    if success:
        print("\n✅ S4 - Adversarial Simulation completed successfully!")
    else:
        print("\n❌ S4 - Adversarial Simulation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 