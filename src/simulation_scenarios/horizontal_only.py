#!/usr/bin/env python3
"""
S1 - HorizontalOnlySim: Horizontal Trust Simulation
This scenario focuses on peer-to-peer trust relationships without vertical infrastructure trust.
It evaluates horizontal trust propagation using CRF-based approaches.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix
from datetime import datetime
import logging
import time
from typing import Optional, Dict

# Set up paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import configuration and utilities
from config import SimulationConfig

# Import trust computation modules
from trust_computation.crf_horizontal_trust import HorizontalTrustComputation
from simulation_data.copula_data_generator import TrueCopulaDataGenerator
from trust_computation.learn_crf_potentials import learn_node_potentials

# Import extracted utility modules
from simulation_data import ServiceQualityGenerator
from simulation_scenarios.network_analysis import create_infrastructure_clusters, calculate_device_centrality, calculate_network_stress, get_peer_neighbors
from adversary_detection import AttackExecutor
from visualization import TrustEvolutionPlotter, TrustCorrelationPlotter, TrustNetworkPlotter, DetectionPlotter, MalfunctionTriagePlotter
from simulation_scenarios.data_io import ResultsSaver, DataConverter

# Import trust computation and detection modules
from trust_computation.horizontal_trust_evolution import HorizontalTrustEvolution
from adversary_detection.horizontal_detection import HorizontalAdversaryDetection

# Set up logging
from utils.logging_config import get_logger
from simulation_scenarios.behavior_observation import BehaviorObserver
logger = get_logger('HorizontalOnlySimulation')

def log_progress(step, total_steps, description="", start_time=None):
    """Log progress with percentage and time estimates"""
    percentage = (step / total_steps) * 100
    if start_time:
        elapsed = time.time() - start_time
        if step > 0:
            estimated_total = elapsed * (total_steps / step)
            remaining = estimated_total - elapsed
            logger.info(f"Progress: {percentage:.1f}% ({step}/{total_steps}) - {description} - ETA: {remaining:.1f}s")
        else:
            logger.info(f"Progress: {percentage:.1f}% ({step}/{total_steps}) - {description}")
    else:
        logger.info(f"Progress: {percentage:.1f}% ({step}/{total_steps}) - {description}")

class HorizontalOnlySimulation:
    """S1 - Horizontal Only Trust Simulation"""
    
    def __init__(self, config: SimulationConfig, seed=None, frozen_input_dir=None):
        """Initializes the simulation with a configuration object.

        Args:
            config: Simulation configuration object
            seed: Random seed for reproducibility (optional)
            frozen_input_dir: Optional directory containing a frozen input
                snapshot (``S1_seed-<seed>_inputs.json``) to replay instead of
                regenerating inputs from the seed.
        """
        self.config = config
        self.frozen_input_dir = frozen_input_dir
        # Tier-3 evidence defaults (single source of truth for missing fields)
        self.evidence_defaults = getattr(config, 'evidence_defaults', None) or load_evidence_defaults()
        self.num_devices = self.config.num_devices
        self.num_time_steps = self.config.num_time_steps
        self.scenario_name = "S1_HorizontalOnly"
        self.seed = seed
        
        # Results storage
        self.results = {
            'trust_matrix': None,
            'trust_evolution': None,
            'device_categories': None,
            'adversary_detection': None
        }
        
        # Initialize behavior observer for behavior-based trust computation
        self.behavior_observer = BehaviorObserver(self.config, self.num_devices)
        
        # Initialize trust computation and detection modules
        self.trust_evolution = HorizontalTrustEvolution(
            self.config, self.behavior_observer, self.num_devices, self.num_time_steps
        )

        # T5.1: shared evidence store (outcomes, ratings, neighbour feedback).
        from simulation_scenarios.evidence_records import EvidenceStore
        self.evidence_store = EvidenceStore(
            self.num_devices, window=20, seed=self.seed if self.seed is not None else 0
        )
        self.trust_evolution.attach_evidence_store(self.evidence_store)

        self.adversary_detector = HorizontalAdversaryDetection(self.config, self.num_devices)
        
        mode_str = "QUICK MODE" if self.config.quick_mode else "FULL MODE"
        logger.info(f"Initialized {self.scenario_name} simulation with {self.num_devices} devices ({mode_str})")
    
    def _load_frozen_inputs(self):
        """Load device/infrastructure/service-quality data and cohort indices
        from a frozen input snapshot so the run replays the exact inputs."""
        import json
        from simulation_scenarios.frozen_inputs import load_frozen, frozen_path
        path = frozen_path(self.frozen_input_dir, "S1", self.seed)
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
        # If derived arrays weren't captured, rebuild them deterministically from
        # the frozen device_data + seed (same generator configuration as generation).
        if self.trust_relationships is None or self.trust_timeseries is None:
            try:
                from simulation_data.copula_data_generator import TrueCopulaDataGenerator
                gen = TrueCopulaDataGenerator(self.config, seed=self.seed)
                if self.trust_relationships is None:
                    self.trust_relationships = gen.generate_horizontal_relationships(self.device_data)
                if self.trust_timeseries is None:
                    self.trust_timeseries = gen.generate_trust_timeseries(self.device_data, self.num_time_steps)
                logger.info("Rebuilt derived trust structures for frozen S1 replay")
            except Exception as exc:
                logger.warning(f"Could not rebuild derived S1 structures: {exc}")
        if data.get("normal_indices") is not None:
            self.normal_indices = np.asarray(data["normal_indices"], dtype=int)
        if data.get("malfunctioning_indices") is not None:
            self.malfunctioning_indices = np.asarray(data["malfunctioning_indices"], dtype=int)
        if data.get("adversary_indices") is not None:
            self.adversary_indices = np.asarray(data["adversary_indices"], dtype=int)
        # ensure QoS arrays are numpy (JSON round-trip yields lists)
        if isinstance(self.service_quality_data, dict):
            self.service_quality_data = {
                k: (np.asarray(v) if isinstance(v, (list, tuple)) else v)
                for k, v in self.service_quality_data.items()
            }
        logger.info(f"Loaded frozen S1 inputs from {path} ({len(self.device_data)} devices)")

    def generate_synthetic_data(self):
        """Generate synthetic trust data for horizontal simulation (or load frozen)."""
        if self.frozen_input_dir:
            logger.info(f"Loading frozen inputs from {self.frozen_input_dir}")
            self._load_frozen_inputs()
            return
        logger.info("Generating synthetic data for horizontal trust simulation...")
        start_time = time.time()
        
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)

        # T6.1: R1 causal order. The sequence below is deliberate:
        #   seed -> device attributes -> service binding -> device categories
        #        -> dependency relationships -> latent trust prior
        #        -> behavioural interaction outcomes -> QoS observation
        # Categories are assigned BEFORE any trust series or QoS is produced, so
        # that the behavioural mechanism can condition on them, and so that no
        # downstream quantity can be accused of encoding the labels implicitly.

        # Step 1: Generate device data (copula attributes)
        log_progress(1, 5, "Generating device data", start_time)
        device_data = generator.generate_device_data(self.num_devices)

        # Step 2: service type + requester's QoS requirement vector (T1.1).
        from simulation_scenarios.evidence_scaffold import annotate_devices
        annotate_devices(self.config, device_data, seed=self.seed)
        self.device_data = device_data

        # Step 3: device categories (malfunctioning cohort selection).
        self._initialize_device_categories()

        # Step 3b: behaviour profiles (P1/P3). Latent behaviour + attributable
        # outcome evidence. This is the ONLY behavioural evidence the
        # horizontal channel consumes; infrastructure metrics never enter it.
        from simulation_data.behaviour_profile import annotate_devices_with_behaviour
        device_classes = {}
        for i in getattr(self, "normal_indices", []):
            device_classes[self.device_data[i]["device_id"]] = "normal"
        for i in getattr(self, "malfunctioning_indices", []):
            device_classes[self.device_data[i]["device_id"]] = "malfunctioning"
        self.behaviour_profiles = annotate_devices_with_behaviour(
            self.device_data, device_classes, seed=self.seed
        )

        # Step 4: dependency relationships between devices.
        log_progress(2, 5, "Generating horizontal relationships", start_time)
        trust_relationships = generator.generate_horizontal_relationships(device_data)
        self.trust_relationships = trust_relationships

        # Step 5: latent trust prior (mean-reverting; used only as the initial
        # state by T2.3, never as an inference input).
        log_progress(3, 5, "Generating trust prior", start_time)
        trust_timeseries = generator.generate_trust_timeseries(
            device_data, self.num_time_steps
        )
        self.trust_timeseries = trust_timeseries

        # Step 6: QoS observation, conditioned on the categories assigned above.
        log_progress(4, 5, "Generating service quality data", start_time)
        self.generate_service_quality_data()

        log_progress(5, 5, "Data generation completed", start_time)

        # T6.3: label-blindness guard. No inference input may be derived from
        # the cohort indices; the check is cheap and catches regressions.
        from simulation_scenarios.evidence_scaffold import assert_label_blind
        assert_label_blind(self.device_data, context=self.scenario_name)
        
        logger.info(f"Generated data for {len(device_data)} devices")

    def _initialize_device_categories(self):
        """Assign evaluation cohorts before generating cohort-specific observations.
        
        Sequential assignment: normal devices first (indices 0..N_normal-1),
        then malfunctioning (N_normal..N_normal+N_malf-1), then adversary (last).
        This ensures consistent clustering in visualizations.
        """
        malf_config = getattr(self.config, 'malfunctioning_device_config', {})
        scenario_overrides = malf_config.get('scenario_overrides', {})
        s1_override = scenario_overrides.get('S1', {})
        adversary_ratio = s1_override.get('adversary_ratio', self.evidence_defaults.get('malfunction','malfunctioning_ratio'))
        num_adversaries = int(self.num_devices * adversary_ratio)
        if adversary_ratio > 0 and num_adversaries == 0 and self.num_devices > 0:
            num_adversaries = 1

        malfunctioning_ratio = s1_override.get(
            'malfunctioning_ratio',
            malf_config.get('malfunctioning_ratio', self.evidence_defaults.get('malfunction','malfunctioning_ratio')),
        )
        num_malfunctioning = int(self.num_devices * malfunctioning_ratio)

        # Sequential assignment: normal -> malfunctioning -> adversary
        num_normal = self.num_devices - num_malfunctioning - num_adversaries
        self.normal_indices = np.arange(num_normal, dtype=int)
        self.malfunctioning_indices = np.arange(num_normal, num_normal + num_malfunctioning, dtype=int)
        self.adversary_indices = np.arange(num_normal + num_malfunctioning, self.num_devices, dtype=int)
    
    def generate_service_quality_data(self):
        """Generate service quality metrics with malfunction device degradation"""
        qos_generator = ServiceQualityGenerator(self.config, self.num_devices)
        service_quality = qos_generator.generate_base_service_quality()
        
        # Apply adversary QoS degradation if adversaries exist
        if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
            # S1-specific: More aggressive degradation for adversaries
            for adv_idx in self.adversary_indices:
                service_quality['latency'][adv_idx] += np.random.uniform(40, 90)
                service_quality['availability'][adv_idx] *= np.random.uniform(0.80, 0.92)
                service_quality['throughput'][adv_idx] *= np.random.uniform(0.75, 0.88)
                service_quality['latency'][adv_idx] = min(200, service_quality['latency'][adv_idx])
                service_quality['availability'][adv_idx] = max(0.5, service_quality['availability'][adv_idx])
                service_quality['throughput'][adv_idx] = max(30, service_quality['throughput'][adv_idx])
        
        # Apply malfunctioning QoS degradation
        if hasattr(self, 'malfunctioning_indices') and len(self.malfunctioning_indices) > 0:
            # S1-specific: More aggressive malfunction degradation
            malf_config = getattr(self.config, 'malfunctioning_device_config', {})
            malf_modes = malf_config.get('malfunction_modes', {})
            for malf_idx in self.malfunctioning_indices:
                mode_choice = np.random.rand()
                if mode_choice < malf_modes.get('dropout', {}).get('probability', self.evidence_defaults.get('malfunction','probability')):
                    severity = np.random.uniform(0.2, 0.5)
                    service_quality['availability'][malf_idx] *= (1 - severity)
                    service_quality['availability'][malf_idx] = max(0.3, service_quality['availability'][malf_idx])
                elif mode_choice < (malf_modes.get('dropout', {}).get('probability', self.evidence_defaults.get('malfunction','probability')) + 
                                   malf_modes.get('noisy_latency', {}).get('probability', self.evidence_defaults.get('malfunction','probability'))):
                    latency_increase = np.random.uniform(100, 250)
                    service_quality['latency'][malf_idx] += latency_increase
                    service_quality['latency'][malf_idx] = min(300, service_quality['latency'][malf_idx])
                else:
                    degradation = np.random.uniform(0.3, 0.7)
                    service_quality['throughput'][malf_idx] *= (1 - degradation)
                    service_quality['throughput'][malf_idx] = max(20, service_quality['throughput'][malf_idx])
        
        # Clip values
        service_quality['latency'] = np.clip(service_quality['latency'], 10, 300)
        service_quality['availability'] = np.clip(service_quality['availability'], 0.3, 1.0)
        service_quality['throughput'] = np.clip(service_quality['throughput'], 10, 500)
        
        self.service_quality_data = service_quality
        logger.info(f"Generated service quality data for {self.num_devices} devices")
    
    def compute_horizontal_trust(self):
        """Compute horizontal trust using CRF approach"""
        logger.info("Computing horizontal trust relationships...")
        start_time = time.time()
        
        # Step 1: Initialize horizontal trust computation
        log_progress(1, 4, "Initializing trust computation", start_time)
        htc = HorizontalTrustComputation(evidence_defaults=self.evidence_defaults)
        
        # Step 2: Compute peer-to-peer trust
        log_progress(2, 4, "Computing peer-to-peer trust", start_time)

        # T5.5: supply the three new node-potential signals from the evidence
        # store and the requirement-relative quality, so the CRF is not left
        # inferring them from static attributes.
        htc.supply_evidence_signals(
            evidence_store=getattr(self, 'evidence_store', None),
            behavior_observer=self.behavior_observer,
            service_quality_data=getattr(self, 'service_quality_data', None),
        )

        trust_matrix = htc.compute_peer_trust(
            self.device_data, 
            self.trust_relationships
        )
        
        # Step 3: Compute MEC-to-MEC trust
        log_progress(3, 4, "Computing MEC-to-MEC trust", start_time)
        mec_trust = htc.compute_infrastructure_peer_trust(
            num_mec_nodes=self.config.num_mec_servers
        )
        
        # Step 4: Use efficient CRF computation that preserves academic rigor
        log_progress(4, 4, "Running efficient CRF computation", start_time)
        if self.config.quick_mode:
            logger.info("QUICK MODE: Using minimal CRF computation for verification")
            # Create minimal CRF relationships for quick mode
            crf_relationships = []
            for i in range(min(10, self.num_devices)):
                crf_relationships.append({
                    'source_device': f'device_{i}',
                    'target_device': f'device_{(i+1) % self.num_devices}',
                    'horizontal_trust': np.random.uniform(0.5, 0.9),
                    'relationship_type': 'peer',
                    'computation_method': 'quick_mode_minimal'
                })
        else:
            # Use efficient CRF computation that maintains academic rigor
            logger.info("FULL MODE: Running academically rigorous efficient CRF computation")
            try:
                from trust_computation.efficient_crf_horizontal_trust import compute_efficient_crf_horizontal_trust
                crf_relationships = compute_efficient_crf_horizontal_trust(
                    max_devices=self.num_devices, 
                    k_neighbors=10  # k-nearest neighbors for O(n×k) complexity
                )
                if crf_relationships is None or len(crf_relationships) == 0:
                    logger.warning("Efficient CRF computation returned no results, using fallback")
                    crf_relationships = []
            except Exception as e:
                logger.warning(f"Efficient CRF computation failed: {e}, using fallback")
                crf_relationships = []
        
        self.results['trust_matrix'] = trust_matrix
        self.results['mec_trust'] = mec_trust
        self.results['crf_relationships'] = crf_relationships
        
        logger.info("Horizontal trust computation completed")
    
    def simulate_trust_evolution(self):
        """Simulate trust evolution over time with horizontal propagation only"""
        logger.info("Simulating trust evolution with improved parameters...")
        start_time = time.time()
        
        # IMPROVEMENT 1: Diverse Trust Initialization
        logger.info("Initializing diverse trust values...")
        
        num_adversaries = len(self.adversary_indices)
        num_malfunctioning = len(self.malfunctioning_indices)
        num_normal = len(self.normal_indices)
        
        # Initialize trust based on initialization policy
        current_trust = np.zeros(self.num_devices)
        
        # Check if uniform initialization is requested (Tier 2 - Research)
        # For S1, check if config has initialization policy
        init_mode = 'unbiased_random'  # Default to unbiased_random (no device-type bias)
        uniform_value = 0.50
        init_range = [0.4, 0.6]  # Default range for unbiased random
        
        if hasattr(self.config, 'joint_trust_scenario_config'):
            init_policy = self.config.joint_trust_scenario_config.get('initialization_policy', {})
            init_mode = init_policy.get('devices', 'unbiased_random')
            uniform_value = init_policy.get('uniform_value', self.evidence_defaults.get('malfunction','uniform_value'))
            init_range = init_policy.get('initial_trust_range', [0.4, 0.6])
        
        if init_mode == 'copula_prior':
            # T2.3: start from the copula-derived prior (mean-reverting series),
            # so the initial state is consistent with the validated dependence
            # structure rather than an arbitrary constant.
            prior = self.trust_evolution.initialize_from(self.trust_timeseries[0])
            if prior is not None:
                current_trust = prior
            else:
                current_trust[:] = uniform_value
            logger.info(
                f"Copula-prior initialization: mean={current_trust.mean():.3f}"
                f"±{current_trust.std():.3f}"
            )
            logger.info(f"  Normal: {num_normal}, Malfunctioning: {num_malfunctioning}, Adversary: {num_adversaries}")
        elif init_mode == 'uniform':
            # Zero-knowledge baseline: all devices start at uniform trust
            current_trust[:] = uniform_value
            logger.info(f"Uniform initialization: all {self.num_devices} devices start at trust={uniform_value}")
            logger.info(f"  Normal: {num_normal}, Malfunctioning: {num_malfunctioning}, Adversary: {num_adversaries}")
        elif init_mode == 'unbiased_random':
            # Unbiased random initialization: all devices from same distribution (no device-type bias)
            init_range = init_policy.get('initial_trust_range', [0.4, 0.6])
            current_trust[:] = np.random.uniform(init_range[0], init_range[1], self.num_devices)
            logger.info(f"Unbiased random initialization: all {self.num_devices} devices from range [{init_range[0]}, {init_range[1]}]")
            logger.info(f"  Mean trust: {current_trust.mean():.3f}±{current_trust.std():.3f}")
            logger.info(f"  Normal: {num_normal}, Malfunctioning: {num_malfunctioning}, Adversary: {num_adversaries}")
        else:
            # Unknown mode name. Fail loudly: silently falling through to the
            # legacy differential initialization would seed trust from the
            # cohort labels, which is exactly the bias the other modes avoid.
            raise ValueError(
                f"Unknown initialization_policy.devices value {init_mode!r}. "
                "Expected one of: 'copula_prior', 'uniform', 'unbiased_random'."
            )
        
        trust_evolution = []
        
        for t in range(self.num_time_steps):
            log_progress(t + 1, self.num_time_steps, f"Time step {t+1}", start_time)
            
            # MANUSCRIPT COMPLIANCE: Update service quality data to maintain persistent poor QoS
            # "Malfunctioning devices inject random QoS perturbations" - these should persist throughout simulation
            # "Adversaries show gradual decline" - attacks cause persistent QoS degradation
            if hasattr(self, 'service_quality_data') and self.service_quality_data is not None:
                # Update QoS for adversaries to maintain attack-induced degradation
                # Attacks cause persistent QoS degradation, leading to gradual trust decline
                # CRITICAL: Maintain consistent poor QoS to prevent trust overshoots
                if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
                    for adv_idx in self.adversary_indices:
                        # Apply attack-induced QoS degradation (jamming, byzantine, etc.)
                        # Gradual degradation over time (manuscript: "gradual decline")
                        # More frequent degradation to maintain consistent poor QoS
                        if np.random.rand() < 0.25:  # 25% chance of attack-induced degradation per step (increased from 20%)
                            attack_type = np.random.rand()
                            if attack_type < 0.4:
                                # Latency attack (jamming)
                                self.service_quality_data['latency'][adv_idx] += np.random.uniform(5, 25)  # Increased from 5-20
                                self.service_quality_data['latency'][adv_idx] = min(200, self.service_quality_data['latency'][adv_idx])
                            elif attack_type < 0.7:
                                # Availability attack
                                self.service_quality_data['availability'][adv_idx] *= np.random.uniform(0.93, 1.0)  # Slightly more degradation
                                self.service_quality_data['availability'][adv_idx] = max(0.5, self.service_quality_data['availability'][adv_idx])
                            else:
                                # Throughput attack
                                self.service_quality_data['throughput'][adv_idx] *= np.random.uniform(0.88, 1.0)  # Increased degradation
                                self.service_quality_data['throughput'][adv_idx] = max(30, self.service_quality_data['throughput'][adv_idx])
                        
                        # MANUSCRIPT COMPLIANCE: Ensure QoS stays degraded to prevent trust overshoots
                        # Periodically check and maintain minimum degradation
                        if t % 10 == 0:  # Every 10 steps, ensure QoS is still degraded
                            qos_metrics = self.behavior_observer.compute_qos_metrics(adv_idx, self.service_quality_data)
                            overall_qos = qos_metrics['overall_qos']
                            if overall_qos > 0.65:  # QoS recovered too much - reapply degradation
                                # Reapply moderate degradation
                                self.service_quality_data['latency'][adv_idx] += np.random.uniform(10, 30)
                                self.service_quality_data['latency'][adv_idx] = min(200, self.service_quality_data['latency'][adv_idx])
                                self.service_quality_data['availability'][adv_idx] *= np.random.uniform(0.90, 0.95)
                                self.service_quality_data['availability'][adv_idx] = max(0.5, self.service_quality_data['availability'][adv_idx])
                                self.service_quality_data['throughput'][adv_idx] *= np.random.uniform(0.85, 0.92)
                                self.service_quality_data['throughput'][adv_idx] = max(30, self.service_quality_data['throughput'][adv_idx])
                
                # Update QoS for malfunctioning devices to maintain persistent poor QoS
                if hasattr(self, 'malfunctioning_indices') and len(self.malfunctioning_indices) > 0:
                    for malf_idx in self.malfunctioning_indices:
                        # Add small random perturbations to maintain poor QoS (manuscript: "random QoS perturbations")
                        if np.random.rand() < 0.3:  # 30% chance of perturbation per step
                            perturbation_type = np.random.rand()
                            if perturbation_type < 0.33:
                                # Availability perturbation
                                self.service_quality_data['availability'][malf_idx] *= np.random.uniform(0.9, 1.0)
                                self.service_quality_data['availability'][malf_idx] = max(0.3, self.service_quality_data['availability'][malf_idx])
                            elif perturbation_type < 0.66:
                                # Latency perturbation
                                self.service_quality_data['latency'][malf_idx] += np.random.uniform(10, 50)
                                self.service_quality_data['latency'][malf_idx] = min(300, self.service_quality_data['latency'][malf_idx])
                            else:
                                # Throughput perturbation
                                self.service_quality_data['throughput'][malf_idx] *= np.random.uniform(0.85, 1.0)
                                self.service_quality_data['throughput'][malf_idx] = max(20, self.service_quality_data['throughput'][malf_idx])
            
            # Update trust based on peer interactions with improved dynamics
            current_trust = self.trust_evolution.update_trust_step(
                t, current_trust, self.service_quality_data, self.device_data, scenario="S1"
            )
            trust_evolution.append(current_trust.copy())
        
        self.results['trust_evolution'] = np.array(trust_evolution)
        self.results['adversary_indices'] = self.adversary_indices
        self.results['malfunctioning_indices'] = self.malfunctioning_indices
        self.results['normal_indices'] = self.normal_indices
        
        # Enhanced adversary detection (skip in S1 where no adversaries are present)
        if len(self.adversary_indices) > 0:
            logger.info("Detecting adversaries with improved algorithm...")
            detection_results = self.adversary_detector.detect_adversaries(
                self.results['trust_evolution'], self.adversary_indices, self.results
            )
            self.results['adversary_detection'] = detection_results

        # Optional: learn CRF node potentials (if enabled)
        if os.environ.get('LEARN_CRF', '0') == '1':
            try:
                logger.info("Learning CRF node potentials (S1)...")
                labels = np.zeros(self.num_devices, dtype=bool)
                labels[self.adversary_indices] = True
                learn_node_potentials(
                    trust_evolution=self.results['trust_evolution'],
                    device_data=self.device_data,
                    trust_matrix=self.results.get('trust_matrix'),
                    labels_adversary=labels,
                    out_dir='results/models',
                    model_name='crf_node_potentials_S1'
                )
            except Exception as e:
                logger.warning(f"CRF learning (S1) failed: {e}")
        
        logger.info(f"Trust evolution simulation completed for {self.num_time_steps} time steps")
    
    def _get_attack_executor(self):
        """Get or create attack executor instance"""
        if not hasattr(self, '_attack_executor'):
            self._attack_executor = AttackExecutor(
                np.array(self.adversary_indices) if hasattr(self, 'adversary_indices') else np.array([], dtype=int),
                np.array(self.normal_indices) if hasattr(self, 'normal_indices') else np.array([], dtype=int)
            )
        return self._attack_executor
    
    def generate_visualizations(self, manuscript_filter: Optional[str] = None):
        """Generate visualization plots for horizontal trust simulation"""
        logger.info("Generating visualizations...")
        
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
        self.plot_trust_evolution(output_dir, manuscript_filter=manuscript_filter)
        self.plot_trust_correlation(output_dir, manuscript_filter=manuscript_filter)
        # All-device correlation heatmap (full N×M matrix)
        self.plot_trust_correlation_all_devices(output_dir)
        # Policy: S1 is malfunction-only scenario - should NOT generate ROC/CM panels
        # Check config to enforce policy strictly
        s1_config = getattr(self.config, 'horizontal_only_scenario_config', {})
        malfunction_only = s1_config.get('malfunction_only', True)  # Default to True for S1
        
        adversary_indices = getattr(self, 'adversary_indices', [])
        has_adversaries = len(adversary_indices) > 0
        
        # Policy enforcement: If S1 is malfunction-only, never generate ROC/CM panels
        if malfunction_only and has_adversaries:
            logger.warning(f"⚠️ POLICY VIOLATION: S1 is configured as malfunction-only but has {len(adversary_indices)} adversaries")
            logger.warning(f"   Skipping ROC/CM panel generation to enforce malfunction-only policy")
            has_adversaries = False  # Force malfunction-only behavior
        
        if has_adversaries and not malfunction_only:
            # Non-malfunction-only mode: Show both adversary detection panels AND malfunction triage
            self.plot_adversary_detection(output_dir)
            # Get seed info for aggregation on last seed
            seed_index = int(os.environ.get('SEED_INDEX', '1'))
            total_seeds = int(os.environ.get('TOTAL_SEEDS', '1'))
            seed_start = int(os.environ.get('SEED_START', '1001'))
            version_tag = os.environ.get('SIM_VERSION') or os.environ.get('FIG_VERSION')
            # Only pass aggregation params if it's the last seed
            if seed_index == total_seeds and total_seeds > 1 and version_tag:
                self.plot_detection_panels(output_dir, seed_start=seed_start, total_seeds=total_seeds, version_tag=version_tag)
            else:
                self.plot_detection_panels(output_dir)
            self.plot_malfunction_triage_panel(output_dir)
        else:
            # S1 malfunction-only: Only malfunction-triage panel (no ROC/CM)
            self.plot_malfunction_triage_panel(output_dir)
        self.plot_trust_network(output_dir)
        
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
    
    def plot_trust_evolution(self, output_dir, manuscript_filter: Optional[str] = None):
        """Plot trust evolution over time with smoothing"""
        trust_evolution_data = self.results.get('trust_evolution')
        if trust_evolution_data is None or trust_evolution_data.size == 0:
            logger.warning("plot_trust_evolution: No trust evolution data.")
            return

        # Get indices for each class
        normal_indices = np.array(self.results.get('normal_indices', []))
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        adversary_indices = np.array(self.results.get('adversary_indices', []))
        
        # If detection indices exist, prefer those for adversaries
        if 'adversary_detection' in self.results and self.results['adversary_detection'] is not None:
            detected_adv = self.results['adversary_detection'].get('detected_indices', [])
            if len(detected_adv) > 0:
                adversary_indices = np.array(detected_adv)
        
        TrustEvolutionPlotter.plot_trust_evolution(
            trust_evolution=trust_evolution_data,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            adversary_indices=adversary_indices,
            output_dir=output_dir,
            scenario_name="S1",
            title_suffix=" (Peer-to-Peer Only)",
            manuscript_filter=manuscript_filter
        )
    
    def plot_trust_correlation(self, output_dir, manuscript_filter: Optional[str] = None):
        """Plot trust correlation heatmap"""
        trust_evolution = self.results.get('trust_evolution')
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_correlation: No trust evolution data")
            return
        
        # Get indices
        normal_indices = np.array(self.results.get('normal_indices', []))
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        adversary_indices = np.array(self.results.get('adversary_indices', []))
        
        TrustCorrelationPlotter.plot_trust_correlation(
            trust_evolution=trust_evolution,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            adversary_indices=adversary_indices,
            num_devices=self.num_devices,
            output_dir=output_dir,
            scenario_name="S1",
            manuscript_filter=manuscript_filter
        )
    
    def plot_trust_correlation_all_devices(self, output_dir):
        """Plot trust correlation heatmap for ALL devices (full N×M matrix)."""
        trust_evolution = self.results.get('trust_evolution')
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_correlation_all_devices: No trust evolution data")
            return
        
        normal_indices = np.array(self.results.get('normal_indices', []))
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        adversary_indices = np.array(self.results.get('adversary_indices', []))
        
        TrustCorrelationPlotter.plot_trust_correlation_all_devices(
            trust_evolution=trust_evolution,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            output_dir=output_dir,
            scenario_name="S1"
        )
    
    def plot_adversary_detection(self, output_dir):
        """Plot adversary detection results"""
        det = self.results.get('adversary_detection')
        if det is None:
            logger.warning("plot_adversary_detection: No detection results available")
            return
        
        avg_trust = det.get('avg_trust', np.array([]))
        adversaries = np.array(det.get('detected_indices', []))
        
        if len(avg_trust) == 0:
            logger.warning("plot_adversary_detection: No average trust data")
            return
        
        DetectionPlotter.plot_adversary_detection(
            avg_trust=avg_trust,
            adversaries=adversaries,
            output_dir=output_dir
        )

    def plot_detection_panels(self, output_dir, seed_start: int = None, total_seeds: int = None, version_tag: str = None):
        """
        Produce authoritative ROC, PR, and confusion panels for detection.
        
        Args:
            output_dir: Output directory for plots
            seed_start: Starting seed number (for aggregation, if needed)
            total_seeds: Total number of seeds (for aggregation, if needed)
            version_tag: Version tag (for aggregation, if needed)
        """
        det = self.results.get('adversary_detection', {})
        if not det:
            logger.warning("plot_detection_panels: No detection results available")
            return
        
        # PRIORITY 1: Check if aggregated data already exists in results (from generate_aggregated_images)
        # This happens when generate_aggregated_images() has already aggregated and set the data
        # Check for the marker that indicates this is pre-aggregated data
        is_pre_aggregated = self.results.get('_is_aggregated', False)
        scores = det.get('detection_scores')
        
        if scores is not None and is_pre_aggregated:
            # Use existing aggregated data - this is already aggregated from all seeds
            logger.info(f"Using pre-aggregated detection data from {len(scores)} devices (already aggregated from all seeds)")
            # Ground truth is stored in _aggregated_ground_truth or can be reconstructed from adversary_indices
            if '_aggregated_ground_truth' in det:
                y_true = np.array(det['_aggregated_ground_truth'], dtype=bool)
            else:
                # Reconstruct from adversary_indices
                y_true = np.zeros(self.num_devices, dtype=bool)
                if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
                    y_true[self.adversary_indices] = True
            detection_threshold = det.get('thresholds', {}).get('detection_threshold', self.evidence_defaults.get('metrics','detection_threshold'))
        else:
            # No aggregated data: check if we should aggregate from seeds
            # Only aggregate if we're in a multi-seed run and have the necessary parameters
            if seed_start is not None and total_seeds is not None and total_seeds > 1 and version_tag:
                # Try to aggregate from all seeds
                logger.info(f"Aggregating detection data from {total_seeds} seeds (start: {seed_start})...")
                aggregated_data = self._aggregate_detection_data_from_all_seeds(version_tag, seed_start, total_seeds)
                
                if aggregated_data is not None:
                    scores = aggregated_data['detection_scores']
                    y_true = aggregated_data['ground_truth']
                    detection_threshold = aggregated_data['detection_threshold']
                    logger.info(f"Aggregated {total_seeds} seeds: {len(scores)} devices, {np.sum(y_true)} adversaries")
                else:
                    # Fallback to current seed if aggregation fails
                    logger.warning("Aggregation failed, using current seed data")
                    # Get detection scores from current seed
                    scores = det.get('detection_scores')
                    if scores is None:
                        logger.warning("plot_detection_panels: detection_scores missing")
                        return
                    y_true = np.zeros(self.num_devices, dtype=bool)
                    if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
                        y_true[self.adversary_indices] = True
                    detection_threshold = det.get('thresholds', {}).get('detection_threshold', self.evidence_defaults.get('metrics','detection_threshold'))
            else:
                # Single seed or no aggregation parameters: use current seed data
                scores = det.get('detection_scores')
                if scores is None:
                    logger.warning("plot_detection_panels: detection_scores missing")
                    return
                
                y_true = np.zeros(self.num_devices, dtype=bool)
                if hasattr(self, 'adversary_indices') and len(self.adversary_indices) > 0:
                    y_true[self.adversary_indices] = True
                
                detection_threshold = det.get('thresholds', {}).get('detection_threshold', self.evidence_defaults.get('metrics','detection_threshold'))
        
        DetectionPlotter.plot_detection_panels(
            detection_scores=scores,
            ground_truth=y_true,
            detection_threshold=detection_threshold,
            output_dir=output_dir
        )
    
    def _aggregate_detection_data_from_all_seeds(self, version_tag: str, seed_start: int, total_seeds: int) -> Optional[Dict[str, np.ndarray]]:
        """
        Aggregate detection data from all seed JSON files.
        Uses the visualization module's aggregation function.
        
        Args:
            version_tag: Version tag to locate seed JSON files
            seed_start: Starting seed number
            total_seeds: Total number of seeds to aggregate
            
        Returns:
            Dictionary with aggregated detection_scores, ground_truth, and detection_threshold,
            or None if aggregation fails
        """
        from visualization.result_aggregation import aggregate_s1_detection_data
        
        return aggregate_s1_detection_data(version_tag, self.scenario_name, seed_start, total_seeds, self.num_devices)
    
    def plot_malfunction_triage_panel(self, output_dir):
        """Generate malfunction-triage panel with a clean 2x3 layout (no overlays)."""
        trust_evolution = self.results.get('trust_evolution')
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_malfunction_triage_panel: No trust evolution data")
            return
        
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        normal_indices = np.array(self.results.get('normal_indices', []))
        
        MalfunctionTriagePlotter.plot_malfunction_triage_panel(
            trust_evolution=trust_evolution,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            num_devices=self.num_devices,
            output_dir=output_dir
        )
    
    def plot_trust_network(self, output_dir):
        """Plot trust propagation network"""
        trust_evolution = self.results.get('trust_evolution')
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_network: No trust evolution data")
            return
        
        normal_indices = np.array(self.results.get('normal_indices', []))
        malfunctioning_indices = np.array(self.results.get('malfunctioning_indices', []))
        adversary_indices = np.array(self.results.get('adversary_indices', []))
        
        TrustNetworkPlotter.plot_trust_network(
            trust_evolution=trust_evolution,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            adversary_indices=adversary_indices,
            num_devices=self.num_devices,
            output_dir=output_dir,
            scenario_name="S1"
        )
        
        # Also generate all-devices trust network heatmap
        TrustNetworkPlotter.plot_trust_network_all_devices(
            trust_evolution=trust_evolution,
            normal_indices=normal_indices,
            malfunctioning_indices=malfunctioning_indices,
            adversary_indices=adversary_indices,
            num_devices=self.num_devices,
            output_dir=output_dir,
            scenario_name="S1"
        )
        
        # Note: S1 (HorizontalOnly) does not have infrastructure data
        # Device-to-infrastructure visualizations are only for S2/S3
    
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

        # Save one representative seed's shared CSVs; per-seed JSONs remain unique.
        if save_shared_outputs:
            ResultsSaver.save_trust_evolution_csv(
                self.results['trust_evolution'],
                version_output_dir or output_dir,
                "trust_evolution.csv"
            )
        if save_shared_outputs:
            ResultsSaver.save_trust_evolution_csv(
                self.results['trust_evolution'],
                output_dir,
                "trust_evolution.csv"
            )
        
        # Prepare detection results
        normal_indices = self.results.get('normal_indices', [])
        malfunctioning_indices = self.results.get('malfunctioning_indices', [])
        adversary_indices = self.results.get('adversary_indices', [])
        final_trust = self.results['trust_evolution'][-1]
        
        device_class = []
        for i in range(self.num_devices):
            if i in normal_indices:
                device_class.append('normal')
            elif i in malfunctioning_indices:
                device_class.append('malfunctioning')
            elif i in adversary_indices:
                device_class.append('adversary')
            else:
                device_class.append('unknown')
        
        detection_dict = {
            'device_id': range(self.num_devices),
            'device_class': device_class,
            'avg_trust': final_trust,
            'trust_variance': np.var(self.results['trust_evolution'], axis=0),
            'is_adversary': [i in adversary_indices for i in range(self.num_devices)]
        }
        if save_shared_outputs:
            ResultsSaver.save_detection_results_csv(detection_dict, output_dir)
        
        # Compute performance metrics
        det = self.results.get('adversary_detection')
        perf = det.get('performance_metrics', {}) if det is not None else {}

        # Compute AUCs
        auc_roc_val, auc_pr_val = 0.0, 0.0
        try:
            from sklearn.metrics import roc_curve, precision_recall_curve, auc
            scores = det.get('detection_scores') if det is not None else None
            true_idx = det.get('true_adversaries') if det is not None else None
            if scores is not None and true_idx is not None:
                y_true = np.zeros(self.num_devices, dtype=int)
                y_true[np.asarray(true_idx, dtype=int)] = 1
                fpr, tpr, _ = roc_curve(y_true, np.asarray(scores))
                auc_roc_val = float(auc(fpr, tpr))
                prec_curve, rec_curve, _ = precision_recall_curve(y_true, np.asarray(scores))
                auc_pr_val = float(auc(rec_curve, prec_curve))
        except Exception as e:
            logger.debug(f"AUC computation failed: {e}")

        # Prepare summary
        additional_metrics = {
            'num_adversaries': len(adversary_indices),
            'num_malfunctioning': len(malfunctioning_indices),
            'avg_trust_normal': float(np.mean(final_trust[normal_indices])) if len(normal_indices) > 0 else 0.0,
            'avg_trust_malfunctioning': float(np.mean(final_trust[malfunctioning_indices])) if len(malfunctioning_indices) > 0 else 0.0,
            'avg_trust_adversary': float(np.mean(final_trust[adversary_indices])) if len(adversary_indices) > 0 else 0.0,
            'detection_rate': len(det.get('detected_indices', [])) / self.num_devices if det is not None and self.num_devices > 0 else 0.0,
            'precision': float(perf.get('precision', self.evidence_defaults.get('metrics','precision'))),
            'recall': float(perf.get('recall', self.evidence_defaults.get('metrics','recall'))),
            'f1': float(perf.get('f1_score', self.evidence_defaults.get('metrics','f1_score'))),
            'accuracy': float(perf.get('accuracy', self.evidence_defaults.get('metrics','accuracy'))),
            'auc_roc': auc_roc_val,
            'auc_pr': auc_pr_val,
            'time_to_detection_mean': 0.0
        }
        
        summary = DataConverter.prepare_summary_dict(
            self.scenario_name,
            self.num_devices,
            self.num_time_steps,
            self.results,
            additional_metrics
        )
        
        if save_shared_outputs:
            ResultsSaver.save_summary_csv(summary, output_dir)
        
        # Save seed JSON if version directory exists
        if version_output_dir:
            metrics_dict = {
                'scenario': self.scenario_name,
                'version': version_tag,
                'seed': int(seed),
                'metrics': {k: v for k, v in summary.items()
                           if isinstance(v, (int, float, bool)) or
                           (isinstance(v, str) and k not in ['scenario', 'timestamp'])}
            }
            
            # Save ALL device type indices for aggregation and visualization
            if hasattr(self, 'normal_indices'):
                metrics_dict['normal_indices'] = self.normal_indices.tolist() if isinstance(self.normal_indices, np.ndarray) else list(self.normal_indices)
            if hasattr(self, 'malfunctioning_indices'):
                metrics_dict['malfunctioning_indices'] = self.malfunctioning_indices.tolist() if isinstance(self.malfunctioning_indices, np.ndarray) else list(self.malfunctioning_indices)
            if hasattr(self, 'adversary_indices'):
                metrics_dict['adversary_indices'] = self.adversary_indices.tolist() if isinstance(self.adversary_indices, np.ndarray) else list(self.adversary_indices)
            
            # Also save detection scores and ground truth for aggregation (if available)
            if det is not None:
                detection_scores = det.get('detection_scores')
                if detection_scores is not None:
                    # Convert numpy array to list for JSON serialization
                    metrics_dict['detection_scores'] = detection_scores.tolist() if isinstance(detection_scores, np.ndarray) else list(detection_scores)
                # Save detection threshold
                thresholds = det.get('thresholds', {})
                if thresholds:
                    metrics_dict['detection_threshold'] = thresholds.get('detection_threshold', self.evidence_defaults.get('metrics','detection_threshold'))
            
            ResultsSaver.save_seed_json(metrics_dict, version_output_dir, seed)

            # T3.3: provenance manifest for this run (per-seed file + aggregate).
            from simulation_scenarios.evidence_scaffold import write_provenance
            from simulation_scenarios.provenance import build_extra_from_run

            seed_json_path = f"{version_output_dir or output_dir}/seed-{seed}.json"
            extra = build_extra_from_run(
                config=self.config,
                device_data=getattr(self, "device_data", None),
                infrastructure_data=getattr(self, "infrastructure_data", None),
                output_paths={"seed_json": seed_json_path},
            )
            write_provenance(
                self.config, self.scenario_name, seed,
                version_tag or "dev", version_output_dir or output_dir,
                extra=extra,
            )
         
        logger.info(f"Results saved to {output_dir}")
    
    def run_simulation(self):
        """Run the complete horizontal-only trust simulation"""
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
            
            # Step 3: Simulate trust evolution
            logger.info("Step 3: Simulating trust evolution...")
            self.simulate_trust_evolution()
            logger.info("✓ Trust evolution simulation completed")
            
            # Step 4: Generate visualizations (skip during optimization or middle seeds)
            skip_visualizations = os.environ.get('SKIP_VISUALIZATIONS', '0') == '1'
            if not skip_visualizations:
                # Only generate images for first and last seed when NUM_SEEDS > 1
                seed_index = int(os.environ.get('SEED_INDEX', '1'))
                total_seeds = int(os.environ.get('TOTAL_SEEDS', '1'))
                should_generate_images = (total_seeds == 1) or (seed_index == 1) or (seed_index == total_seeds)
                
                if should_generate_images:
                    logger.info(f"Step 4: Generating visualizations (seed {seed_index}/{total_seeds})...")
                    
                    # Single comprehensive figure set: device classes that are absent
                    # from the run (e.g. adversaries in malfunction-only S1) are omitted
                    # from the curves and legends automatically.
                    self.generate_visualizations(manuscript_filter=None)
                    logger.info("✓ Visualizations generated")
                else:
                    logger.info(f"Step 4: Skipping visualizations (seed {seed_index}/{total_seeds}, only first/last generate images)")
            else:
                logger.info("Step 4: Skipping visualizations (optimization mode)")
            
            # Step 5: Save results
            logger.info("Step 5: Saving results...")
            self.save_results()
            logger.info("✓ Results saved")
            
            logger.info(f"{self.scenario_name} simulation completed successfully!")
            
            # Print summary
            print(f"\n{'='*60}")
            print(f"S1 - HORIZONTAL ONLY SIMULATION SUMMARY")
            print(f"{'='*60}")
            print(f"Devices: {self.num_devices}")
            print(f"Time Steps: {self.num_time_steps}")
            det = self.results.get('adversary_detection')
            if det is not None:
                print(f"Adversaries Detected: {len(det.get('detected_indices', []))}")
                print(f"Detection Rate: {det.get('detection_rate', self.evidence_defaults.get('metrics','detection_rate')):.1%}")
            else:
                print(f"Malfunctioning Devices: {len(self.results.get('malfunctioning_indices', []))}")
            print(f"Final Average Trust: {np.mean(self.results['trust_evolution'][-1]):.3f}")
            print(f"{'='*60}")
            
            return True
            
        except Exception as e:
            logger.error(f"Simulation failed: {str(e)}", exc_info=True)
            print(f"\n❌ Simulation failed with error: {str(e)}")
            print("Check the logs for more details.")
            return False

def main():
    """Main function to run S1 - Horizontal Only Simulation"""
    
    # Detect mode from environment variables
    quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
    
    # Create a configuration instance
    config = SimulationConfig(quick_mode=quick_mode)
    
    # Create and run simulation
    sim = HorizontalOnlySimulation(config=config)
    success = sim.run_simulation()
    
    if success:
        print("\n✅ S1 - Horizontal Only Simulation completed successfully!")
    else:
        print("\n❌ S1 - Horizontal Only Simulation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 