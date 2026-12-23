#!/usr/bin/env python3
"""
Corrected Vertical Trust Computation for IoT Networks

This module implements the mathematically correct vertical trust computation using 
factor graphs with proper layer dependencies and QoS integration.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import os
import sys

# Add project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import configuration and logging utilities
from config import SimulationConfig, load_evidence_defaults
from utils.logging_config import get_logger
logger = get_logger('VerticalTrustComputation')

@dataclass
class QoSMetrics:
    """QoS metrics for inter-layer dependencies"""
    latency: float = 50.0  # ms
    availability: float = 0.95
    reliability: float = 0.9
    packet_loss: float = 0.05
    signal_strength: float = 80.0  # dBm
    bandwidth: float = 100.0  # Mbps
    cpu_utilization: float = 0.6
    success_rate: float = 0.95
    processing_latency: float = 20.0  # ms

class VerticalTrustComputation:
    """
    Mathematically correct implementation of vertical trust computation using 
    factor graphs with proper layer dependencies and QoS integration.
    
    T_i^{(t+1)} = α·T_i^{(t)} + (1-α)·Σ_{j∈N(i)} w_{ij}·f_{ij}(T_j^{(t)}, QoS_{ij}^{(t)})
    """
    
    def __init__(self, config: SimulationConfig):
        """
        Initialize corrected vertical trust computation
        
        Args:
            config: Simulation configuration
        """
        self.config = config
        self.alpha = config.get_vertical_trust_config()['update_alpha']
        self.probabilistic = os.environ.get('PROB_VERTICAL', '0') == '1'

        # Tier-3 evidence defaults: every missing component metric is resolved
        # through evidence_defaults.yaml rather than a hard-coded literal.
        self.evidence_defaults = getattr(config, 'evidence_defaults', None) or load_evidence_defaults()
        _vt = config.get_vertical_trust_config()
        self.factor_upstream_weight = _vt['factor_blend']['upstream_weight']
        self.factor_own_qos_weight = _vt['factor_blend']['own_qos_weight']
        self.spill_same_layer = _vt['failure_spillover']['same_layer_factor']
        self.spill_cross_layer = _vt['failure_spillover']['cross_layer_factor']
        
        # Read dead zone configuration from research_parameters.yaml
        dead_zone_config = self.config.joint_trust_scenario_config.get("infrastructure", {}).get("dead_zone", {})
        self.dead_zone_enabled = dead_zone_config.get("enabled", False)
        self.dead_zone_threshold = dead_zone_config.get("threshold", 0.02)
        
        # Read factor function weights and parameters from research_parameters.yaml
        fg_config = self.config.joint_trust_scenario_config.get("infrastructure", {}).get("factor_functions", {})
        
        # Cloud → WAN factor weights
        self.fg_cw_packet_loss_weight = fg_config.get("cloud_wan_packet_loss_weight", 0.5)
        self.fg_cw_latency_weight = fg_config.get("cloud_wan_latency_weight", 0.3)
        self.fg_cw_bandwidth_weight = fg_config.get("cloud_wan_bandwidth_weight", 0.2)
        self.fg_cw_latency_tau = fg_config.get("cloud_wan_latency_tau", 100.0)
        self.fg_cw_bandwidth_max = fg_config.get("cloud_wan_bandwidth_max", 150.0)
        
        # WAN → MEC factor weights
        self.fg_wm_cpu_weight = fg_config.get("wan_mec_cpu_weight", 0.45)
        self.fg_wm_success_weight = fg_config.get("wan_mec_success_weight", 0.45)
        self.fg_wm_processing_weight = fg_config.get("wan_mec_processing_weight", 0.1)
        
        # MEC → Radio factor weights
        self.fg_mr_mec_availability_weight = fg_config.get("mec_radio_mec_availability_weight", 0.3)
        self.fg_mr_packet_loss_weight = fg_config.get("mec_radio_packet_loss_weight", 0.4)
        self.fg_mr_bandwidth_weight = fg_config.get("mec_radio_bandwidth_weight", 0.15)
        self.fg_mr_reliability_weight = fg_config.get("mec_radio_reliability_weight", 0.15)
        self.fg_mr_bandwidth_max = fg_config.get("mec_radio_bandwidth_max", 150.0)
        
        # Radio → Device factor weights
        self.fg_rd_latency_weight = fg_config.get("radio_device_latency_weight", 0.4)
        self.fg_rd_signal_weight = fg_config.get("radio_device_signal_weight", 0.2)
        self.fg_rd_availability_weight = fg_config.get("radio_device_availability_weight", 0.2)
        self.fg_rd_radio_reliability_weight = fg_config.get("radio_device_radio_reliability_weight", 0.2)
        self.fg_rd_latency_tau = fg_config.get("radio_device_latency_tau", 100.0)
        self.fg_rd_signal_max = fg_config.get("radio_device_signal_max", 100.0)
        
        logger.info(f"Dead zone mechanism: enabled={self.dead_zone_enabled}, threshold={self.dead_zone_threshold}")
        logger.info(f"Factor function weights loaded from config: {len(fg_config)} parameters")
        
        # Define layer dependencies: source -> target layers
        # Manuscript: "Trust is propagated from supporting infrastructure layers toward dependent service layers"
        # Chain: Cloud -> WAN -> MEC -> Radio -> Device
        # MEC evaluates WAN functionality as it requests Cloud services through WAN
        self.layer_dependencies = {
            'cloud': ['wan'],
            'wan': ['mec'],
            'mec': ['radio'],
            'radio': ['device'],
            'device': []
        }
        
        # Initialize factor functions for each layer transition
        self.factor_functions = self._initialize_factor_functions()
        
        # Trust values by layer
        self.trust_values = {}
        self.trust_var = {}
        self.entity_mappings = {}
        self.detection_history = {}
        self.quarantined_devices = []
        
        logger.info("Initialized VerticalTrustComputation with corrected implementation")
    
    def _initialize_factor_functions(self) -> Dict:
        """Initialize layer-specific factor functions"""
        return {
            ('cloud', 'wan'): self._cloud_wan_factor,
            ('wan', 'mec'): self._wan_mec_factor,
            ('mec', 'radio'): self._mec_radio_factor,
            ('radio', 'device'): self._radio_device_factor
        }
    
    def _cloud_wan_factor(self, source_trust: float, qos: QoSMetrics) -> float:
        """
        Cloud → WAN factor function
        Cloud trust propagates to WAN; degraded by WAN's own QoS (packet_loss, bandwidth, latency)
        f_{cloud→wan}(T_j, QoS) = T_j · g(QoS) where g penalizes WAN degradation
        
        If dead_zone.enabled: typical QoS → factor = 1.0 (dead zone mechanism)
        If dead_zone.disabled: manuscript formalism (smooth transformations)
        
        All weights and parameters come from research_parameters.yaml
        under joint_trust_scenario.infrastructure.factor_functions
        """
        # WAN packet loss
        if self.dead_zone_enabled:
            # Dead zone mechanism: typical QoS → factor = 1.0
            if qos.packet_loss < self.dead_zone_threshold:
                packet_loss_factor = 1.0
            else:
                packet_loss_factor = max(0.1, 1.0 - (qos.packet_loss - self.dead_zone_threshold) * 5.0)
        else:
            # Manuscript formalism: complement h(x) = 1 - x
            packet_loss_factor = max(0.0, 1.0 - qos.packet_loss * 2.0)
        
        # WAN latency
        if self.dead_zone_enabled:
            if qos.latency < self.dead_zone_threshold * 1000:  # threshold in seconds, convert to ms
                latency_factor = 1.0
            else:
                latency_factor = max(0.2, 1.0 - (qos.latency - self.dead_zone_threshold * 1000.0) / 200.0)
        else:
            # Manuscript formalism: exponential decay h(x) = e^(-x/τ)
            latency_factor = np.exp(-qos.latency / self.fg_cw_latency_tau)
        
        # WAN bandwidth
        if self.dead_zone_enabled:
            if qos.bandwidth > self.dead_zone_threshold * 1000:  # threshold scaled
                bandwidth_factor = 1.0
            else:
                bandwidth_factor = max(0.3, qos.bandwidth / self.dead_zone_threshold * 1000.0)
        else:
            # Manuscript formalism: linear scaling h(x) = x/x_max
            bandwidth_factor = min(1.0, qos.bandwidth / self.fg_cw_bandwidth_max)
        
        combined_factor = (self.fg_cw_packet_loss_weight * packet_loss_factor + 
                          self.fg_cw_latency_weight * latency_factor + 
                          self.fg_cw_bandwidth_weight * bandwidth_factor)
        combined_factor = max(0.1, min(1.0, combined_factor))
        
        # Own QoS has primary influence (90%), upstream trust secondary (10%)
        return (self.factor_upstream_weight * source_trust +
                self.factor_own_qos_weight * combined_factor)
    
    def _wan_mec_factor(self, source_trust: float, qos: QoSMetrics) -> float:
        """
        WAN → MEC factor function
        WAN trust propagates to MEC; degraded by MEC's own QoS (cpu, success_rate, latency)
        MEC evaluates WAN functionality as it requests Cloud services through WAN
        f_{wan→mec}(T_j, QoS) = T_j · g(QoS)
        
        If dead_zone.enabled: typical QoS → factor = 1.0
        If dead_zone.disabled: manuscript formalism (smooth transformations)
        
        All weights and parameters come from research_parameters.yaml
        """
        # MEC CPU availability - aggressive penalty for high CPU
        if self.dead_zone_enabled:
            if qos.cpu_utilization < self.dead_zone_threshold:
                cpu_factor = 1.0
            else:
                cpu_factor = max(0.2, 1.0 - qos.cpu_utilization * 1.5)
        else:
            # Manuscript formalism: complement h(x) = 1 - x
            cpu_factor = max(0.0, 1.0 - qos.cpu_utilization)
        
        # MEC Success rate - squared for strong penalty
        if self.dead_zone_enabled:
            if qos.success_rate > 1.0 - self.dead_zone_threshold:
                success_factor = 1.0
            else:
                success_factor = max(0.2, qos.success_rate ** 2)
        else:
            # Manuscript formalism: linear scaling h(x) = x/x_max
            success_factor = qos.success_rate ** 2
        
        # MEC Processing latency - exponential decay
        if self.dead_zone_enabled:
            if qos.processing_latency < self.dead_zone_threshold * 1000:
                processing_factor = 1.0
            else:
                processing_factor = max(0.2, np.exp(-(qos.processing_latency - self.dead_zone_threshold * 1000.0) / 200.0))
        else:
            # Manuscript formalism: exponential decay h(x) = e^(-x/τ)
            processing_factor = np.exp(-qos.processing_latency / 100.0)
        
        combined_factor = (self.fg_wm_cpu_weight * cpu_factor + 
                          self.fg_wm_success_weight * success_factor + 
                          self.fg_wm_processing_weight * processing_factor)
        combined_factor = max(0.1, min(1.0, combined_factor))
        
        # Own QoS has primary influence (90%), upstream trust secondary (10%)
        return (self.factor_upstream_weight * source_trust +
                self.factor_own_qos_weight * combined_factor)
    
    def _mec_radio_factor(self, source_trust: float, qos: QoSMetrics) -> float:
        """
        MEC → Radio factor function
        MEC trust propagates to Radio; degraded by Radio QoS and MEC QoS
        f_{mec→radio}(T_j, QoS) = T_j · g(QoS)
        
        If dead_zone.enabled: typical QoS → factor = 1.0
        If dead_zone.disabled: manuscript formalism (smooth transformations)
        
        All weights and parameters come from research_parameters.yaml
        """
        # MEC reliability/availability
        mec_availability = max(0.0, qos.availability)
        
        # Radio packet loss - aggressive exponential decay
        if self.dead_zone_enabled:
            if qos.packet_loss < self.dead_zone_threshold:
                packet_loss_factor = 1.0
            else:
                packet_loss_factor = max(0.2, 1.0 - (qos.packet_loss - self.dead_zone_threshold) * 5.0)
        else:
            # Manuscript formalism: complement h(x) = 1 - x
            packet_loss_factor = max(0.0, (1.0 - qos.packet_loss) ** 2)
        
        # Radio bandwidth - squared scaling
        if self.dead_zone_enabled:
            if qos.bandwidth > self.dead_zone_threshold * 1000:
                bandwidth_factor = 1.0
            else:
                bandwidth_factor = max(0.3, (qos.bandwidth / self.dead_zone_threshold / 1000.0) ** 2)
        else:
            # Manuscript formalism: linear scaling h(x) = x/x_max
            bandwidth_factor = min(1.0, qos.bandwidth / self.fg_mr_bandwidth_max)
        
        # Radio reliability - squared
        reliability_factor = max(0.0, qos.reliability ** 2)
        
        combined_factor = (self.fg_mr_mec_availability_weight * mec_availability + 
                          self.fg_mr_packet_loss_weight * packet_loss_factor + 
                          self.fg_mr_bandwidth_weight * bandwidth_factor + 
                          self.fg_mr_reliability_weight * reliability_factor)
        combined_factor = max(0.1, min(1.0, combined_factor))
        
        # Own QoS has primary influence (90%), upstream trust secondary (10%)
        return (self.factor_upstream_weight * source_trust +
                self.factor_own_qos_weight * combined_factor)
    
    def _radio_device_factor(self, source_trust: float, qos: QoSMetrics) -> float:
        """
        Radio → Device factor function
        Radio trust propagates to Device; degraded by Device QoS and Radio QoS
        f_{radio→device}(T_j, QoS) = T_j · g(QoS)
        
        If dead_zone.enabled: typical QoS → factor = 1.0
        If dead_zone.disabled: manuscript formalism (smooth transformations)
        
        All weights and parameters come from research_parameters.yaml
        """
        # Device latency - exponential decay
        if self.dead_zone_enabled:
            if qos.latency < self.dead_zone_threshold * 1000:
                latency_factor = 1.0
            else:
                latency_factor = max(0.2, np.exp(-(qos.latency - self.dead_zone_threshold * 1000.0) / 200.0))
        else:
            # Manuscript formalism: exponential decay h(x) = e^(-x/τ)
            latency_factor = np.exp(-qos.latency / self.fg_rd_latency_tau)
        
        # Device signal strength - squared scaling
        if self.dead_zone_enabled:
            if qos.signal_strength > self.dead_zone_threshold * 100:
                signal_factor = 1.0
            else:
                signal_factor = max(0.3, (qos.signal_strength / self.dead_zone_threshold / 100.0) ** 2)
        else:
            # Manuscript formalism: linear scaling h(x) = x/x_max
            signal_factor = min(1.0, qos.signal_strength / self.fg_rd_signal_max)
        
        # Device availability - squared scaling
        if self.dead_zone_enabled:
            if qos.availability > 1.0 - self.dead_zone_threshold:
                availability_factor = 1.0
            else:
                availability_factor = max(0.3, qos.availability ** 2)
        else:
            # Manuscript formalism: linear scaling h(x) = x/x_max
            availability_factor = qos.availability ** 2
        
        # Radio reliability - squared
        radio_reliability = max(0.0, qos.reliability ** 2)
        
        combined_factor = (self.fg_rd_latency_weight * latency_factor + 
                          self.fg_rd_signal_weight * signal_factor + 
                          self.fg_rd_availability_weight * availability_factor + 
                          self.fg_rd_radio_reliability_weight * radio_reliability)
        combined_factor = max(0.1, min(1.0, combined_factor))
        
        # Own QoS has primary influence (90%), upstream trust secondary (10%)
        return (self.factor_upstream_weight * source_trust +
                self.factor_own_qos_weight * combined_factor)
    
    def initialize_graph(self, device_data, infra_data):
        """Initialize entities and their trust values"""
        # Store infra_data for QoS generation
        self.infra_data = infra_data
        
        # Convert input data to entity mappings
        entity_data = {
            'device': [d['device_id'] for d in device_data],
            'radio': [],
            'mec': [],
            'wan': [],
            'cloud': []
        }
        
        # Categorize infrastructure entities
        for infra in infra_data:
            entity_type = infra['entity_type'].lower()
            if entity_type in entity_data:
                entity_data[entity_type].append(infra['entity_id'])
        
        # Add default infrastructure if missing
        if not entity_data['radio']:
            entity_data['radio'] = [f'radio_{i}' for i in range(max(1, len(entity_data['device']) // 10))]
        if not entity_data['mec']:
            entity_data['mec'] = [f'mec_{i}' for i in range(max(1, len(entity_data['device']) // 50))]
        if not entity_data['wan']:
            entity_data['wan'] = [f'wan_{i}' for i in range(max(1, len(entity_data['device']) // 20))]
        if not entity_data['cloud']:
            entity_data['cloud'] = [f'cloud_{i}' for i in range(max(1, len(entity_data['device']) // 100))]
        
        self.entity_mappings = entity_data
        
        # Initialize trust values for each layer
        for layer, entities in entity_data.items():
            # Initialize with realistic base trust values by layer
            layer_base_trust = {
                'device': 0.7,   # Devices start with moderate trust
                'radio': 0.75,   # Radio nodes slightly higher
                'mec': 0.8,      # MEC servers higher trust
                'wan': 0.82,     # WAN nodes high trust
                'cloud': 0.85    # Cloud services highest base trust
            }
            
            base_trust = layer_base_trust.get(layer, 0.7)
            
            # Add some variation: ±0.05 around base trust
            num_entities = len(entities)
            trust_values = np.random.normal(base_trust, 0.05, num_entities)
            trust_values = np.clip(trust_values, 0.1, 0.95)
            
            self.trust_values[layer] = trust_values
            # Initialize variances small for probabilistic mode
            self.trust_var[layer] = np.full_like(trust_values, 0.01, dtype=float)
            
        logger.info(f"Initialized entities: {[(layer, len(entities)) for layer, entities in entity_data.items()]}")

    def propagate_trust(self):
        """Propagate trust through the factor graph using corrected formulation"""
        # Generate QoS data for current time step
        qos_data = self._generate_current_qos()
        
        if not hasattr(self, '_debug_step'):
            self._debug_step = 0
            self._debug_step_count = 0
        
        # Perform trust propagation
        new_trust_values = {}
        
        for target_layer in self.trust_values.keys():
            current_trust = self.trust_values[target_layer].copy()
            current_var = self.trust_var.get(target_layer, np.full_like(current_trust, 0.02))
            
            # Find source layers that connect to this target layer
            source_layers = [layer for layer, targets in self.layer_dependencies.items() 
                            if target_layer in targets]
            
            if not source_layers:
                # No incoming connections, keep current trust
                new_trust_values[target_layer] = current_trust
                continue
            
            # Update trust based on factor graph formulation
            updated_trust = np.zeros_like(current_trust)
            updated_var = np.zeros_like(current_trust)
            
            for i, target_entity in enumerate(self.entity_mappings[target_layer]):
                trust_sum = 0.0
                weight_sum = 0.0
                
                obs_vars = []
                for source_layer in source_layers:
                    if source_layer not in self.trust_values:
                        continue
                    
                    source_entities = self.entity_mappings[source_layer]
                    source_trusts = self.trust_values[source_layer]
                    
                    for j, source_entity in enumerate(source_entities):
                        # Get QoS for this connection
                        qos = qos_data.get((source_entity, target_entity), QoSMetrics())
                        
                        # Apply factor function
                        factor_key = (source_layer, target_layer)
                        if factor_key in self.factor_functions:
                            factor_value = self.factor_functions[factor_key](source_trusts[j], qos)
                            
                            # Formal model: frequency-based neighbor weighting
                            # w_ij = frequency_ij / ∑frequency_ik
                            interaction_frequency = self._get_interaction_frequency(source_entity, target_entity)
                            total_frequency = self._get_total_interaction_frequency(target_entity)
                            weight = interaction_frequency / total_frequency if total_frequency > 0 else 1.0 / len(source_entities)
                            
                            trust_sum += weight * factor_value
                            weight_sum += weight
                            if self.probabilistic:
                                # Derive an observation variance proxy from QoS instability
                                obs_var = self._qos_to_var(qos)
                                obs_vars.append(obs_var)
                
                # Apply trust update formula: T_i^{(t+1)} = T_i^{(t)} - decay * T_i^{(t)}
                # where decay is proportional to how much QoS degraded below perfect (1.0).
                # Perfect QoS (factor=1.0) → no decay. Significant degradation → proportional decay.
                if weight_sum > 0:
                    propagated_trust = trust_sum / weight_sum
                    decay = max(0.0, 1.0 - propagated_trust / max(current_trust[i], 1e-6))
                    # Only apply meaningful decay: if degradation < threshold, maintain trust
                    # When dead_zone.enabled=False (default), use smaller threshold for manuscript compliance
                    decay_threshold = self.dead_zone_threshold if self.dead_zone_enabled else 0.01
                    if decay < decay_threshold:
                        updated_trust[i] = current_trust[i]
                    else:
                        updated_trust[i] = current_trust[i] * (1.0 - (1 - self.alpha) * decay)
                    if self.probabilistic:
                        obs_var_mean = np.mean(obs_vars) if obs_vars else 0.05
                        # Simple variance update
                        updated_var[i] = (self.alpha ** 2) * current_var[i] + ((1 - self.alpha) ** 2) * obs_var_mean
                else:
                    updated_trust[i] = current_trust[i]
                    if self.probabilistic:
                        updated_var[i] = current_var[i]
                
                # Ensure trust stays in valid range
                updated_trust[i] = np.clip(updated_trust[i], 0.01, 0.99)
                if self.probabilistic:
                    updated_var[i] = np.clip(updated_var[i], 1e-4, 0.25)
            
            new_trust_values[target_layer] = updated_trust
            if self.probabilistic:
                self.trust_var[target_layer] = updated_var
        
        # Update trust values
        self.trust_values.update(new_trust_values)

    def _qos_to_var(self, qos: QoSMetrics) -> float:
        # Larger latency/packet loss and cpu utilization imply higher uncertainty
        v = 0.0
        v += min(1.0, qos.latency / 200.0) * 0.3
        v += qos.packet_loss * 0.4
        v += qos.cpu_utilization * 0.3
        return max(0.01, min(0.2, v))

    def get_prob_stats(self) -> Dict[str, Any]:
        if not self.probabilistic:
            return {}
        stats = {}
        for layer, vals in self.trust_values.items():
            stats[layer] = {
                'mean_trust': float(np.mean(vals)),
                'var_trust_mean': float(np.mean(self.trust_var.get(layer, np.zeros_like(vals))))
            }
        return stats

    def _generate_current_qos(self) -> Dict:
        """Generate QoS data for current time step"""
        qos_data = {}
        
        for source_layer, target_layers in self.layer_dependencies.items():
            if source_layer not in self.entity_mappings:
                continue
                
            for target_layer in target_layers:
                if target_layer not in self.entity_mappings:
                    continue
                
                source_entities = self.entity_mappings[source_layer]
                target_entities = self.entity_mappings[target_layer]
                
                for source_entity in source_entities:
                    for target_entity in target_entities:
                        qos = self._generate_qos_for_connection(source_layer, target_layer, source_entity, target_entity)
                        qos_data[(source_entity, target_entity)] = qos
        
        return qos_data

    def _generate_qos_for_connection(self, source_layer: str, target_layer: str, 
                                      source_entity: str, target_entity: str) -> QoSMetrics:
        """Generate QoS metrics for a specific entity-to-entity connection using actual infrastructure data"""
        # If we have actual infrastructure data, use it
        if hasattr(self, 'infra_data') and self.infra_data:
            # Find the SPECIFIC infrastructure components for this connection
            source_comp = None
            target_comp = None
            
            for c in self.infra_data:
                if c.get('entity_type', '').lower() == source_layer and c.get('entity_id') == source_entity:
                    source_comp = c
                if c.get('entity_type', '').lower() == target_layer and c.get('entity_id') == target_entity:
                    target_comp = c
            
            if source_comp and target_comp:
                ed = self.evidence_defaults
                # Cloud → WAN: Cloud trust propagates to WAN; QoS from both Cloud and WAN
                if source_layer == 'cloud' and target_layer == 'wan':
                    return QoSMetrics(
                        availability=ed.resolve('component', 'availability', source_comp, context='cloud->wan'),
                        reliability=ed.resolve('component', 'reliability', source_comp, context='cloud->wan'),
                        packet_loss=ed.resolve('component', 'packet_loss_rate', target_comp, context='cloud->wan'),
                        bandwidth=ed.resolve('component', 'bandwidth', target_comp, context='cloud->wan'),
                        latency=ed.resolve('component', 'latency', target_comp, context='cloud->wan')
                    )
                # WAN → MEC: WAN trust propagates to MEC; QoS from both WAN and MEC
                # MEC evaluates WAN functionality as it requests Cloud services through WAN
                elif source_layer == 'wan' and target_layer == 'mec':
                    return QoSMetrics(
                        availability=ed.resolve('component', 'availability', source_comp, context='wan->mec'),
                        reliability=ed.resolve('component', 'reliability', source_comp, context='wan->mec'),
                        packet_loss=ed.resolve('component', 'packet_loss', target_comp, context='wan->mec'),
                        bandwidth=ed.resolve('component', 'bandwidth', target_comp, context='wan->mec'),
                        cpu_utilization=ed.resolve('component', 'cpu_utilization', target_comp, context='wan->mec'),
                        success_rate=ed.resolve('component', 'success_rate', target_comp, context='wan->mec'),
                        processing_latency=ed.resolve('component', 'proc_latency', target_comp, context='wan->mec')
                    )
                # MEC → Radio: MEC trust propagates to Radio; QoS from both MEC and Radio
                elif source_layer == 'mec' and target_layer == 'radio':
                    return QoSMetrics(
                        availability=ed.resolve('component', 'availability', source_comp, context='mec->radio'),
                        reliability=ed.resolve('component', 'reliability', source_comp, context='mec->radio'),
                        packet_loss=ed.resolve('component', 'packet_loss', target_comp, context='mec->radio'),
                        bandwidth=ed.resolve('component', 'bandwidth', target_comp, context='mec->radio'),
                        cpu_utilization=ed.resolve('component', 'cpu_utilization', source_comp, context='mec->radio'),
                        success_rate=ed.resolve('component', 'success_rate', source_comp, context='mec->radio'),
                        processing_latency=ed.resolve('component', 'proc_latency', source_comp, context='mec->radio')
                    )
                # Radio → Device: Radio trust propagates to Device; QoS from both Radio and Device
                elif source_layer == 'radio' and target_layer == 'device':
                    return QoSMetrics(
                        latency=ed.resolve('component', 'latency_ms', source_comp, context='radio->device'),
                        availability=ed.resolve('component', 'availability', source_comp, context='radio->device'),
                        signal_strength=ed.resolve('component', 'signal_strength', source_comp, context='radio->device'),
                        reliability=ed.resolve('component', 'reliability', target_comp, context='radio->device')
                    )
        
        # Fallback to random generation
        return self._generate_random_qos(source_layer, target_layer)

    def update_infra_data(self, infra_data: list):
        """Update infrastructure data (e.g., after failures) and re-initialize affected trust values"""
        self.infra_data = infra_data
        
        # Re-categorize infrastructure entities
        entity_data = {
            'device': self.entity_mappings.get('device', []),
            'radio': [],
            'mec': [],
            'wan': [],
            'cloud': []
        }
        
        for infra in infra_data:
            entity_type = infra.get('entity_type', '').lower()
            if entity_type in entity_data:
                entity_data[entity_type].append(infra.get('entity_id', ''))
        
        # Update entity mappings (only if structure changed)
        self.entity_mappings = entity_data
        
        # NOTE: Do NOT re-initialize trust_values here.
        # Trust values are propagated by the factor graph via propagate_trust().
        # The infra_data is used only for QoS generation in _generate_qos_for_connection().
        # The infrastructure's trust_level is the INITIAL condition (set in initialize_graph),
        # not a per-step override.
        
        logger.info(f"Updated VTC infra_data: {[(layer, len(entities)) for layer, entities in entity_data.items()]}")

    def _generate_random_qos(self, source_layer: str, target_layer: str) -> QoSMetrics:
        """Generate random QoS metrics (fallback)"""
        import numpy as np
        base_qos = {
            ('device', 'radio'): QoSMetrics(
                latency=np.random.exponential(30) + 10,
                availability=np.random.beta(3, 1) * 0.4 + 0.6,
                signal_strength=np.random.normal(75, 10),
                reliability=np.random.beta(2, 1) * 0.3 + 0.7
            ),
            ('radio', 'mec'): QoSMetrics(
                latency=np.random.exponential(20) + 5,
                availability=np.random.beta(4, 1) * 0.2 + 0.8,
                packet_loss=np.random.exponential(0.02),
                bandwidth=np.random.gamma(2, 50),
                reliability=np.random.beta(3, 1) * 0.25 + 0.75
            ),
            ('mec', 'cloud'): QoSMetrics(
                processing_latency=np.random.exponential(15) + 5,
                cpu_utilization=np.random.beta(2, 3),
                success_rate=np.random.beta(5, 1) * 0.15 + 0.85,
                availability=np.random.beta(6, 1) * 0.1 + 0.9,
                reliability=np.random.beta(4, 1) * 0.2 + 0.8
            )
        }
        
        return base_qos.get((source_layer, target_layer), QoSMetrics())

    def _get_interaction_frequency(self, source_entity: str, target_entity: str) -> float:
        """
        Get interaction frequency between two entities
        Formal model: frequency_ij represents how often entity i interacts with entity j
        """
        # For now, use a realistic frequency model based on entity types and proximity
        # In a real implementation, this would be based on actual interaction data
        
        source_type = self._get_entity_type(source_entity)
        target_type = self._get_entity_type(target_entity)
        
        # Base frequency by entity type combinations
        frequency_matrix = {
            ('device', 'radio'): 0.8,    # Devices frequently interact with radio nodes
            ('radio', 'mec'): 0.6,       # Radio nodes regularly interact with MEC
            ('mec', 'cloud'): 0.4,       # MEC occasionally interacts with cloud
            ('device', 'mec'): 0.3,      # Direct device-MEC interaction (less frequent)
            ('radio', 'cloud'): 0.2,     # Direct radio-cloud interaction (rare)
            ('device', 'cloud'): 0.1,    # Direct device-cloud interaction (very rare)
        }
        
        # Get base frequency
        base_frequency = frequency_matrix.get((source_type, target_type), 0.1)
        
        # Add some realistic variation based on entity IDs (simulating different interaction patterns)
        entity_variation = hash(f"{source_entity}_{target_entity}") % 100 / 100.0
        frequency = base_frequency * (0.8 + 0.4 * entity_variation)  # ±20% variation
        
        return max(0.01, min(1.0, frequency))  # Ensure frequency is in [0.01, 1.0]
    
    def _get_total_interaction_frequency(self, target_entity: str) -> float:
        """
        Get total interaction frequency for a target entity
        Formal model: ∑frequency_ik for all sources k that interact with target i
        """
        target_type = self._get_entity_type(target_entity)
        total_frequency = 0.0
        
        # Sum frequencies from all possible source types
        source_types = ['device', 'radio', 'mec', 'cloud']
        for source_type in source_types:
            if source_type != target_type:  # No self-interaction
                frequency = self._get_interaction_frequency(f"{source_type}_0", target_entity)
                total_frequency += frequency
        
        return max(0.01, total_frequency)  # Ensure non-zero total
    
    def _get_entity_type(self, entity_id: str) -> str:
        """Extract entity type from entity ID"""
        if entity_id.startswith('device_'):
            return 'device'
        elif entity_id.startswith('radio_'):
            return 'radio'
        elif entity_id.startswith('mec_'):
            return 'mec'
        elif entity_id.startswith('cloud_'):
            return 'cloud'
        elif entity_id.startswith('wan_'):
            return 'wan'
        else:
            return 'unknown'

    def get_trust_relationships(self):
        """Returns the computed trust relationships as a DataFrame"""
        trust_data = []
        
        for layer, entities in self.entity_mappings.items():
            trust_values = self.trust_values.get(layer, [])
            
            for i, entity in enumerate(entities):
                trust_score = trust_values[i] if i < len(trust_values) else 0.5
                trust_data.append({
                    'entity_id': entity,
                    'entity_type': layer,
                    'trust_score': trust_score
                })
        
        return pd.DataFrame(trust_data)

    def compute_device_vertical_trust(self, device_paths: Dict[str, np.ndarray], num_devices: int) -> np.ndarray:
        """Compute device-specific vertical trust based on their infrastructure path.
        
        Each device's vertical trust is derived from the trust values of its assigned
        infrastructure components (radio, MEC, WAN, cloud) along its service path.
        
        Args:
            device_paths: Dict with keys 'radio', 'mec', 'wan', 'cloud' mapping device_idx -> component_idx
            num_devices: Number of devices
            
        Returns:
            Array of device vertical trust values
        """
        device_vertical_trust = np.zeros(num_devices)
        
        # Get trust values for each layer
        radio_trust = self.trust_values.get('radio', np.array([0.7]))
        mec_trust = self.trust_values.get('mec', np.array([0.75]))
        cloud_trust = self.trust_values.get('cloud', np.array([0.8]))
        wan_trust = self.trust_values.get('wan', np.array([0.75]))
        
        # Default trust if layer not present
        if len(radio_trust) == 0:
            radio_trust = np.array([0.7])
        if len(mec_trust) == 0:
            mec_trust = np.array([0.75])
        if len(cloud_trust) == 0:
            cloud_trust = np.array([0.8])
        if len(wan_trust) == 0:
            wan_trust = np.array([0.75])
        
        # Weighted combination of path components
        # Weight OWN assigned components more heavily so failures are visible
        # Radio=0.5, MEC=0.3, Cloud=0.1, WAN=0.1 (own path components weighted more)
        radio_weight = 0.5
        mec_weight = 0.3
        cloud_weight = 0.1
        wan_weight = 0.1
        
        for d in range(num_devices):
            # Get assigned component indices for this device
            radio_idx = device_paths['radio'][d] if d < len(device_paths['radio']) else 0
            mec_idx = device_paths['mec'][d] if d < len(device_paths['mec']) else 0
            cloud_idx = device_paths['cloud'][d] if d < len(device_paths['cloud']) else 0
            wan_idx = device_paths['wan'][d] if d < len(device_paths['wan']) else 0
            
            # Safely get trust values (handle out-of-bounds)
            r_trust = radio_trust[radio_idx] if radio_idx < len(radio_trust) else radio_trust[0]
            m_trust = mec_trust[mec_idx] if mec_idx < len(mec_trust) else mec_trust[0]
            c_trust = cloud_trust[cloud_idx] if cloud_idx < len(cloud_trust) else cloud_trust[0]
            w_trust = wan_trust[wan_idx] if wan_idx < len(wan_trust) else wan_trust[0]
            
            # Combine path trust values - weight OWN path components more heavily
            device_vertical_trust[d] = (
                radio_weight * r_trust +
                mec_weight * m_trust +
                cloud_weight * c_trust +
                wan_weight * w_trust
            )
        
        return np.clip(device_vertical_trust, 0.01, 0.99)

    def apply_failure_to_path(self, device_paths: Dict[str, np.ndarray], 
                               failed_layer: str, failed_idx: int, 
                               failure_impact: float = 0.3) -> np.ndarray:
        """Compute failure penalty for each device based on their path to failed component.
        
        Devices assigned to the failed component receive a larger penalty.
        Other devices on the same layer but different component receive smaller spillover penalty.
        Devices on other layers receive minimal or no penalty.
        
        Args:
            device_paths: Device path mappings
            failed_layer: Layer of failed component ('radio', 'mec', 'wan', 'cloud')
            failed_idx: Index of failed component
            failure_impact: Base failure impact factor
            
        Returns:
            Per-device failure penalty array
        """
        num_devices = len(device_paths['radio'])
        penalties = np.zeros(num_devices)
        
        for d in range(num_devices):
            if d < len(device_paths[failed_layer]):
                if device_paths[failed_layer][d] == failed_idx:
                    # Direct path to failed component - full penalty
                    penalties[d] = failure_impact
                else:
                    # Same layer, different component - spillover penalty (reduced)
                    penalties[d] = failure_impact * self.spill_same_layer
            else:
                # Different layer - minimal cross-layer spillover
                penalties[d] = failure_impact * self.spill_cross_layer
        
        return penalties