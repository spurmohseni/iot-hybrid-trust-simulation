"""
Attack and Defense mechanisms module.
Core attack pattern generation and defense algorithms for adversary detection.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from utils.logging_config import get_logger

logger = get_logger('AttackDefense')


class AttackPatternGenerator:
    """Generate attack patterns for adversaries."""
    
    def __init__(self, config, adversary_indices: np.ndarray, num_devices: int):
        self.config = config
        self.adversary_indices = adversary_indices
        self.num_devices = num_devices
        self.attack_types = ['sybil', 'bad_mouthing', 'collusion', 'on_off', 'selective']
    
    def generate_attack_patterns(self) -> Dict[int, Dict[str, Any]]:
        """Generate attack patterns for adversaries using config."""
        attack_patterns = {}
        attack_config = self.config.adversarial_scenario_config['attack_patterns']
        
        for i, adv_idx in enumerate(self.adversary_indices):
            # Assign attack type
            attack_type = self.attack_types[i % len(self.attack_types)]
            
            # Generate attack parameters from config
            if attack_type == 'sybil':
                sybil_cfg = attack_config['sybil']
                pattern = {
                    'type': 'sybil',
                    'num_identities': np.random.randint(*sybil_cfg['num_identities_range']),
                    'identity_switch_interval': np.random.randint(*sybil_cfg['identity_switch_interval_range'])
                }
            elif attack_type == 'bad_mouthing':
                bad_mouth_cfg = attack_config['bad_mouthing']
                pattern = {
                    'type': 'bad_mouthing',
                    'target_devices': np.random.choice(
                        [idx for idx in range(self.num_devices) if idx not in self.adversary_indices],
                        size=min(5, self.num_devices - len(self.adversary_indices)),
                        replace=False
                    ),
                    'false_rating_intensity': np.random.uniform(*bad_mouth_cfg['false_rating_intensity_range'])
                }
            elif attack_type == 'collusion':
                collusion_cfg = attack_config['collusion']
                pattern = {
                    'type': 'collusion',
                    'colluding_partners': [idx for idx in self.adversary_indices if idx != adv_idx][:collusion_cfg['max_partners']],
                    'coordination_strength': np.random.uniform(*collusion_cfg['coordination_strength_range'])
                }
            elif attack_type == 'on_off':
                on_off_cfg = attack_config['on_off']
                pattern = {
                    'type': 'on_off',
                    'good_behavior_duration': np.random.randint(*on_off_cfg['good_behavior_duration_range']),
                    'bad_behavior_duration': np.random.randint(*on_off_cfg['bad_behavior_duration_range']),
                    'behavior_switch_probability': on_off_cfg['behavior_switch_probability']
                }
            elif attack_type == 'selective':
                selective_cfg = attack_config['selective']
                pattern = {
                    'type': 'selective',
                    'target_criteria': selective_cfg['target_criteria'],
                    'attack_probability': np.random.uniform(*selective_cfg['attack_probability_range'])
                }
            
            attack_patterns[adv_idx] = pattern
        
        return attack_patterns


class DefenseMechanism:
    """Defense mechanisms for trust protection."""
    
    def __init__(self, config):
        self.config = config
        self.defense_mechanisms = self._initialize_defense_mechanisms()
    
    def _initialize_defense_mechanisms(self) -> Dict[str, Any]:
        """Initialize defense mechanisms from config."""
        rt_config = self.config.real_time_defense_config
        defense_thresholds = rt_config['defense_thresholds']
        
        return {
            'trust_threshold': self.config.get_scenario_params('S4').get('trust_threshold', 
                                                                          self.config.deployment_params.get('trust_threshold', 0.3)),
            'variance_threshold': defense_thresholds['variance_threshold'],
            'isolation_threshold': defense_thresholds['isolation_threshold'],
            'recovery_mechanism': True,
            'collaborative_filtering': True,
            'anomaly_detection': True,
            'rt_spike_detection': rt_config['rt_spike_detection']['enabled'],
            'spike_threshold': rt_config['rt_spike_detection']['spike_threshold'],
            'max_increase_per_step': rt_config['rt_spike_detection']['max_increase_per_step'],
            'collusion_detection': rt_config['collusion_detection']['enabled'],
            'collusion_window': rt_config['collusion_detection']['collusion_window'],
            'collusion_corr_threshold': rt_config['collusion_detection']['collusion_corr_threshold'],
            'collusion_penalty': rt_config['collusion_detection']['collusion_penalty']
        }
    
    def apply_defenses(self, current_trust: np.ndarray, attack_events: List[Dict], 
                      trust_history: List[np.ndarray], flags_tracker: Optional[Any] = None,
                      time_step: Optional[int] = None, flags_for_step: Optional[Dict] = None) -> np.ndarray:
        """
        Apply defense mechanisms to trust values.
        
        Args:
            current_trust: Current trust values
            attack_events: List of attack events
            trust_history: History of trust values
            flags_tracker: Optional object with real_time_flags attribute for tracking
            time_step: Optional time step (for backward compatibility)
            flags_for_step: Optional flags dictionary to update (for backward compatibility)
            
        Returns:
            Defended trust values
        """
        defended_trust = current_trust.copy()
        
        # Initialize flags if not provided
        if flags_for_step is None:
            flags_for_step = {
                'time_step': time_step if time_step is not None else (getattr(flags_tracker, '_time_step', 0) if flags_tracker else 0),
                'spike_indices': [],
                'collusion_indices': []
            }
        
        # Real-time spike detection
        if self.defense_mechanisms.get('rt_spike_detection', True) and len(trust_history) > 0:
            previous = trust_history[-1]
            delta = current_trust - previous
            spike_threshold = self.defense_mechanisms.get('spike_threshold', 0.08)
            max_increase = self.defense_mechanisms.get('max_increase_per_step', 0.02)
            spike_indices = np.where(delta > spike_threshold)[0]
            
            if spike_indices.size > 0:
                # Exclude devices with high variance (malfunctioning behavior)
                if len(trust_history) > 1:
                    trust_variance = np.var([h[spike_indices] for h in list(trust_history)[-5:]], axis=0)
                    high_variance_threshold = np.percentile(trust_variance, 75)
                    coordinated_spikes = spike_indices[trust_variance < high_variance_threshold]
                else:
                    coordinated_spikes = spike_indices
                
                if len(coordinated_spikes) > 0:
                    defended_trust[coordinated_spikes] = np.minimum(
                        defended_trust[coordinated_spikes], 
                        previous[coordinated_spikes] + max_increase
                    )
                    flags_for_step['spike_indices'] = coordinated_spikes.tolist()
                # DIAGNOSTIC: Log when spike detection doesn't trigger (only occasionally)
                elif time_step is not None and time_step % 20 == 0:
                    spike_threshold = self.defense_mechanisms.get('spike_threshold', 0.08)
                    max_delta = np.max(current_delta) if len(current_delta) > 0 else 0.0
                    if max_delta > 0 and max_delta < spike_threshold:
                        logger.debug(f"Spike detection: max_delta={max_delta:.3f} < threshold={spike_threshold:.3f}")
        
        # Collusion detection
        if self.defense_mechanisms.get('collusion_detection', True) and len(trust_history) >= 2:
            window = min(self.defense_mechanisms.get('collusion_window', 5), len(trust_history))
            recent = np.array(list(trust_history)[-window:] + [current_trust])
            deltas = np.diff(recent, axis=0)
            current_delta = deltas[-1]
            candidate_indices = np.where(current_delta > self.defense_mechanisms.get('spike_threshold', 0.08) / 2)[0]
            
            colluders = set()
            if candidate_indices.size >= 2 and deltas.shape[0] >= 2:
                sub = deltas[:, candidate_indices]
                corr = np.corrcoef(sub.T)
                thr = self.defense_mechanisms.get('collusion_corr_threshold', 0.85)
                
                for i in range(corr.shape[0]):
                    for j in range(i+1, corr.shape[0]):
                        if corr[i, j] >= thr:
                            colluders.add(candidate_indices[i])
                            colluders.add(candidate_indices[j])
            
            if len(colluders) > 0:
                if len(trust_history) > 1:
                    colluder_array = np.array(list(colluders))
                    trust_variance = np.var([h[colluder_array] for h in list(trust_history)[-5:]], axis=0)
                    high_variance_threshold = np.percentile(trust_variance, 75)
                    coordinated_colluders = colluder_array[trust_variance < high_variance_threshold]
                else:
                    coordinated_colluders = np.array(list(colluders))
                
            if len(coordinated_colluders) > 0:
                penalty = self.defense_mechanisms.get('collusion_penalty', 0.10)
                defended_trust[coordinated_colluders] *= (1.0 - penalty)
                flags_for_step['collusion_indices'] = sorted(coordinated_colluders.tolist())
            # DIAGNOSTIC: Log when collusion detection doesn't trigger
            elif len(candidate_indices) >= 2:
                # Check why collusion wasn't detected (for debugging)
                if deltas.shape[0] >= 2:
                    sub = deltas[:, candidate_indices]
                    corr = np.corrcoef(sub.T)
                    max_corr = np.max(corr[np.triu_indices_from(corr, k=1)])
                    thr = self.defense_mechanisms.get('collusion_corr_threshold', 0.85)
                    if max_corr < thr:
                        # Log diagnostic info (only occasionally to avoid spam)
                        if time_step is not None and time_step % 20 == 0:
                            logger.debug(f"Collusion detection: {len(candidate_indices)} candidates, max_corr={max_corr:.3f} < threshold={thr:.3f}")
        
        # Anomaly detection
        if self.defense_mechanisms['anomaly_detection']:
            trust_mean = np.mean(current_trust)
            trust_std = np.std(current_trust)
            low_trust_devices = np.where(current_trust < trust_mean - 2 * trust_std)[0]
            
            for device in low_trust_devices:
                if current_trust[device] < self.defense_mechanisms['trust_threshold']:
                    min_trust = self.config.real_time_defense_config['defense_thresholds']['minimum_trust']
                    defended_trust[device] = max(defended_trust[device], min_trust)
        
        # Collaborative filtering
        if self.defense_mechanisms['collaborative_filtering']:
            for event in attack_events:
                if event['type'] == 'bad_mouthing':
                    target = event['target']
                    restoration_factor = self.config.adversarial_scenario_config['collaborative_filtering']['restoration_factor']
                    defended_trust[target] *= restoration_factor
        
        # Record flags for diagnostics if tracker provided
        if flags_tracker and hasattr(flags_tracker, 'real_time_flags'):
            flags_tracker.real_time_flags.append(flags_for_step)
        
        return np.clip(defended_trust, 0, 1)


class AttackExecutor:
    """Execute various attack strategies during trust interactions."""
    
    def __init__(self, adversary_indices: np.ndarray, normal_indices: np.ndarray):
        self.adversary_indices = set(adversary_indices)
        self.normal_indices = set(normal_indices)
        self.attack_states = {}
    
    def execute_adaptive_sybil_attack(self, device_a: int, device_b: int, 
                                     current_trust: np.ndarray, time_step: int) -> float:
        """
        Adaptive Sybil Attack: Learns from detection attempts and adapts behavior.
        
        Returns:
            Trust boost amount (positive) or 0.0
        """
        attacker = device_a if device_a in self.adversary_indices else (device_b if device_b in self.adversary_indices else None)
        if attacker is None:
            return 0.0
        
        if attacker not in self.attack_states:
            self.attack_states[attacker] = {
                'type': 'sybil',
                'detection_attempts': 0,
                'adaptation_rate': 0.1,
                'identity_switch_interval': 8,
                'trust_boost_amount': 0.15
            }
        
        state = self.attack_states[attacker]
        
        # Learn from previous detection attempts
        if state['detection_attempts'] > 0:
            state['identity_switch_interval'] = max(5, 
                state['identity_switch_interval'] * (1 - state['adaptation_rate']))
            state['trust_boost_amount'] = max(0.05, 
                state['trust_boost_amount'] * (1 - state['adaptation_rate']))
        
        # Execute Sybil attack with adaptive parameters
        if time_step % state['identity_switch_interval'] == 0:
            return state['trust_boost_amount'] * np.random.uniform(1.0, 1.5)
        return 0.0
    
    def execute_contextual_bad_mouthing(self, device_a: int, device_b: int,
                                        current_trust: np.ndarray, time_step: int,
                                        calculate_centrality_fn) -> float:
        """
        Contextual Bad-Mouthing: Strategic targeting based on network topology.
        
        Args:
            calculate_centrality_fn: Function to calculate device centrality
            
        Returns:
            Trust degradation amount (negative) or 0.0
        """
        attacker = device_a if device_a in self.adversary_indices else (device_b if device_b in self.adversary_indices else None)
        target = device_b if device_a in self.adversary_indices else device_a
        
        if attacker is None:
            return 0.0
        
        if attacker not in self.attack_states:
            self.attack_states[attacker] = {
                'type': 'bad_mouthing',
                'target_selection_strategy': 'high_centrality',
                'attack_timing_strategy': 'opportunistic',
                'false_rating_intensity': 0.3
            }
        
        state = self.attack_states[attacker]
        
        # Select targets based on network topology (high centrality + high trust)
        if current_trust[target] > 0.6:
            centrality_score = calculate_centrality_fn(target, current_trust)
            if centrality_score > 0.7:
                if np.random.rand() < 0.3:
                    return -state['false_rating_intensity'] * np.random.uniform(0.8, 1.2)
        return 0.0
    
    def execute_stochastic_on_off(self, device_a: int, device_b: int,
                                 current_trust: np.ndarray, time_step: int,
                                 calculate_network_stress_fn) -> float:
        """
        Stochastic On-Off Attack: Non-deterministic timing patterns.
        
        Args:
            calculate_network_stress_fn: Function to calculate network stress
            
        Returns:
            Trust change amount (positive or negative)
        """
        attacker = device_a if device_a in self.adversary_indices else (device_b if device_b in self.adversary_indices else None)
        if attacker is None:
            return 0.0
        
        if attacker not in self.attack_states:
            self.attack_states[attacker] = {
                'type': 'on_off',
                'current_phase': 'good',
                'phase_duration': 0,
                'phase_transition_probability': 0.1,
                'base_cycle_length': 20
            }
        
        state = self.attack_states[attacker]
        
        # Stochastic phase transitions
        if np.random.rand() < state['phase_transition_probability']:
            if state['current_phase'] == 'good':
                network_stress = calculate_network_stress_fn(current_trust)
                transition_prob = 0.05 + 0.1 * network_stress
                if np.random.rand() < transition_prob:
                    state['current_phase'] = 'bad'
                    state['phase_duration'] = 0
            else:
                transition_prob = 0.1 * np.exp(-state['phase_duration'] / 10)
                if np.random.rand() < transition_prob:
                    state['current_phase'] = 'good'
                    state['phase_duration'] = 0
        
        state['phase_duration'] += 1
        
        # Execute phase-appropriate behavior
        if state['current_phase'] == 'good':
            return 0.05 * np.random.uniform(0.8, 1.2)
        else:
            return -0.03 * np.random.uniform(0.8, 1.2)
    
    def execute_reputation_hijacking(self, device_a: int, device_b: int,
                                    current_trust: np.ndarray, time_step: int) -> float:
        """
        Reputation Hijacking: Steals legitimate device identities.
        
        Returns:
            Trust boost amount (positive) or 0.0
        """
        attacker = device_a if device_a in self.adversary_indices else (device_b if device_b in self.adversary_indices else None)
        target = device_b if device_a in self.adversary_indices else device_a
        
        if attacker is None:
            return 0.0
        
        if attacker not in self.attack_states:
            self.attack_states[attacker] = {
                'type': 'reputation_hijacking',
                'hijacked_identities': [],
                'hijacking_success_rate': 0.3,
                'identity_steal_probability': 0.1
            }
        
        state = self.attack_states[attacker]
        
        # Attempt to hijack high-trust device identity
        if (target in self.normal_indices and 
            current_trust[target] > 0.7 and 
            np.random.rand() < state['identity_steal_probability']):
            
            if np.random.rand() < state['hijacking_success_rate']:
                state['hijacked_identities'].append(target)
                return current_trust[target] * 0.2
        
        return 0.0

