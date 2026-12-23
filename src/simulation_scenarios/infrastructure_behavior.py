import sys
import os
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import json

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import centralized configuration
from config import SimulationConfig
from utils.logging_config import get_logger

# Set up logging
logger = get_logger('InfrastructureBehavior')

class InfrastructureType(Enum):
    """Infrastructure component types"""
    MEC = "MEC"
    CLOUD = "Cloud"
    WAN = "WAN"
    RADIO = "Radio"

class BehaviorChangeType(Enum):
    """Types of behavior changes"""
    DEGRADATION = "degradation"
    FAILURE = "failure"
    RECOVERY = "recovery"
    OVERLOAD = "overload"
    CONGESTION = "congestion"
    ADAPTATION = "adaptation"

@dataclass
class InfrastructureScenario:
    """Defines an infrastructure behavior change scenario"""
    scenario_id: str
    description: str
    infrastructure_type: InfrastructureType
    change_type: BehaviorChangeType
    trigger_time: int
    duration: int
    affected_entities: List[str]
    affected_metrics: Dict[str, Dict[str, float]]  # metric_name -> {initial_value, target_value, change_rate}
    recovery_time: Optional[int] = None
    severity: float = 1.0  # 0.0 to 1.0, where 1.0 is maximum impact
    
class InfrastructureBehaviorManager:
    """Manages infrastructure behavior change scenarios"""
    
    def __init__(self, quick_mode: bool = None):
        if quick_mode is None:
            # Get quick_mode from environment or default
            quick_mode = os.environ.get('QUICK_MODE', '0') == '1'
        
        self.quick_mode = quick_mode
        self.scenarios = {}
        self.active_scenarios = {}
        self.scenario_history = []
        self.baseline_metrics = {}
        self.current_time = 0
        
        # Initialize scenarios based on mode
        if self.quick_mode:
            logger.info("Initializing infrastructure behavior scenarios in QUICK MODE")
            self._initialize_quick_scenarios()
        else:
            logger.info("Initializing infrastructure behavior scenarios in FULL MODE")
            self._initialize_scenarios()
        
    def _initialize_quick_scenarios(self):
        """Initialize simplified scenarios for quick testing mode"""
        
        # Quick MEC scenario - simple overload
        self.scenarios["QUICK-MEC-1"] = InfrastructureScenario(
            scenario_id="QUICK-MEC-1",
            description="Quick test: MEC node overload",
            infrastructure_type=InfrastructureType.MEC,
            change_type=BehaviorChangeType.OVERLOAD,
            trigger_time=2,  # Early trigger for quick testing
            duration=3,      # Short duration
            affected_entities=["MEC_1"],
            affected_metrics={
                "trust": {"initial": 0.8, "target": 0.5, "change_rate": -0.1},
                "cpu_utilization": {"initial": 0.6, "target": 0.9, "change_rate": 0.1}
            },
            recovery_time=5,
            severity=0.5
        )
        
        # Quick Cloud scenario - latency spike
        self.scenarios["QUICK-CLD-1"] = InfrastructureScenario(
            scenario_id="QUICK-CLD-1",
            description="Quick test: Cloud latency spike",
            infrastructure_type=InfrastructureType.CLOUD,
            change_type=BehaviorChangeType.CONGESTION,
            trigger_time=3,
            duration=2,
            affected_entities=["Cloud_1"],
            affected_metrics={
                "trust": {"initial": 0.9, "target": 0.7, "change_rate": -0.1},
                "latency": {"initial": 100, "target": 300, "change_rate": 100}
            },
            recovery_time=5,
            severity=0.4
        )
        
        # Quick WAN scenario - packet loss
        self.scenarios["QUICK-WAN-1"] = InfrastructureScenario(
            scenario_id="QUICK-WAN-1",
            description="Quick test: WAN packet loss",
            infrastructure_type=InfrastructureType.WAN,
            change_type=BehaviorChangeType.DEGRADATION,
            trigger_time=4,
            duration=2,
            affected_entities=["WAN_1"],
            affected_metrics={
                "trust": {"initial": 0.8, "target": 0.6, "change_rate": -0.1},
                "packet_loss": {"initial": 1, "target": 5, "change_rate": 2}
            },
            recovery_time=6,
            severity=0.3
        )
        
    def _initialize_scenarios(self):
        """Initialize predefined infrastructure behavior scenarios"""
        
        # MEC Node Behavior Scenarios
        self.scenarios["MEC-D1"] = InfrastructureScenario(
            scenario_id="MEC-D1",
            description="MEC node becomes overloaded (CPU utilization > 90%)",
            infrastructure_type=InfrastructureType.MEC,
            change_type=BehaviorChangeType.OVERLOAD,
            trigger_time=100,
            duration=50,
            affected_entities=["MEC_1"],
            affected_metrics={
                "cpu_utilization": {"initial": 0.6, "target": 0.95, "change_rate": 0.02},
                "latency": {"initial": 50, "target": 200, "change_rate": 5.0},
                "success_rate": {"initial": 0.9, "target": 0.4, "change_rate": -0.02},
                "trust": {"initial": 0.8, "target": 0.3, "change_rate": -0.015}
            },
            recovery_time=150,
            severity=0.8
        )
        
        self.scenarios["MEC-D2"] = InfrastructureScenario(
            scenario_id="MEC-D2",
            description="MEC node fails completely (unavailable)",
            infrastructure_type=InfrastructureType.MEC,
            change_type=BehaviorChangeType.FAILURE,
            trigger_time=200,
            duration=30,
            affected_entities=["MEC_2"],
            affected_metrics={
                "cpu_utilization": {"initial": 0.7, "target": 0.0, "change_rate": -0.1},
                "latency": {"initial": 60, "target": 1000, "change_rate": 50.0},
                "success_rate": {"initial": 0.85, "target": 0.0, "change_rate": -0.1},
                "trust": {"initial": 0.75, "target": 0.1, "change_rate": -0.05}
            },
            recovery_time=230,
            severity=1.0
        )
        
        self.scenarios["MEC-R1"] = InfrastructureScenario(
            scenario_id="MEC-R1",
            description="MEC node gradually recovers after overload",
            infrastructure_type=InfrastructureType.MEC,
            change_type=BehaviorChangeType.RECOVERY,
            trigger_time=250,
            duration=100,
            affected_entities=["MEC_1"],
            affected_metrics={
                "cpu_utilization": {"initial": 0.95, "target": 0.6, "change_rate": -0.01},
                "latency": {"initial": 200, "target": 50, "change_rate": -3.0},
                "success_rate": {"initial": 0.4, "target": 0.9, "change_rate": 0.015},
                "trust": {"initial": 0.3, "target": 0.8, "change_rate": 0.01}
            },
            severity=0.3
        )
        
        # Cloud Service Behavior Scenarios
        self.scenarios["CLD-D1"] = InfrastructureScenario(
            scenario_id="CLD-D1",
            description="Cloud processing latency spikes (network congestion)",
            infrastructure_type=InfrastructureType.CLOUD,
            change_type=BehaviorChangeType.CONGESTION,
            trigger_time=150,
            duration=80,
            affected_entities=["Cloud_1"],
            affected_metrics={
                "latency": {"initial": 100, "target": 500, "change_rate": 8.0},
                "success_rate": {"initial": 0.95, "target": 0.7, "change_rate": -0.008},
                "trust": {"initial": 0.9, "target": 0.6, "change_rate": -0.01},
                "bandwidth": {"initial": 100, "target": 30, "change_rate": -2.0}
            },
            recovery_time=230,
            severity=0.6
        )
        
        self.scenarios["CLD-R1"] = InfrastructureScenario(
            scenario_id="CLD-R1",
            description="Analytics module fails; trust computation paused",
            infrastructure_type=InfrastructureType.CLOUD,
            change_type=BehaviorChangeType.FAILURE,
            trigger_time=250,
            duration=40,
            affected_entities=["Cloud_2"],
            affected_metrics={
                "success_rate": {"initial": 0.98, "target": 0.2, "change_rate": -0.05},
                "trust": {"initial": 0.95, "target": 0.4, "change_rate": -0.03},
                "cpu_utilization": {"initial": 0.5, "target": 0.1, "change_rate": -0.02}
            },
            recovery_time=290,
            severity=0.9
        )
        
        # Radio Access Behavior Scenarios
        self.scenarios["RAN-D1"] = InfrastructureScenario(
            scenario_id="RAN-D1",
            description="Drone-based relay loses mobility → jitter increases",
            infrastructure_type=InfrastructureType.RADIO,
            change_type=BehaviorChangeType.DEGRADATION,
            trigger_time=50,
            duration=120,
            affected_entities=["Radio_1"],
            affected_metrics={
                "jitter": {"initial": 5, "target": 50, "change_rate": 1.5},
                "packet_loss": {"initial": 2, "target": 15, "change_rate": 0.3},
                "signal_strength": {"initial": -60, "target": -85, "change_rate": -0.5},
                "trust": {"initial": 0.8, "target": 0.4, "change_rate": -0.008}
            },
            recovery_time=170,
            severity=0.7
        )
        
        self.scenarios["RAN-D2"] = InfrastructureScenario(
            scenario_id="RAN-D2",
            description="5G RAN capacity decreases (overloaded)",
            infrastructure_type=InfrastructureType.RADIO,
            change_type=BehaviorChangeType.OVERLOAD,
            trigger_time=100,
            duration=60,
            affected_entities=["Radio_2"],
            affected_metrics={
                "bandwidth": {"initial": 80, "target": 20, "change_rate": -2.0},
                "latency": {"initial": 10, "target": 80, "change_rate": 2.5},
                "signal_strength": {"initial": -55, "target": -75, "change_rate": -0.8},
                "trust": {"initial": 0.75, "target": 0.35, "change_rate": -0.012}
            },
            recovery_time=160,
            severity=0.8
        )
        
        self.scenarios["RAN-R1"] = InfrastructureScenario(
            scenario_id="RAN-R1",
            description="Handover to backup RAN occurs",
            infrastructure_type=InfrastructureType.RADIO,
            change_type=BehaviorChangeType.ADAPTATION,
            trigger_time=200,
            duration=30,
            affected_entities=["Radio_1", "Radio_3"],
            affected_metrics={
                "signal_strength": {"initial": -85, "target": -60, "change_rate": 2.0},
                "latency": {"initial": 80, "target": 15, "change_rate": -5.0},
                "trust": {"initial": 0.4, "target": 0.75, "change_rate": 0.025}
            },
            severity=0.2
        )
        
        # WAN (SD-WAN / Satellite) Behavior Scenarios
        self.scenarios["WAN-D1"] = InfrastructureScenario(
            scenario_id="WAN-D1",
            description="SD-WAN path drops SLA guarantees",
            infrastructure_type=InfrastructureType.WAN,
            change_type=BehaviorChangeType.DEGRADATION,
            trigger_time=120,
            duration=90,
            affected_entities=["WAN_1"],
            affected_metrics={
                "latency": {"initial": 15, "target": 100, "change_rate": 2.0},
                "packet_loss": {"initial": 1, "target": 8, "change_rate": 0.2},
                "bandwidth": {"initial": 50, "target": 15, "change_rate": -1.0},
                "trust": {"initial": 0.8, "target": 0.45, "change_rate": -0.008}
            },
            recovery_time=210,
            severity=0.6
        )
        
        self.scenarios["WAN-D2"] = InfrastructureScenario(
            scenario_id="WAN-D2",
            description="Satellite link goes offline",
            infrastructure_type=InfrastructureType.WAN,
            change_type=BehaviorChangeType.FAILURE,
            trigger_time=180,
            duration=50,
            affected_entities=["WAN_2"],
            affected_metrics={
                "packet_loss": {"initial": 2, "target": 100, "change_rate": 5.0},
                "latency": {"initial": 20, "target": 1000, "change_rate": 50.0},
                "success_rate": {"initial": 0.85, "target": 0.0, "change_rate": -0.05},
                "trust": {"initial": 0.75, "target": 0.1, "change_rate": -0.03}
            },
            recovery_time=230,
            severity=1.0
        )
        
        self.scenarios["WAN-R1"] = InfrastructureScenario(
            scenario_id="WAN-R1",
            description="SD-WAN reroutes via backup ISP",
            infrastructure_type=InfrastructureType.WAN,
            change_type=BehaviorChangeType.ADAPTATION,
            trigger_time=240,
            duration=40,
            affected_entities=["WAN_1"],
            affected_metrics={
                "latency": {"initial": 100, "target": 25, "change_rate": -4.0},
                "packet_loss": {"initial": 8, "target": 2, "change_rate": -0.3},
                "bandwidth": {"initial": 15, "target": 45, "change_rate": 1.5},
                "trust": {"initial": 0.45, "target": 0.75, "change_rate": 0.015}
            },
            severity=0.3
        )
        
        logger.info(f"Initialized {len(self.scenarios)} infrastructure behavior scenarios")
    
    def activate_scenario(self, scenario_id: str, current_time: int) -> bool:
        """Activate a scenario at the current time"""
        if scenario_id not in self.scenarios:
            logger.error(f"Scenario {scenario_id} not found")
            return False
        
        scenario = self.scenarios[scenario_id]
        
        # Check if it's time to trigger this scenario
        if current_time >= scenario.trigger_time:
            self.active_scenarios[scenario_id] = {
                'scenario': scenario,
                'start_time': current_time,
                'current_step': 0
            }
            
            logger.warning(f"[SCENARIO ACTIVATED] {scenario_id}: {scenario.description} at t={current_time}")
            
            # Record scenario activation
            self.scenario_history.append({
                'time': current_time,
                'scenario_id': scenario_id,
                'action': 'activated',
                'description': scenario.description
            })
            
            return True
        
        return False
    
    def update_scenarios(self, current_time: int, entities: Dict[str, Dict]) -> Dict[str, Any]:
        """Update all active scenarios and apply their effects"""
        self.current_time = current_time
        scenario_effects = {}
        
        # Check for new scenarios to activate
        for scenario_id, scenario in self.scenarios.items():
            if (scenario_id not in self.active_scenarios and 
                current_time >= scenario.trigger_time):
                self.activate_scenario(scenario_id, current_time)
        
        # Update active scenarios
        scenarios_to_remove = []
        
        for scenario_id, active_info in self.active_scenarios.items():
            scenario = active_info['scenario']
            current_step = active_info['current_step']
            
            # Check if scenario should end
            if current_step >= scenario.duration:
                scenarios_to_remove.append(scenario_id)
                continue
            
            # Apply scenario effects
            effects = self._apply_scenario_effects(scenario, current_step, entities)
            scenario_effects[scenario_id] = effects
            
            # Update step counter
            self.active_scenarios[scenario_id]['current_step'] = current_step + 1
            
            logger.debug(f"[SCENARIO UPDATE] {scenario_id} step {current_step}/{scenario.duration}")
        
        # Remove completed scenarios
        for scenario_id in scenarios_to_remove:
            self._deactivate_scenario(scenario_id, current_time)
        
        # Check for recovery scenarios
        self._check_recovery_scenarios(current_time, entities)
        
        return scenario_effects
    
    def _apply_scenario_effects(self, scenario: InfrastructureScenario, 
                               current_step: int, entities: Dict[str, Dict]) -> Dict[str, Any]:
        """Apply the effects of a scenario to the affected entities"""
        effects = {
            'scenario_id': scenario.scenario_id,
            'affected_entities': [],
            'metric_changes': {}
        }
        
        for entity_id in scenario.affected_entities:
            if entity_id not in entities:
                logger.warning(f"Entity {entity_id} not found for scenario {scenario.scenario_id}")
                continue
            
            entity_effects = {}
            
            for metric_name, metric_config in scenario.affected_metrics.items():
                initial_value = metric_config['initial']
                target_value = metric_config['target']
                change_rate = metric_config['change_rate']
                
                # Calculate current value based on scenario progress
                progress = current_step / scenario.duration
                
                if scenario.change_type == BehaviorChangeType.FAILURE:
                    # Immediate change for failures
                    current_value = target_value
                elif scenario.change_type == BehaviorChangeType.RECOVERY:
                    # Gradual recovery
                    current_value = initial_value + (target_value - initial_value) * progress
                else:
                    # Gradual change for degradation/overload/congestion
                    current_value = initial_value + change_rate * current_step
                    current_value = max(min(current_value, max(initial_value, target_value)), 
                                      min(initial_value, target_value))
                
                # Apply severity factor
                severity_factor = scenario.severity
                if scenario.change_type == BehaviorChangeType.RECOVERY:
                    severity_factor = 1.0 - severity_factor  # Recovery is less severe
                
                # Update entity metrics
                if metric_name in ['cpu_utilization', 'success_rate', 'trust']:
                    # Normalize to 0-1 range
                    current_value = max(0.0, min(1.0, current_value))
                elif metric_name == 'CPU':
                    # CPU percentage (0-100)
                    current_value = max(0, min(100, current_value))
                
                # Store the change
                old_value = entities[entity_id].get(metric_name, initial_value)
                entities[entity_id][metric_name] = current_value
                
                entity_effects[metric_name] = {
                    'old_value': old_value,
                    'new_value': current_value,
                    'change': current_value - old_value
                }
            
            effects['affected_entities'].append(entity_id)
            effects['metric_changes'][entity_id] = entity_effects
            
            logger.debug(f"[SCENARIO EFFECT] {scenario.scenario_id} → {entity_id}: {entity_effects}")
        
        return effects
    
    def _deactivate_scenario(self, scenario_id: str, current_time: int):
        """Deactivate a completed scenario"""
        if scenario_id in self.active_scenarios:
            scenario = self.active_scenarios[scenario_id]['scenario']
            del self.active_scenarios[scenario_id]
            
            logger.info(f"[SCENARIO COMPLETED] {scenario_id}: {scenario.description} at t={current_time}")
            
            # Record scenario completion
            self.scenario_history.append({
                'time': current_time,
                'scenario_id': scenario_id,
                'action': 'completed',
                'description': scenario.description
            })
    
    def _check_recovery_scenarios(self, current_time: int, entities: Dict[str, Dict]):
        """Check if any recovery scenarios should be triggered"""
        for scenario_id, scenario in self.scenarios.items():
            if (scenario.change_type == BehaviorChangeType.RECOVERY and
                scenario.recovery_time and
                current_time >= scenario.recovery_time and
                scenario_id not in self.active_scenarios):
                
                self.activate_scenario(scenario_id, current_time)
    
    def get_scenario_summary(self) -> Dict[str, Any]:
        """Get a summary of all scenarios and their current status"""
        summary = {
            'total_scenarios': len(self.scenarios),
            'active_scenarios': len(self.active_scenarios),
            'completed_scenarios': len([h for h in self.scenario_history if h['action'] == 'completed']),
            'scenario_details': {},
            'history': self.scenario_history
        }
        
        for scenario_id, scenario in self.scenarios.items():
            status = 'pending'
            if scenario_id in self.active_scenarios:
                status = 'active'
            elif any(h['scenario_id'] == scenario_id and h['action'] == 'completed' 
                    for h in self.scenario_history):
                status = 'completed'
            
            summary['scenario_details'][scenario_id] = {
                'description': scenario.description,
                'infrastructure_type': scenario.infrastructure_type.value,
                'change_type': scenario.change_type.value,
                'trigger_time': scenario.trigger_time,
                'duration': scenario.duration,
                'severity': scenario.severity,
                'status': status
            }
        
        return summary
    
    def save_scenario_results(self, output_dir: str = "results"):
        """Save scenario execution results to files"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save scenario summary
        summary = self.get_scenario_summary()
        with open(os.path.join(output_dir, "infrastructure_scenario_summary.json"), 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Save scenario history
        if self.scenario_history:
            history_df = pd.DataFrame(self.scenario_history)
            history_df.to_csv(os.path.join(output_dir, "infrastructure_scenario_history.csv"), index=False)
        
        logger.info(f"Scenario results saved to {output_dir}")

def create_infrastructure_behavior_events(behavior_manager: InfrastructureBehaviorManager, 
                                         simulation_time: int) -> List[Dict[str, Any]]:
    """Create infrastructure behavior change events for the event scheduler"""
    events = []
    
    for scenario_id, scenario in behavior_manager.scenarios.items():
        if scenario.trigger_time < simulation_time:
            events.append({
                "type": "infrastructure_behavior_change",
                "scenario_id": scenario_id,
                "time": scenario.trigger_time,
                "description": scenario.description
            })
    
    logger.info(f"Created {len(events)} infrastructure behavior change events")
    return events

# Example usage and testing
if __name__ == "__main__":
    # Initialize behavior manager
    behavior_manager = InfrastructureBehaviorManager()
    
    # Create sample entities
    entities = {
        "MEC_1": {"trust": 0.8, "cpu_utilization": 0.6, "latency": 50, "success_rate": 0.9},
        "MEC_2": {"trust": 0.75, "cpu_utilization": 0.7, "latency": 60, "success_rate": 0.85},
        "Cloud_1": {"trust": 0.9, "latency": 100, "success_rate": 0.95, "bandwidth": 100},
        "Cloud_2": {"trust": 0.95, "success_rate": 0.98, "cpu_utilization": 0.5},
        "WAN_1": {"trust": 0.8, "latency": 15, "packet_loss": 1, "bandwidth": 50},
        "WAN_2": {"trust": 0.75, "packet_loss": 2, "latency": 20, "success_rate": 0.85},
        "Radio_1": {"trust": 0.8, "jitter": 5, "packet_loss": 2, "signal_strength": -60},
        "Radio_2": {"trust": 0.75, "bandwidth": 80, "latency": 10, "signal_strength": -55},
        "Radio_3": {"trust": 0.7, "signal_strength": -70, "latency": 20}
    }
    
    # Simulate scenario execution
    print("Testing Infrastructure Behavior Scenarios")
    print("=" * 50)
    
    for time_step in range(0, 400, 10):
        effects = behavior_manager.update_scenarios(time_step, entities)
        
        if effects:
            print(f"\nTime {time_step}: Active scenarios: {list(effects.keys())}")
            for scenario_id, effect in effects.items():
                print(f"  {scenario_id}: Affected {len(effect['affected_entities'])} entities")
    
    # Print final summary
    summary = behavior_manager.get_scenario_summary()
    print(f"\nFinal Summary:")
    print(f"Total scenarios: {summary['total_scenarios']}")
    print(f"Completed scenarios: {summary['completed_scenarios']}")
    
    # Save results
    behavior_manager.save_scenario_results()
    print("\nScenario results saved to results/ directory")

