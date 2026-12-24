"""
Simulation Scenarios Package

This package contains all simulation scenario implementations:
- horizontal_only: S1 - Horizontal Only Trust Simulation
- vertical_only: S2 - Vertical Only Trust Simulation  
- joint_trust: S3 - Joint Trust Simulation
- adversarial: S4 - Adversarial Trust Simulation
- infrastructure_behavior: Infrastructure behavior change scenario management
"""

__version__ = "1.0.0"
__author__ = "IoT Trust Framework Team"

# Import main simulation classes for easy access
from .horizontal_only import HorizontalOnlySimulation
from .vertical_only import VerticalOnlySimulation
from .joint_trust import JointTrustSimulation
from .adversarial import AdversarialSimulation

# Import infrastructure behavior management
from .infrastructure_behavior import (
    InfrastructureType,
    BehaviorChangeType,
    InfrastructureScenario,
    InfrastructureBehaviorManager,
    create_infrastructure_behavior_events
)

__all__ = [
    'HorizontalOnlySimulation',
    'VerticalOnlySimulation', 
    'JointTrustSimulation',
    'AdversarialSimulation',
    'InfrastructureType',
    'BehaviorChangeType',
    'InfrastructureScenario',
    'InfrastructureBehaviorManager',
    'create_infrastructure_behavior_events'
] 