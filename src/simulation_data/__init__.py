"""
Simulation Data Generation Module

This module provides legitimate data generation for IoT trust framework simulations
based on the Coppola model as described in the manuscript.
"""

from .coppola_data_generator import CoppolaDataGenerator
from .copula_data_generator import TrueCopulaDataGenerator
from .temporal_variations import TemporalVariationGenerator
from .service_quality import ServiceQualityGenerator
from .infrastructure import InfrastructureDataGenerator

__all__ = [
    'CoppolaDataGenerator',
    'TrueCopulaDataGenerator',
    'TemporalVariationGenerator',
    'ServiceQualityGenerator',
    'InfrastructureDataGenerator'
] 