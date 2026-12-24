"""
Visualization package for simulation results.
Organized into modules for different types of visualizations.
"""

from .trust_plots import TrustEvolutionPlotter, TrustCorrelationPlotter, TrustNetworkPlotter
from .detection_plots import DetectionPlotter, MalfunctionTriagePlotter
from .interdependence_plots import TrustInterdependencePlotter
from .cross_layer_plots import CrossLayerFeaturePlotter
from .adversarial_plots import AdversarialPlotter
from .infrastructure_plots import InfrastructurePlotter
from .common_plots import plot_trust_evolution_base, plot_trust_correlation_base
from .result_aggregation import (
    aggregate_s1_detection_data,
    aggregate_s3_detection_data,
    aggregate_s4_detection_data
)
from .generate_aggregated_images import (
    generate_all_aggregated_images,
    generate_s1_aggregated_images,
    generate_s3_aggregated_images,
    generate_s4_aggregated_images
)

__all__ = [
    'TrustEvolutionPlotter',
    'TrustCorrelationPlotter',
    'TrustNetworkPlotter',
    'DetectionPlotter',
    'MalfunctionTriagePlotter',
    'TrustInterdependencePlotter',
    'CrossLayerFeaturePlotter',
    'AdversarialPlotter',
    'InfrastructurePlotter',
    'plot_trust_evolution_base',
    'plot_trust_correlation_base',
    'aggregate_s1_detection_data',
    'aggregate_s3_detection_data',
    'aggregate_s4_detection_data',
    'generate_all_aggregated_images',
    'generate_s1_aggregated_images',
    'generate_s3_aggregated_images',
    'generate_s4_aggregated_images'
]
