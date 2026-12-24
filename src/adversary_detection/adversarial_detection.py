"""
Adversarial scenario detection implementation.
Detection logic for adversarial trust scenarios (S4).
"""

import numpy as np
from typing import Dict, Any, Optional
from .adversary_detection import AdversaryDetection
from utils.logging_config import get_logger

logger = get_logger('AdversarialScenarioDetection')


class AdversarialScenarioDetection:
    """Detect adversaries in adversarial scenarios using proper AdversaryDetection module with ROC generation."""
    
    def __init__(self, config, scenario_code: str = 'S4'):
        """
        Initialize adversarial scenario detection.
        
        Args:
            config: Simulation configuration
            scenario_code: Scenario code (default: 'S4')
        """
        self.config = config
        self.scenario_code = scenario_code
        # Initialize the adversary detection module (scenario-specific overrides enabled)
        self.detector = AdversaryDetection(config, scenario_code=scenario_code)
    
    def detect_adversaries(self, trust_evolution: np.ndarray,
                          adversary_indices: np.ndarray,
                          horizontal_trust: Optional[np.ndarray] = None,
                          vertical_trust: Optional[np.ndarray] = None,
                          results: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Detect adversaries using proper AdversaryDetection module with ROC generation.
        
        Args:
            trust_evolution: Trust evolution matrix [time_steps x num_devices]
            adversary_indices: Ground truth adversary indices
            horizontal_trust: Optional horizontal trust evolution
            vertical_trust: Optional vertical trust evolution
            results: Optional results dictionary to update
            
        Returns:
            Detection results dictionary
        """
        logger.info("Detecting adversaries using proper AdversaryDetection module...")
        
        # Create ground truth array
        ground_truth = np.zeros(trust_evolution.shape[1], dtype=bool)
        ground_truth[adversary_indices] = True
        
        # Run detection with ROC curve generation
        # Pass horizontal and vertical trust separately to enable cross-layer feature computation
        detection_result = self.detector.detect_adversaries(
            trust_evolution=trust_evolution,
            horizontal_trust=horizontal_trust,
            vertical_trust=vertical_trust,
            ground_truth=ground_truth
        )
        
        # Store results in the expected format
        detection_results = {
            'detected_adversaries': detection_result.detected_indices.tolist(),
            'true_adversaries': list(adversary_indices),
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
        
        logger.info(f"Adversary detection - Precision: {detection_results['precision']:.3f}, "
                   f"Recall: {detection_results['recall']:.3f}, "
                   f"F1: {detection_results['f1_score']:.3f}, "
                   f"AUC-ROC: {detection_results['auc_roc']:.3f}, "
                   f"AUC-PR: {detection_results['auc_pr']:.3f}")
        
        return detection_results

