"""
Joint adversary detection implementation.
Detection logic for joint (horizontal + vertical) trust scenarios.
"""

import numpy as np
from typing import Dict, Any, Optional
from .adversary_detection import AdversaryDetection
from utils.logging_config import get_logger

logger = get_logger('JointAdversaryDetection')


class JointAdversaryDetection:
    """Detect adversaries in joint trust scenarios."""
    
    def __init__(self, config, adversary_detector: Optional[AdversaryDetection] = None):
        """
        Initialize joint adversary detection.
        
        Args:
            config: Simulation configuration
            adversary_detector: Optional pre-initialized AdversaryDetection instance
        """
        self.config = config
        self.adversary_detector = adversary_detector or AdversaryDetection(config)
    
    def detect_adversaries(self, joint_trust_evolution: np.ndarray,
                          relationship_matrix: np.ndarray,
                          adversary_ground_truth: np.ndarray,
                          horizontal_trust: Optional[np.ndarray] = None,
                          vertical_trust: Optional[np.ndarray] = None,
                          results: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Detect adversaries using joint trust evolution with corrected detection.
        
        Args:
            joint_trust_evolution: Joint trust evolution matrix [time_steps x num_devices]
            relationship_matrix: Device relationship matrix
            adversary_ground_truth: Ground truth adversary indices
            horizontal_trust: Optional horizontal trust evolution
            vertical_trust: Optional vertical trust evolution
            results: Optional results dictionary to update
            
        Returns:
            Detection results dictionary
        """
        logger.info("Detecting adversaries using joint trust evolution...")
        
        if joint_trust_evolution is None:
            raise ValueError("Joint trust must be computed first")
        
        # Use corrected adversary detection on joint trust evolution
        # Transpose to match expected format [time_steps x num_devices]
        detection_result = self.adversary_detector.detect_adversaries(
            trust_evolution=joint_trust_evolution,
            device_relationships=relationship_matrix,
            ground_truth=adversary_ground_truth,
            horizontal_trust=horizontal_trust,
            vertical_trust=vertical_trust
        )
        
        # Store comprehensive results
        detection_results = {
            'detected_indices': detection_result.detected_indices,
            'anomaly_scores': detection_result.anomaly_scores,
            'criteria_scores': detection_result.criteria_scores,
            'detection_threshold': detection_result.detection_threshold,
            'detection_rate': detection_result.detection_rate,
            'performance_metrics': detection_result.performance_metrics,
            'roc_curves': detection_result.roc_curves,  # Store ROC curves for AUC extraction
            'ground_truth': adversary_ground_truth
        }
        
        # Log results
        if detection_result.performance_metrics:
            metrics = detection_result.performance_metrics
            logger.info(f"Adversary detection completed:")
            logger.info(f"  Detection rate: {detection_result.detection_rate:.1%}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1-score: {metrics['f1_score']:.3f}")
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
        else:
            logger.info(f"Adversary detection completed. Detection rate: {detection_result.detection_rate:.1%}")
        
        return detection_results

