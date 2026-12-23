"""
Data I/O utilities.
Functions for saving simulation results, working with dictionaries, and data files.
"""

import os
import json
import sys
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime
from utils.logging_config import get_logger

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_evidence_defaults

logger = get_logger('DataIO')


class ResultsSaver:
    """Save simulation results to files."""
    
    @staticmethod
    def save_trust_evolution_csv(trust_evolution: np.ndarray,
                                 output_dir: str,
                                 filename: str = "trust_evolution.csv") -> None:
        """
        Save trust evolution to CSV.
        
        Args:
            trust_evolution: Trust evolution array (time_steps, devices)
            output_dir: Output directory
            filename: Output filename
        """
        os.makedirs(output_dir, exist_ok=True)
        pd.DataFrame(trust_evolution).to_csv(
            f"{output_dir}/{filename}", index=False
        )
        logger.info(f"Saved trust evolution to {output_dir}/{filename}")
    
    @staticmethod
    def save_detection_results_csv(detection_dict: Dict[str, Any],
                                   output_dir: str,
                                   filename: str = "adversary_detection.csv") -> None:
        """
        Save adversary detection results to CSV.
        
        Args:
            detection_dict: Dictionary with detection data
            output_dir: Output directory
            filename: Output filename
        """
        os.makedirs(output_dir, exist_ok=True)
        detection_results = pd.DataFrame(detection_dict)
        detection_results.to_csv(f"{output_dir}/{filename}", index=False)
        logger.info(f"Saved detection results to {output_dir}/{filename}")
    
    @staticmethod
    def save_summary_csv(summary: Dict[str, Any],
                        output_dir: str,
                        filename: str = "simulation_summary.csv") -> None:
        """
        Save simulation summary to CSV.
        
        Args:
            summary: Summary dictionary
            output_dir: Output directory
            filename: Output filename
        """
        os.makedirs(output_dir, exist_ok=True)
        pd.DataFrame([summary]).to_csv(f"{output_dir}/{filename}", index=False)
        logger.info(f"Saved summary to {output_dir}/{filename}")
    
    @staticmethod
    def validate_data_before_saving(data: Dict[str, Any], data_name: str = "data") -> bool:
        """
        Validate data before saving: check types, shapes, NaN/Inf values, device indices.
        
        Args:
            data: Data dictionary to validate
            data_name: Name of data for logging
            
        Returns:
            True if valid, False otherwise
        """
        warnings = []
        errors = []
        
        # Validate device type indices
        for key in ['normal_indices', 'malfunctioning_indices', 'adversary_indices',
                   'pure_adversary_indices', 'pure_malfunctioning_indices', 'malicious_malfunctioning_indices']:
            if key in data:
                indices = data[key]
                if isinstance(indices, (list, np.ndarray)):
                    arr = np.array(indices) if isinstance(indices, list) else indices
                    # Check for NaN/Inf
                    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
                        errors.append(f"{key} contains NaN/Inf values")
                    # Check for negative indices
                    if np.any(arr < 0):
                        errors.append(f"{key} contains negative indices")
                    # Check for duplicates
                    if len(arr) != len(np.unique(arr)):
                        warnings.append(f"{key} contains duplicate indices (removing duplicates)")
                        data[key] = np.unique(arr).tolist() if isinstance(indices, list) else np.unique(arr)
                    # Check for out-of-bounds (reasonable upper bound)
                    if np.any(arr >= 10000):
                        warnings.append(f"{key} contains indices >= 10000 (may be invalid)")
        
        # Validate numpy arrays in data
        def validate_array(value, key_path):
            if isinstance(value, np.ndarray):
                # Check for NaN/Inf
                nan_count = np.sum(np.isnan(value))
                inf_count = np.sum(np.isinf(value))
                if nan_count > 0:
                    warnings.append(f"{key_path} contains {nan_count} NaN values ({nan_count/value.size*100:.1f}%)")
                if inf_count > 0:
                    warnings.append(f"{key_path} contains {inf_count} Inf values ({inf_count/value.size*100:.1f}%)")
                # Check shape
                if value.size == 0:
                    warnings.append(f"{key_path} is empty array")
            elif isinstance(value, dict):
                for k, v in value.items():
                    validate_array(v, f"{key_path}.{k}")
            elif isinstance(value, (list, tuple)) and len(value) > 0:
                if isinstance(value[0], (int, float, np.number)):
                    arr = np.array(value)
                    validate_array(arr, key_path)
        
        for key, value in data.items():
            validate_array(value, key)
        
        # Log warnings and errors
        for warning in warnings:
            logger.warning(f"⚠️ Validation warning for {data_name}: {warning}")
        for error in errors:
            logger.error(f"❌ Validation error for {data_name}: {error}")
        
        if errors:
            logger.error(f"❌ Data validation failed for {data_name}: {len(errors)} errors, {len(warnings)} warnings")
            return False
        elif warnings:
            logger.info(f"✅ Data validation passed for {data_name} with {len(warnings)} warnings")
        else:
            logger.debug(f"✅ Data validation passed for {data_name}")
        
        return True
    
    @staticmethod
    def save_json(data: Dict[str, Any] | List[Dict[str, Any]],
                 output_path: str,
                 indent: int = 2,
                 validate: bool = True) -> None:
        """
        Save data to JSON file with proper numpy type conversion and optional validation.
        
        Args:
            data: Data to save (dict or list of dicts)
            output_path: Full output file path
            indent: JSON indentation
            validate: Whether to validate data before saving
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Validate data before saving
        if validate and isinstance(data, dict):
            ResultsSaver.validate_data_before_saving(data, os.path.basename(output_path))
        
        # Convert numpy types to native Python types
        serializable_data = ResultsSaver._convert_to_serializable(data)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_data, f, indent=indent, ensure_ascii=False)
        
        logger.info(f"Saved JSON to {output_path}")
    
    @staticmethod
    def _convert_to_serializable(obj: Any) -> Any:
        """
        Recursively convert numpy types to native Python types.
        
        Args:
            obj: Object to convert
            
        Returns:
            Serializable object
        """
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: ResultsSaver._convert_to_serializable(value)
                   for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [ResultsSaver._convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    @staticmethod
    def save_device_data_json(device_data: List[Dict[str, Any]],
                              output_dir: str,
                              filename: str = "device_data.json") -> None:
        """
        Save device data to JSON.

        Args:
            device_data: List of device dictionaries
            output_dir: Output directory
            filename: Output filename
        """
        output_path = f"{output_dir}/{filename}"
        ResultsSaver.save_json(device_data, output_path)

        # T1.2: also emit a flat CSV carrying the service requirement columns,
        # so the requester's expectation is inspectable without parsing JSON.
        ResultsSaver._save_device_requirements_csv(device_data, output_dir)

    @staticmethod
    def _save_device_requirements_csv(device_data: List[Dict[str, Any]],
                                      output_dir: str) -> None:
        """Emit device_id, service_type and the QoS requirement vector as CSV."""
        try:
            from simulation_scenarios.evidence_scaffold import (
                requirement_columns,
                requirement_row_for,
            )
        except Exception:  # pragma: no cover - scaffold must be importable
            return

        if not device_data:
            return

        cols = ["device_id"] + requirement_columns()
        rows = []
        for device in device_data:
            row = {"device_id": device.get("device_id")}
            row.update(requirement_row_for(device))
            rows.append(row)

        path = f"{output_dir}/device_requirements.csv"
        pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
        logger.info("Wrote device requirements CSV: %s", path)
    
    @staticmethod
    def save_infrastructure_data_json(infrastructure_data: Dict[str, List[Dict[str, Any]]],
                                      output_dir: str,
                                      filename: str = "infrastructure_data.json") -> None:
        """
        Save infrastructure data to JSON.
        
        Args:
            infrastructure_data: Infrastructure data dictionary
            output_dir: Output directory
            filename: Output filename
        """
        output_path = f"{output_dir}/{filename}"
        ResultsSaver.save_json(infrastructure_data, output_path)
    
    @staticmethod
    def save_service_quality_json(service_quality_data: Dict[str, np.ndarray],
                                  output_dir: str,
                                  filename: str = "service_quality_data.json") -> None:
        """
        Save service quality data to JSON.
        
        Args:
            service_quality_data: Service quality dictionary
            output_dir: Output directory
            filename: Output filename
        """
        # Convert numpy arrays to lists
        sq_data_serializable = {}
        for key, value in service_quality_data.items():
            if isinstance(value, np.ndarray):
                sq_data_serializable[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                sq_data_serializable[key] = float(value)
            else:
                sq_data_serializable[key] = value
        
        output_path = f"{output_dir}/{filename}"
        ResultsSaver.save_json(sq_data_serializable, output_path)
    
    @staticmethod
    def save_seed_json(metrics_dict: Dict[str, Any],
                      version_output_dir: str,
                      seed: str | int,
                      validate: bool = True) -> None:
        """
        Save seed-specific JSON file for LaTeX export with validation.
        
        Args:
            metrics_dict: Metrics dictionary
            version_output_dir: Version-specific output directory
            seed: Random seed value
            validate: Whether to validate data before saving
        """
        seed_json_path = f"{version_output_dir}/seed-{seed}.json"
        ResultsSaver.save_json(metrics_dict, seed_json_path, validate=validate)
        logger.info(f"Saved seed JSON to {seed_json_path}")
    
    @staticmethod
    def save_correlation_data(time_correlations: np.ndarray,
                             device_correlations: np.ndarray,
                             output_dir: str) -> None:
        """
        Save trust correlation data to CSV files.
        
        Args:
            time_correlations: Time-based correlations
            device_correlations: Device-based correlations
            output_dir: Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save time correlations
        time_correlation_df = pd.DataFrame({
            'time_step': range(len(time_correlations)),
            'correlation': time_correlations
        })
        time_correlation_df.to_csv(f"{output_dir}/time_correlations.csv", index=False)
        
        # Save device correlations
        device_correlation_df = pd.DataFrame({
            'device_id': range(len(device_correlations)),
            'correlation': device_correlations
        })
        device_correlation_df.to_csv(f"{output_dir}/device_correlations.csv", index=False)
        
        logger.info(f"Saved correlation data to {output_dir}")


class DataConverter:
    """Convert between different data formats."""
    
    @staticmethod
    def prepare_detection_dict(num_devices: int,
                              anomaly_scores: np.ndarray,
                              detected_indices: List[int],
                              ground_truth: Optional[np.ndarray] = None,
                              criteria_scores: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Prepare detection results dictionary for CSV export.
        
        Args:
            num_devices: Total number of devices
            anomaly_scores: Anomaly scores array
            detected_indices: List of detected adversary indices
            ground_truth: Optional ground truth labels
            criteria_scores: Optional criteria scores dictionary
            
        Returns:
            Dictionary ready for DataFrame conversion
        """
        detection_dict = {
            'device_id': list(range(num_devices)),
            'anomaly_score': anomaly_scores.tolist() if isinstance(anomaly_scores, np.ndarray) else anomaly_scores,
            'is_adversary': [i in detected_indices for i in range(num_devices)],
            'is_ground_truth_adversary': ground_truth.tolist() if ground_truth is not None else [False] * num_devices
        }
        
        # Add cross-layer features if available
        if criteria_scores:
            cross_layer_features = [
                ('hv_divergence_level', 'hv_divergence_level_raw'),
                ('hv_divergence_trend', 'hv_divergence_trend_raw'),
                ('hv_slope_mismatch', 'hv_slope_mismatch_raw'),
                ('layer_weighted_isolation', 'layer_weighted_isolation_raw'),
                ('peer_isolation', 'peer_isolation_raw')
            ]
            for feature_norm, feature_raw in cross_layer_features:
                feature_array = None
                if feature_raw in criteria_scores:
                    feature_array = criteria_scores[feature_raw]
                elif feature_norm in criteria_scores:
                    feature_array = criteria_scores[feature_norm]
                
                if feature_array is not None and isinstance(feature_array, np.ndarray) and len(feature_array) == num_devices:
                    detection_dict[feature_norm] = feature_array.tolist()
        
        return detection_dict
    
    @staticmethod
    def prepare_summary_dict(scenario_name: str,
                            num_devices: int,
                            num_time_steps: int,
                            results: Dict[str, Any],
                            additional_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Prepare simulation summary dictionary.
        
        Args:
            scenario_name: Scenario name
            num_devices: Number of devices
            num_time_steps: Number of time steps
            results: Results dictionary
            additional_metrics: Optional additional metrics
            
        Returns:
            Summary dictionary
        """
        # Metrics defaults come from evidence_defaults.yaml, not literals.
        ed = load_evidence_defaults()
        summary = {
            'scenario': scenario_name,
            'num_devices': num_devices,
            'num_time_steps': num_time_steps,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add trust metrics
        if 'trust_evolution' in results:
            trust_evolution = results['trust_evolution']
            summary['final_avg_trust'] = float(np.mean(trust_evolution[-1]))
            summary['trust_variance_avg'] = float(np.mean(np.var(trust_evolution, axis=0)))
        
        # Add detection metrics
        if 'adversary_detection' in results:
            det = results['adversary_detection']
            if det is not None:
                summary['num_adversaries_detected'] = len(det.get('detected_indices', []))
                summary['detection_rate'] = det.get('detection_rate', ed.get('metrics','detection_rate'))

                if det.get('performance_metrics'):
                    metrics = det['performance_metrics']
                    summary.update({
                        'precision': metrics.get('precision', ed.get('metrics','precision')),
                        'recall': metrics.get('recall', ed.get('metrics','recall')),
                        'f1': metrics.get('f1_score', ed.get('metrics','f1_score')),
                        'accuracy': metrics.get('accuracy', ed.get('metrics','accuracy'))
                    })
        
        # Add additional metrics
        if additional_metrics:
            summary.update(additional_metrics)
        
        return summary
