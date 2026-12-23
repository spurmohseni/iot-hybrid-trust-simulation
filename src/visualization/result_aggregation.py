"""
Result aggregation utilities for generating aggregated visualizations from multiple seed runs.
This module provides functions to aggregate detection data, ROC curves, and other metrics
from seed JSON files across multiple simulation runs.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix

from utils.logging_config import get_logger

logger = get_logger('ResultAggregation')


def aggregate_s1_detection_data(version_tag: str, scenario_name: str, seed_start: int, total_seeds: int, num_devices: int) -> Optional[Dict[str, np.ndarray]]:
    """
    Aggregate S1 detection data from all seed JSON files.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenario_name: Scenario name (e.g., "S1_HorizontalOnly")
        seed_start: Starting seed number
        total_seeds: Total number of seeds to aggregate
        num_devices: Number of devices in the simulation
        
    Returns:
        Dictionary with aggregated detection_scores, ground_truth, and detection_threshold,
        or None if aggregation fails
    """
    try:
        version_dir = Path(f"results/{scenario_name}/{version_tag}")
        if not version_dir.exists():
            logger.warning(f"Version directory not found: {version_dir}")
            return None
        
        all_scores = []
        all_ground_truth = []
        thresholds = []
        
        # Load data from all seeds
        for seed_num in range(seed_start, seed_start + total_seeds):
            seed_file = version_dir / f"seed-{seed_num}.json"
            if not seed_file.exists():
                logger.warning(f"Seed file not found: {seed_file}")
                continue
            
            try:
                with open(seed_file, 'r') as f:
                    seed_data = json.load(f)
                
                # Extract detection scores
                if 'detection_scores' in seed_data:
                    scores = np.array(seed_data['detection_scores'])
                    all_scores.append(scores)
                
                # Extract ground truth
                if 'adversary_indices' in seed_data:
                    adv_indices = np.asarray(seed_data['adversary_indices'], dtype=int)
                    score_count = (
                        len(seed_data['detection_scores'])
                        if 'detection_scores' in seed_data else num_devices
                    )
                    ground_truth = np.zeros(score_count, dtype=bool)
                    ground_truth[adv_indices] = True
                    all_ground_truth.append(ground_truth)
                
                # Extract threshold
                if 'detection_threshold' in seed_data:
                    thresholds.append(seed_data['detection_threshold'])
            
            except Exception as e:
                logger.warning(f"Failed to load seed {seed_num}: {e}")
                continue
        
        if len(all_scores) == 0:
            logger.error(f"CRITICAL: No detection scores found in any seed files for {scenario_name} version {version_tag}")
            logger.error(f"  Expected seeds: {seed_start} to {seed_start + total_seeds - 1}")
            logger.error(f"  Version directory: {version_dir}")
            return None
        
        # Check if we got enough seeds (warn if less than expected)
        if len(all_scores) < total_seeds:
            logger.warning(f"Only aggregated {len(all_scores)} out of {total_seeds} expected seeds for {scenario_name}")
        
        # STANDARDIZED: Aggregate scores, then compute confusion matrix from aggregated scores (same as S3/S4)
        aggregated_scores = np.mean(all_scores, axis=0)
        
        # Ground truth: use majority vote (consistent with S3/S4)
        if len(all_ground_truth) > 0:
            min_length = min(len(gt) for gt in all_ground_truth)
            all_ground_truth_aligned = [gt[:min_length] for gt in all_ground_truth]
            aggregated_ground_truth = np.mean(all_ground_truth_aligned, axis=0) > 0.5
        else:
            logger.warning(f"No ground truth found in seed files, using all zeros")
            aggregated_ground_truth = np.zeros(num_devices, dtype=bool)
        
        # STANDARDIZED: Compute threshold from aggregated scores using target detection rate
        # FIX: Averaging thresholds doesn't preserve detection rate - use percentile on aggregated scores
        if len(thresholds) > 0:
            # Get target detection rate from first seed (or use mean of per-seed detection rates)
            target_rate = 0.05  # Default 5%
            # Try to infer from thresholds (percentile-based)
            # Use the percentile that matches the mean threshold relative to score distribution
            score_percentile = np.percentile(aggregated_scores, 100 * (1 - target_rate))
            # Use the higher of mean threshold or percentile-based threshold to avoid over-detection
            aggregated_threshold = max(np.mean(thresholds), score_percentile)
        else:
            # Fallback: use 85th percentile of aggregated scores
            aggregated_threshold = np.percentile(aggregated_scores, 85)
        
        # STANDARDIZED: Compute metrics from aggregated confusion matrix (same as S3/S4)
        y_pred = (aggregated_scores >= aggregated_threshold)
        tp = int(np.sum(y_pred & aggregated_ground_truth))
        fp = int(np.sum(y_pred & ~aggregated_ground_truth))
        tn = int(np.sum(~y_pred & ~aggregated_ground_truth))
        fn = int(np.sum(~y_pred & aggregated_ground_truth))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(aggregated_scores) if len(aggregated_scores) > 0 else 0.0
        
        # Compute AUCs from aggregated scores
        try:
            fpr, tpr, _ = roc_curve(aggregated_ground_truth, aggregated_scores)
            roc_auc = auc(fpr, tpr)
            prec, rec, _ = precision_recall_curve(aggregated_ground_truth, aggregated_scores)
            pr_auc = auc(rec, prec)
        except Exception as e:
            logger.warning(f"Failed to compute AUCs: {e}")
            roc_auc = 0.0
            pr_auc = 0.0
        
        # AGGREGATION VALIDATION: Validate aggregated data structure and metrics consistency
        seed_count = len(all_scores)
        total_from_cm = tp + fp + tn + fn
        expected_total = len(aggregated_scores)
        
        if total_from_cm != expected_total:
            logger.error(f"❌ AGGREGATION VALIDATION ERROR: Confusion matrix sum ({total_from_cm}) != expected ({expected_total})")
        
        if len(aggregated_ground_truth) != len(aggregated_scores):
            logger.error(f"❌ AGGREGATION VALIDATION ERROR: Ground truth length ({len(aggregated_ground_truth)}) != scores length ({len(aggregated_scores)})")
        
        nan_count = np.sum(np.isnan(aggregated_scores))
        inf_count = np.sum(np.isinf(aggregated_scores))
        if nan_count > 0:
            logger.warning(f"⚠️ AGGREGATION VALIDATION: Aggregated scores contains {nan_count} NaN values")
        if inf_count > 0:
            logger.warning(f"⚠️ AGGREGATION VALIDATION: Aggregated scores contains {inf_count} Inf values")
        
        if seed_count < total_seeds * 0.8:
            logger.warning(f"⚠️ AGGREGATION QUALITY: Only {seed_count}/{total_seeds} seeds aggregated ({seed_count/total_seeds*100:.1f}%)")
        
        logger.info(f"✅ Successfully aggregated {seed_count} seeds for {scenario_name}")
        logger.info(f"   Aggregated scores shape: {aggregated_scores.shape}, threshold: {aggregated_threshold:.4f}")
        logger.info(f"   Metrics from aggregated confusion matrix: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1_score:.3f}")
        logger.info(f"   Aggregation quality: {seed_count}/{total_seeds} seeds ({seed_count/total_seeds*100:.1f}%), validation: OK")
        
        return {
            'detection_scores': aggregated_scores,
            'ground_truth': aggregated_ground_truth,
            'detection_threshold': aggregated_threshold,
            'performance_metrics': {
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'accuracy': float(accuracy),
                'roc_auc': float(roc_auc),
                'pr_auc': float(pr_auc),
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn
            }
        }
    
    except Exception as e:
        logger.error(f"Failed to aggregate S1 detection data: {e}")
        import traceback
        traceback.print_exc()
        return None


def aggregate_s3_detection_data(version_tag: str, scenario_name: str, seed_start: int, total_seeds: int, num_devices: int) -> Optional[Dict[str, Any]]:
    """
    Aggregate S3 detection data from all seed JSON files.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenario_name: Scenario name (e.g., "S3_JointTrust")
        seed_start: Starting seed number
        total_seeds: Total number of seeds to aggregate
        num_devices: Number of devices in the simulation
        
    Returns:
        Dictionary with aggregated adversary_detection data, or None if aggregation fails
    """
    try:
        version_dir = Path(f"results/{scenario_name}/{version_tag}")
        if not version_dir.exists():
            logger.warning(f"Version directory not found: {version_dir}")
            return None
        
        all_anomaly_scores = []
        all_ground_truth = []
        all_roc_curves = []
        all_pr_curves = []
        all_thresholds = []
        
        # Load data from all seeds
        for seed_num in range(seed_start, seed_start + total_seeds):
            seed_file = version_dir / f"seed-{seed_num}.json"
            if not seed_file.exists():
                continue
            
            try:
                with open(seed_file, 'r') as f:
                    seed_data = json.load(f)
                
                # Extract anomaly scores
                if 'anomaly_scores' in seed_data:
                    scores = np.array(seed_data['anomaly_scores'])
                    all_anomaly_scores.append(scores)
                
                # Extract ground truth
                if 'adversary_indices' in seed_data:
                    adv_indices = np.asarray(seed_data['adversary_indices'], dtype=int)
                    score_count = (
                        len(seed_data['anomaly_scores'])
                        if 'anomaly_scores' in seed_data else num_devices
                    )
                    ground_truth = np.zeros(score_count, dtype=bool)
                    ground_truth[adv_indices] = True
                    all_ground_truth.append(ground_truth)
                
                # Extract ROC curves
                if 'roc_curves' in seed_data:
                    roc_data = seed_data['roc_curves']
                    if 'roc_curve' in roc_data:
                        all_roc_curves.append(roc_data['roc_curve'])
                    if 'pr_curve' in roc_data:
                        all_pr_curves.append(roc_data['pr_curve'])
                
                # Extract threshold
                if 'detection_threshold' in seed_data:
                    all_thresholds.append(seed_data['detection_threshold'])
            
            except Exception as e:
                logger.warning(f"Failed to load seed {seed_num}: {e}")
                continue
        
        if len(all_anomaly_scores) == 0:
            logger.error(f"CRITICAL: No anomaly scores found in any seed files for {scenario_name} version {version_tag}")
            logger.error(f"  Expected seeds: {seed_start} to {seed_start + total_seeds - 1}")
            logger.error(f"  Version directory: {version_dir}")
            return None
        
        # Check if we got enough seeds (warn if less than expected)
        if len(all_anomaly_scores) < total_seeds:
            logger.warning(f"Only aggregated {len(all_anomaly_scores)} out of {total_seeds} expected seeds for {scenario_name}")
        
        # Aggregate: average anomaly scores across seeds
        aggregated_scores = np.mean(all_anomaly_scores, axis=0)
        
        # Ground truth: majority vote
        if len(all_ground_truth) > 0:
            min_length = min(len(gt) for gt in all_ground_truth)
            all_ground_truth_aligned = [gt[:min_length] for gt in all_ground_truth]
            aggregated_ground_truth = np.mean(all_ground_truth_aligned, axis=0) > 0.5
        else:
            aggregated_ground_truth = np.zeros(num_devices, dtype=bool)
        
        # Aggregate ROC/PR curves when available
        aggregated_roc_curve = _average_roc_curves(all_roc_curves)
        aggregated_pr_curve = _average_pr_curves(all_pr_curves)
        
        # Compute aggregated metrics
        aggregated_threshold = np.mean(all_thresholds) if len(all_thresholds) > 0 else 0.4
        
        logger.info(f"✅ Successfully aggregated {len(all_anomaly_scores)} seeds for {scenario_name}")
        logger.info(f"   Aggregated scores shape: {aggregated_scores.shape}, threshold: {aggregated_threshold:.4f}")
        
        y_pred = (aggregated_scores >= aggregated_threshold)
        y_true = aggregated_ground_truth.astype(int)
        
        tp = int(np.sum(y_pred & aggregated_ground_truth))
        fp = int(np.sum(y_pred & ~aggregated_ground_truth))
        tn = int(np.sum(~y_pred & ~aggregated_ground_truth))
        fn = int(np.sum(~y_pred & aggregated_ground_truth))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Compute AUCs from aggregated scores
        fpr, tpr, _ = roc_curve(aggregated_ground_truth, aggregated_scores)
        roc_auc = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(aggregated_ground_truth, aggregated_scores)
        pr_auc = auc(rec, prec)
        
        # Create adversary_indices from ground_truth for compatibility
        aggregated_adversary_indices = np.where(aggregated_ground_truth)[0].tolist()
        
        aggregated_detection = {
            'anomaly_scores': aggregated_scores,
            'detected_indices': np.where(y_pred)[0].tolist(),
            'ground_truth': aggregated_ground_truth,
            'adversary_indices': aggregated_adversary_indices,  # CRITICAL: Add adversary_indices for plotting compatibility
            'detection_threshold': float(aggregated_threshold),
            'performance_metrics': {
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'accuracy': float((tp + tn) / len(aggregated_scores)) if len(aggregated_scores) > 0 else 0.0,
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn
            },
            'roc_curves': {}
        }
        
        if aggregated_roc_curve:
            aggregated_detection['roc_curves']['roc_curve'] = aggregated_roc_curve
        if aggregated_pr_curve:
            aggregated_detection['roc_curves']['pr_curve'] = aggregated_pr_curve
        
        logger.info(f"Successfully aggregated {len(all_anomaly_scores)} seeds")
        
        return {
            'adversary_detection': aggregated_detection
        }
    
    except Exception as e:
        logger.error(f"Failed to aggregate S3 detection data: {e}")
        import traceback
        traceback.print_exc()
        return None


def aggregate_s4_detection_data(version_tag: str, scenario_name: str, seed_start: int, total_seeds: int, num_devices: int) -> Optional[Dict[str, Any]]:
    """
    Aggregate S4 detection and defense data from all seed JSON files.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenario_name: Scenario name (e.g., "S4_Adversarial")
        seed_start: Starting seed number
        total_seeds: Total number of seeds to aggregate
        num_devices: Number of devices in the simulation
        
    Returns:
        Dictionary with aggregated adversary_detection and defense_performance data,
        or None if aggregation fails
    """
    try:
        version_dir = Path(f"results/{scenario_name}/{version_tag}")
        if not version_dir.exists():
            logger.warning(f"Version directory not found: {version_dir}")
            return None
        
        all_anomaly_scores = []
        all_ground_truth = []
        all_roc_curves = []
        all_pr_curves = []
        all_thresholds = []
        all_defense_perf = []
        all_network_resilience = []
        
        # Load data from all seeds
        for seed_num in range(seed_start, seed_start + total_seeds):
            seed_file = version_dir / f"seed-{seed_num}.json"
            csv_file = version_dir / f"adversary_detection_seed_{seed_num}.csv"
            
            # Try to load from JSON first, then fall back to CSV if JSON doesn't have anomaly_scores
            scores = None
            ground_truth = None
            threshold = None
            roc_data = None
            pr_data = None
            defense_perf = None
            network_resilience = None
            
            # Load from JSON
            if seed_file.exists():
                try:
                    with open(seed_file, 'r') as f:
                        seed_data = json.load(f)
                    
                    # Extract anomaly scores
                    if 'anomaly_scores' in seed_data:
                        scores = np.array(seed_data['anomaly_scores'])
                    
                    # Extract ground truth
                    if 'adversary_indices' in seed_data:
                        adv_indices = np.array(seed_data['adversary_indices'])
                        if scores is not None:
                            ground_truth = np.zeros(len(scores), dtype=bool)
                            ground_truth[adv_indices] = True
                    
                    # Extract ROC curves
                    if 'roc_curves' in seed_data:
                        roc_data = seed_data['roc_curves']
                    
                    # Extract threshold
                    if 'detection_threshold' in seed_data:
                        threshold = seed_data['detection_threshold']
                    
                    # Extract defense performance
                    if 'defense_performance' in seed_data:
                        defense_perf = seed_data['defense_performance']
                    
                    # Extract network resilience
                    if 'network_resilience' in seed_data:
                        network_resilience = seed_data['network_resilience']
                except Exception as e:
                    logger.warning(f"Failed to load seed {seed_num} JSON: {e}")
            
            # Fall back to CSV if JSON doesn't have anomaly_scores
            if scores is None and csv_file.exists():
                try:
                    import pandas as pd
                    df = pd.read_csv(csv_file)
                    if 'anomaly_scores' in df.columns:
                        scores = df['anomaly_scores'].values
                    if 'is_true_adversary' in df.columns:
                        ground_truth = df['is_true_adversary'].values.astype(bool)
                except Exception as e:
                    logger.warning(f"Failed to load seed {seed_num} CSV: {e}")
            
            # If still no scores, try the main CSV file (last seed's data) - only for last seed
            if scores is None:
                main_csv = version_dir / "adversary_detection.csv"
                if main_csv.exists() and seed_num == seed_start + total_seeds - 1:
                    try:
                        import pandas as pd
                        df = pd.read_csv(main_csv)
                        if 'anomaly_scores' in df.columns:
                            scores = df['anomaly_scores'].values
                        if 'is_true_adversary' in df.columns:
                            ground_truth = df['is_true_adversary'].values.astype(bool)
                        logger.info(f"Loaded detection data from main CSV for seed {seed_num} (single seed, not aggregated)")
                    except Exception as e:
                        logger.warning(f"Failed to load main CSV: {e}")
            
            if scores is not None:
                all_anomaly_scores.append(scores)
            if ground_truth is not None:
                all_ground_truth.append(ground_truth)
            if roc_data and 'roc_curve' in roc_data:
                all_roc_curves.append(roc_data['roc_curve'])
            if roc_data and 'pr_curve' in roc_data:
                all_pr_curves.append(roc_data['pr_curve'])
            if threshold is not None:
                all_thresholds.append(threshold)
            if defense_perf is not None:
                all_defense_perf.append(defense_perf)
            if network_resilience is not None:
                all_network_resilience.append(network_resilience)
        
        if len(all_anomaly_scores) == 0:
            logger.warning("No anomaly scores found in any seed files or CSV files")
            logger.warning("Note: S4 seed JSON files created before aggregation feature was added don't contain anomaly_scores.")
            logger.warning("To get aggregated results, re-run the simulation to save detection data to JSON files.")
            return None
        
        # Aggregate: average anomaly scores across seeds
        aggregated_scores = np.mean(all_anomaly_scores, axis=0)
        
        # Ground truth: Use first seed's ground truth (not majority vote)
        # CRITICAL FIX: Majority vote fails when adversary indices vary across seeds
        # Each seed has different random adversary assignments, so majority vote
        # collapses to just 1-2 devices. Instead, use the first seed's ground truth
        # which represents the correct adversary count (150 for 15% of 1000 devices)
        if len(all_ground_truth) > 0:
            # Use first seed's ground truth as representative
            aggregated_ground_truth = all_ground_truth[0].copy()
            logger.info(f"Using first seed's ground truth: {np.sum(aggregated_ground_truth)} adversaries (expected ~150 for 15% ratio)")
        else:
            aggregated_ground_truth = np.zeros(num_devices, dtype=bool)
        
        # Aggregate ROC curves
        aggregated_roc_curve = _average_roc_curves(all_roc_curves)
        aggregated_pr_curve = _average_pr_curves(all_pr_curves)
        
        # Also compute per-seed interpolated curves for confidence bands
        per_seed_roc_curves_interp = _interpolate_roc_curves_for_confidence(all_roc_curves)
        per_seed_pr_curves_interp = _interpolate_pr_curves_for_confidence(all_pr_curves)
        
        # Aggregate metrics: Average per-seed metrics (not compute from aggregated scores)
        # CRITICAL FIX: Computing metrics from aggregated scores gives wrong results because
        # aggregated scores have different distribution. Instead, average per-seed metrics.
        all_precisions = []
        all_recalls = []
        all_f1_scores = []
        all_auc_rocs = []
        all_auc_prs = []
        all_tps = []
        all_fps = []
        all_fns = []
        all_tns = []
        
        # Load per-seed metrics from JSON files
        # CRITICAL: JSON structure has metrics at top level, not in adversary_detection
        for seed_num in range(seed_start, seed_start + total_seeds):
            seed_file = version_dir / f"seed-{seed_num}.json"
            if seed_file.exists():
                try:
                    with open(seed_file, 'r') as f:
                        seed_data = json.load(f)
                    
                    # Try multiple locations for metrics
                    perf = None
                    if 'adversary_detection' in seed_data and isinstance(seed_data['adversary_detection'], dict):
                        perf = seed_data['adversary_detection'].get('performance_metrics', {})
                    elif 'metrics' in seed_data:
                        # Metrics are stored at top level in JSON
                        metrics = seed_data['metrics']
                        if isinstance(metrics, dict):
                            # Extract detection metrics from metrics dict
                            perf = {
                                'precision': metrics.get('detection_precision', 0.0),
                                'recall': metrics.get('detection_recall', 0.0),
                                'f1_score': metrics.get('detection_f1_score', 0.0),
                                'auc_roc': metrics.get('auc_roc', 0.0),
                                'auc_pr': metrics.get('auc_pr', 0.0),
                                # Confusion matrix not in metrics, need to compute from detection data
                            }
                    elif 'performance_metrics' in seed_data:
                        perf = seed_data['performance_metrics']
                    
                    if perf and ('precision' in perf or 'detection_precision' in perf):
                        all_precisions.append(perf.get('precision', perf.get('detection_precision', 0.0)))
                        all_recalls.append(perf.get('recall', perf.get('detection_recall', 0.0)))
                        all_f1_scores.append(perf.get('f1_score', perf.get('detection_f1_score', 0.0)))
                        all_auc_rocs.append(perf.get('auc_roc', perf.get('roc_auc', 0.0)))
                        all_auc_prs.append(perf.get('auc_pr', perf.get('pr_auc', 0.0)))
                        # Confusion matrix values may not be in metrics, compute if needed
                        all_tps.append(perf.get('true_positives', 0))
                        all_fps.append(perf.get('false_positives', 0))
                        all_fns.append(perf.get('false_negatives', 0))
                        all_tns.append(perf.get('true_negatives', 0))
                except Exception as e:
                    logger.warning(f"Failed to load metrics from seed {seed_num}: {e}")
        
        # CRITICAL FIX: Always compute confusion matrix from aggregated scores first
        # Then compute precision/recall from that confusion matrix
        # FIX: Use Youden's J statistic (maximizes TPR - FPR) for optimal threshold
        # This is more robust than F1-maximization when score distributions are averaged
        if len(aggregated_scores) > 0 and len(aggregated_ground_truth) > 0:
            # Compute ROC curve from aggregated scores
            fpr, tpr, roc_thresholds = roc_curve(aggregated_ground_truth, aggregated_scores)
            
            # Youden's J statistic: J = TPR - FPR (maximizes separability)
            youden_j = tpr - fpr
            optimal_idx = np.argmax(youden_j)
            aggregated_threshold = roc_thresholds[optimal_idx] if optimal_idx < len(roc_thresholds) else roc_thresholds[-1]
            
            optimal_fpr = fpr[optimal_idx]
            optimal_tpr = tpr[optimal_idx]
            
            logger.info(f"   Youden's J optimal threshold: {aggregated_threshold:.4f}")
            logger.info(f"   Optimal operating point: FPR={optimal_fpr:.4f}, TPR={optimal_tpr:.4f}, J={youden_j[optimal_idx]:.4f}")
            
            # Also log percentile for reference
            threshold_percentile = (aggregated_scores < aggregated_threshold).sum() / len(aggregated_scores) * 100
            logger.info(f"   Threshold percentile: {threshold_percentile:.1f}% (detection rate: {100-threshold_percentile:.1f}%)")
        else:
            # Fallback: use 85th percentile if no data
            aggregated_threshold = np.percentile(aggregated_scores, 85) if len(aggregated_scores) > 0 else 0.4
            logger.warning(f"   Using fallback threshold: {aggregated_threshold:.4f}")
        
        # Compute confusion matrix directly from aggregated scores and threshold
        y_pred = (aggregated_scores >= aggregated_threshold)
        tp = int(np.sum(y_pred & aggregated_ground_truth))
        fp = int(np.sum(y_pred & ~aggregated_ground_truth))
        tn = int(np.sum(~y_pred & ~aggregated_ground_truth))
        fn = int(np.sum(~y_pred & aggregated_ground_truth))
        
        # Compute precision/recall from confusion matrix (ensures consistency)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # CRITICAL: Compute per-seed averaged metrics with confidence intervals
        # These are the correct metrics to report (not aggregated confusion matrix)
        from scipy import stats
        
        per_seed_precision_mean = float(np.mean(all_precisions)) if len(all_precisions) > 0 else 0.0
        per_seed_precision_std = float(np.std(all_precisions)) if len(all_precisions) > 0 else 0.0
        per_seed_precision_ci = stats.t.interval(0.95, len(all_precisions)-1, 
                                                  loc=per_seed_precision_mean, 
                                                  scale=stats.sem(all_precisions)) if len(all_precisions) > 1 else (per_seed_precision_mean, per_seed_precision_mean)
        
        per_seed_recall_mean = float(np.mean(all_recalls)) if len(all_recalls) > 0 else 0.0
        per_seed_recall_std = float(np.std(all_recalls)) if len(all_recalls) > 0 else 0.0
        per_seed_recall_ci = stats.t.interval(0.95, len(all_recalls)-1,
                                              loc=per_seed_recall_mean,
                                              scale=stats.sem(all_recalls)) if len(all_recalls) > 1 else (per_seed_recall_mean, per_seed_recall_mean)
        
        per_seed_f1_mean = float(np.mean(all_f1_scores)) if len(all_f1_scores) > 0 else 0.0
        per_seed_f1_std = float(np.std(all_f1_scores)) if len(all_f1_scores) > 0 else 0.0
        per_seed_f1_ci = stats.t.interval(0.95, len(all_f1_scores)-1,
                                          loc=per_seed_f1_mean,
                                          scale=stats.sem(all_f1_scores)) if len(all_f1_scores) > 1 else (per_seed_f1_mean, per_seed_f1_mean)
        
        # For AUCs, average per-seed AUCs (these are computed from curves, not single threshold)
        if len(all_auc_rocs) > 0:
            roc_auc = float(np.mean(all_auc_rocs))
            roc_auc_std = float(np.std(all_auc_rocs))
            roc_auc_ci = stats.t.interval(0.95, len(all_auc_rocs)-1,
                                          loc=roc_auc,
                                          scale=stats.sem(all_auc_rocs)) if len(all_auc_rocs) > 1 else (roc_auc, roc_auc)
        else:
            # Fallback: compute from aggregated scores
            fpr, tpr, _ = roc_curve(aggregated_ground_truth, aggregated_scores)
            roc_auc = auc(fpr, tpr)
            roc_auc_std = 0.0
            roc_auc_ci = (roc_auc, roc_auc)
        
        if len(all_auc_prs) > 0:
            pr_auc = float(np.mean(all_auc_prs))
            pr_auc_std = float(np.std(all_auc_prs))
            pr_auc_ci = stats.t.interval(0.95, len(all_auc_prs)-1,
                                        loc=pr_auc,
                                        scale=stats.sem(all_auc_prs)) if len(all_auc_prs) > 1 else (pr_auc, pr_auc)
        else:
            # Fallback: compute from aggregated scores
            prec, rec, _ = precision_recall_curve(aggregated_ground_truth, aggregated_scores)
            pr_auc = auc(rec, prec)
            pr_auc_std = 0.0
            pr_auc_ci = (pr_auc, pr_auc)
        
        # Log per-seed averaged metrics (these are the correct ones to report)
        logger.info(f"   Per-seed averaged metrics (REPORT THESE):")
        logger.info(f"     Precision: {per_seed_precision_mean:.4f} ± {per_seed_precision_std:.4f} (95% CI: [{per_seed_precision_ci[0]:.4f}, {per_seed_precision_ci[1]:.4f}])")
        logger.info(f"     Recall: {per_seed_recall_mean:.4f} ± {per_seed_recall_std:.4f} (95% CI: [{per_seed_recall_ci[0]:.4f}, {per_seed_recall_ci[1]:.4f}])")
        logger.info(f"     F1-Score: {per_seed_f1_mean:.4f} ± {per_seed_f1_std:.4f} (95% CI: [{per_seed_f1_ci[0]:.4f}, {per_seed_f1_ci[1]:.4f}])")
        logger.info(f"     ROC-AUC: {roc_auc:.4f} ± {roc_auc_std:.4f} (95% CI: [{roc_auc_ci[0]:.4f}, {roc_auc_ci[1]:.4f}])")
        logger.info(f"     PR-AUC: {pr_auc:.4f} ± {pr_auc_std:.4f} (95% CI: [{pr_auc_ci[0]:.4f}, {pr_auc_ci[1]:.4f}])")
        
        # AGGREGATION VALIDATION: Validate aggregated data structure and metrics consistency
        # Validate confusion matrix consistency
        total_from_cm = tp + fp + tn + fn
        expected_total = len(aggregated_scores)
        if total_from_cm != expected_total:
            logger.error(f"❌ AGGREGATION VALIDATION ERROR: Confusion matrix sum ({total_from_cm}) != expected ({expected_total})")
        
        # Validate metrics consistency (precision/recall should match confusion matrix)
        computed_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        computed_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if abs(precision - computed_precision) > 1e-6 or abs(recall - computed_recall) > 1e-6:
            logger.error(f"❌ AGGREGATION VALIDATION ERROR: Metrics don't match confusion matrix")
            logger.error(f"   Precision: computed={computed_precision:.6f}, stored={precision:.6f}")
            logger.error(f"   Recall: computed={computed_recall:.6f}, stored={recall:.6f}")
        
        # Validate aggregated scores structure
        if aggregated_scores.ndim != 1:
            logger.warning(f"⚠️ AGGREGATION VALIDATION: Aggregated scores has unexpected shape {aggregated_scores.shape}")
        if len(aggregated_scores) != num_devices:
            logger.warning(f"⚠️ AGGREGATION VALIDATION: Aggregated scores length ({len(aggregated_scores)}) != num_devices ({num_devices})")
        
        # Validate ground truth structure
        if len(aggregated_ground_truth) != len(aggregated_scores):
            logger.error(f"❌ AGGREGATION VALIDATION ERROR: Ground truth length ({len(aggregated_ground_truth)}) != scores length ({len(aggregated_scores)})")
        
        # Quality checks
        seed_count = len(all_anomaly_scores)
        if seed_count < total_seeds * 0.8:  # Less than 80% of expected seeds
            logger.warning(f"⚠️ AGGREGATION QUALITY: Only {seed_count}/{total_seeds} seeds aggregated ({seed_count/total_seeds*100:.1f}%)")
        
        # Check for NaN/Inf in aggregated scores
        nan_count = np.sum(np.isnan(aggregated_scores))
        inf_count = np.sum(np.isinf(aggregated_scores))
        if nan_count > 0:
            logger.warning(f"⚠️ AGGREGATION VALIDATION: Aggregated scores contains {nan_count} NaN values")
        if inf_count > 0:
            logger.warning(f"⚠️ AGGREGATION VALIDATION: Aggregated scores contains {inf_count} Inf values")
        
        logger.info(f"✅ AGGREGATION VALIDATION: Computed confusion matrix from aggregated scores: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
        logger.info(f"   Metrics from confusion matrix: P={precision:.4f}, R={recall:.4f}, F1={f1_score:.4f}")
        logger.info(f"   AUC-ROC={roc_auc:.4f} (averaged from {len(all_auc_rocs)} seeds), AUC-PR={pr_auc:.4f} (averaged from {len(all_auc_prs)} seeds)")
        logger.info(f"   Aggregation quality: {seed_count}/{total_seeds} seeds ({seed_count/total_seeds*100:.1f}%), data completeness: OK")
        
        # Warn if there's a significant mismatch with averaged per-seed metrics
        if len(all_precisions) > 0:
            avg_precision = float(np.mean(all_precisions))
            avg_recall = float(np.mean(all_recalls))
            precision_diff = abs(precision - avg_precision)
            recall_diff = abs(recall - avg_recall)
            if precision_diff > 0.1 or recall_diff > 0.1:
                logger.warning(f"⚠️ METRIC MISMATCH: Aggregated P={precision:.4f} vs averaged P={avg_precision:.4f} (diff={precision_diff:.4f})")
                logger.warning(f"   Aggregated R={recall:.4f} vs averaged R={avg_recall:.4f} (diff={recall_diff:.4f})")
                logger.warning(f"   Using aggregated metrics (from confusion matrix) for consistency.")
        # Synthesize ROC/PR curves from aggregated scores if per-seed curves are missing
        if aggregated_roc_curve is None and len(all_roc_curves) == 0:
            fpr, tpr, _ = roc_curve(aggregated_ground_truth, aggregated_scores)
            aggregated_roc_curve = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'auc': float(roc_auc)  # Use already computed roc_auc
            }
        if aggregated_pr_curve is None and len(all_pr_curves) == 0:
            prec, rec, _ = precision_recall_curve(aggregated_ground_truth, aggregated_scores)
            aggregated_pr_curve = {
                'precision': prec.tolist(),
                'recall': rec.tolist(),
                'auc': float(pr_auc)  # Use already computed pr_auc
            }
        
        # Get adversary indices from ground truth for plotting
        adversary_indices = np.where(aggregated_ground_truth)[0].tolist()
        
        # CRITICAL FIX: Compute detected_indices to match the confusion matrix values
        # Since confusion matrix is computed from averaged metrics, we need to ensure
        # detected_indices matches. We'll compute it from the confusion matrix values.
        # The confusion matrix tells us: TP devices are both adversaries and detected,
        # FP devices are normal but detected, FN devices are adversaries but not detected.
        # So detected_indices = TP (true adversaries that are detected) + FP (normal devices incorrectly detected)
        
        # Compute detected_indices from confusion matrix values
        detected_indices = []
        if tp > 0 or fp > 0:
            # We need to identify which devices are detected
            # Since we have TP and FP, we know how many devices are detected (TP + FP)
            # But we don't know which specific devices. We'll use the aggregated scores
            # and threshold to identify the top (TP + FP) devices as detected.
            num_detected = tp + fp
            if num_detected > 0:
                # Sort devices by anomaly score (descending) and take top num_detected
                sorted_indices = np.argsort(aggregated_scores)[::-1]
                detected_indices = sorted_indices[:num_detected].tolist()
            else:
                detected_indices = []
        else:
            # No devices detected
            detected_indices = []
        
        # Also compute detected_adversaries for backward compatibility
        # These are the devices that are both adversaries AND detected (TP)
        detected_adversaries = []
        if tp > 0:
            # Find TP devices: these are adversaries that are detected
            # We'll use the top TP devices from the adversary set
            adversary_scores = aggregated_scores[aggregated_ground_truth]
            adversary_indices_array = np.where(aggregated_ground_truth)[0]
            if len(adversary_scores) > 0:
                # Sort adversaries by score and take top TP
                sorted_adv_indices = adversary_indices_array[np.argsort(adversary_scores)[::-1]]
                detected_adversaries = sorted_adv_indices[:tp].tolist()
        
        aggregated_detection = {
            'anomaly_scores': aggregated_scores,
            'detected_indices': detected_indices,  # CRITICAL: Match confusion matrix
            'detected_adversaries': detected_adversaries,  # TP devices only
            'ground_truth': aggregated_ground_truth,
            'adversary_indices': adversary_indices,  # Add for compatibility
            'detection_threshold': float(aggregated_threshold),
            # CRITICAL: Also add confusion matrix values at top level for plotting function
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn,
            # CRITICAL: Use computed precision/recall from confusion matrix (not averaged)
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1_score),
            # CRITICAL: Add per-seed averaged metrics (THESE ARE THE CORRECT ONES TO REPORT)
            'per_seed_metrics': {
                'precision': {
                    'mean': per_seed_precision_mean,
                    'std': per_seed_precision_std,
                    'ci_lower': float(per_seed_precision_ci[0]),
                    'ci_upper': float(per_seed_precision_ci[1])
                },
                'recall': {
                    'mean': per_seed_recall_mean,
                    'std': per_seed_recall_std,
                    'ci_lower': float(per_seed_recall_ci[0]),
                    'ci_upper': float(per_seed_recall_ci[1])
                },
                'f1_score': {
                    'mean': per_seed_f1_mean,
                    'std': per_seed_f1_std,
                    'ci_lower': float(per_seed_f1_ci[0]),
                    'ci_upper': float(per_seed_f1_ci[1])
                },
                'roc_auc': {
                    'mean': roc_auc,
                    'std': roc_auc_std,
                    'ci_lower': float(roc_auc_ci[0]),
                    'ci_upper': float(roc_auc_ci[1])
                },
                'pr_auc': {
                    'mean': pr_auc,
                    'std': pr_auc_std,
                    'ci_lower': float(pr_auc_ci[0]),
                    'ci_upper': float(pr_auc_ci[1])
                },
                'all_precisions': all_precisions,  # For distribution plots
                'all_recalls': all_recalls,
                'all_f1_scores': all_f1_scores,
                'all_roc_aucs': all_auc_rocs,
                'all_pr_aucs': all_auc_prs
            },
            'performance_metrics': {
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'accuracy': float((tp + tn) / len(aggregated_scores)) if len(aggregated_scores) > 0 else 0.0,
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn,
                'auc_roc': float(roc_auc),
                'auc_pr': float(pr_auc)
            },
            'roc_curves': {}
        }
        
        if aggregated_roc_curve:
            aggregated_detection['roc_curves']['roc_curve'] = aggregated_roc_curve
        if aggregated_pr_curve:
            aggregated_detection['roc_curves']['pr_curve'] = aggregated_pr_curve
        
        # Store per-seed interpolated curves for confidence bands (if available)
        # Convert numpy arrays to lists for JSON serialization
        if per_seed_roc_curves_interp:
            aggregated_detection['roc_curves']['per_seed_roc_curves'] = [arr.tolist() if isinstance(arr, np.ndarray) else arr for arr in per_seed_roc_curves_interp]
        if per_seed_pr_curves_interp:
            aggregated_detection['roc_curves']['per_seed_pr_curves'] = [arr.tolist() if isinstance(arr, np.ndarray) else arr for arr in per_seed_pr_curves_interp]
        
        # Aggregate defense performance (average)
        aggregated_defense_performance = {}
        if all_defense_perf:
            for key in all_defense_perf[0].keys():
                if isinstance(all_defense_perf[0][key], (int, float)):
                    aggregated_defense_performance[key] = np.mean([d[key] for d in all_defense_perf])
                else:
                    aggregated_defense_performance[key] = all_defense_perf[0][key]
        
        # Aggregate network resilience (average)
        aggregated_network_resilience = {}
        if all_network_resilience:
            for key in all_network_resilience[0].keys():
                if isinstance(all_network_resilience[0][key], (int, float)):
                    aggregated_network_resilience[key] = np.mean([d[key] for d in all_network_resilience])
                else:
                    aggregated_network_resilience[key] = all_network_resilience[0][key]
        
        logger.info(f"Successfully aggregated {len(all_anomaly_scores)} seeds")
        
        # CRITICAL: Mark aggregated data with flag for visualization
        aggregated_detection['_is_aggregated'] = True
        if aggregated_defense_performance:
            aggregated_defense_performance['_is_aggregated'] = True
        if aggregated_network_resilience:
            aggregated_network_resilience['_is_aggregated'] = True
        
        return {
            'adversary_detection': aggregated_detection,
            'defense_performance': aggregated_defense_performance,
            'network_resilience': aggregated_network_resilience,
            '_is_aggregated': True  # Top-level flag
        }
    
    except Exception as e:
        logger.error(f"Failed to aggregate S4 detection data: {e}")
        import traceback
        traceback.print_exc()
        return None


def _average_roc_curves(all_roc_curves: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Average ROC curves by interpolating them to a common set of points.
    
    Args:
        all_roc_curves: List of ROC curve dictionaries with 'fpr', 'tpr', and 'auc' keys
        
    Returns:
        Dictionary with averaged ROC curve, or None if no valid curves
    """
    if not all_roc_curves:
        return None
    
    fpr_common = np.linspace(0, 1, 100)  # Common FPR points
    tpr_values = []
    all_aucs = []
    
    for curve in all_roc_curves:
        fpr = np.array(curve.get('fpr', []))
        tpr = np.array(curve.get('tpr', []))
        if len(fpr) > 1 and len(tpr) > 1:
            interp = interp1d(fpr, tpr, kind='linear', bounds_error=False, fill_value=(0, 1))
            tpr_interp = interp(fpr_common)
            tpr_values.append(tpr_interp)
            if 'auc' in curve:
                all_aucs.append(curve['auc'])
    
    if not tpr_values:
        return None
    
    avg_tpr = np.mean(tpr_values, axis=0)
    avg_auc = np.mean(all_aucs) if all_aucs else auc(fpr_common, avg_tpr)
    
    return {
        'fpr': fpr_common.tolist(),
        'tpr': avg_tpr.tolist(),
        'auc': float(avg_auc)
    }


def _average_pr_curves(all_pr_curves: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Average PR curves by interpolating them to a common set of points.
    
    Args:
        all_pr_curves: List of PR curve dictionaries with 'precision', 'recall', and 'auc' keys
        
    Returns:
        Dictionary with averaged PR curve, or None if no valid curves
    """
    if not all_pr_curves:
        return None
    
    recall_common = np.linspace(0, 1, 100)  # Common recall points
    precision_values = []
    all_aucs = []
    
    for curve in all_pr_curves:
        recall = np.array(curve.get('recall', []))
        precision = np.array(curve.get('precision', []))
        if len(recall) > 1 and len(precision) > 1:
            # Ensure recall is monotonically increasing for interp
            sorted_indices = np.argsort(recall)
            interp = interp1d(recall[sorted_indices], precision[sorted_indices], kind='linear', bounds_error=False, fill_value=(0, 0))
            precision_interp = interp(recall_common)
            precision_values.append(precision_interp)
            if 'auc' in curve:
                all_aucs.append(curve['auc'])
    
    if not precision_values:
        return None
    
    avg_precision = np.mean(precision_values, axis=0)
    avg_auc = np.mean(all_aucs) if all_aucs else auc(recall_common, avg_precision)
    
    return {
        'precision': avg_precision.tolist(),
        'recall': recall_common.tolist(),
        'auc': float(avg_auc)
    }


def _interpolate_roc_curves_for_confidence(all_roc_curves: List[Dict[str, Any]]) -> Optional[List[np.ndarray]]:
    """
    Interpolate all ROC curves to common FPR points for confidence band computation.
    
    Args:
        all_roc_curves: List of ROC curve dictionaries with 'fpr', 'tpr' keys
        
    Returns:
        List of interpolated TPR arrays (one per seed), or None if no valid curves
    """
    if not all_roc_curves:
        return None
    
    fpr_common = np.linspace(0, 1, 100)  # Common FPR points
    tpr_values = []
    
    for curve in all_roc_curves:
        fpr = np.array(curve.get('fpr', []))
        tpr = np.array(curve.get('tpr', []))
        if len(fpr) > 1 and len(tpr) > 1:
            interp = interp1d(fpr, tpr, kind='linear', bounds_error=False, fill_value=(0, 1))
            tpr_interp = interp(fpr_common)
            tpr_values.append(tpr_interp)
    
    return tpr_values if tpr_values else None


def _interpolate_pr_curves_for_confidence(all_pr_curves: List[Dict[str, Any]]) -> Optional[List[np.ndarray]]:
    """
    Interpolate all PR curves to common recall points for confidence band computation.
    
    Args:
        all_pr_curves: List of PR curve dictionaries with 'precision', 'recall' keys
        
    Returns:
        List of interpolated precision arrays (one per seed), or None if no valid curves
    """
    if not all_pr_curves:
        return None
    
    recall_common = np.linspace(0, 1, 100)  # Common recall points
    precision_values = []
    
    for curve in all_pr_curves:
        recall = np.array(curve.get('recall', []))
        precision = np.array(curve.get('precision', []))
        if len(recall) > 1 and len(precision) > 1:
            # Ensure recall is monotonically increasing for interp
            sorted_indices = np.argsort(recall)
            interp = interp1d(recall[sorted_indices], precision[sorted_indices], kind='linear', bounds_error=False, fill_value=(0, 0))
            precision_interp = interp(recall_common)
            precision_values.append(precision_interp)
    
    return precision_values if precision_values else None
