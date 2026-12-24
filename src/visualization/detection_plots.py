"""
Detection visualization plots.
Classes for plotting adversary detection and malfunction triage panels.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix
from utils.logging_config import get_logger

logger = get_logger('DetectionVisualization')


class DetectionPlotter:
    """Plot adversary detection results."""
    
    @staticmethod
    def plot_adversary_detection(avg_trust: np.ndarray,
                                 adversaries: np.ndarray,
                                 output_dir: str) -> None:
        """
        Plot adversary detection results.
        
        Args:
            avg_trust: Average trust values for all devices
            adversaries: Array of detected adversary indices
            output_dir: Output directory
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Average trust distribution
        ax1.hist(avg_trust, bins=20, alpha=0.7, color='blue', label='All Devices')
        ax1.hist(avg_trust[adversaries], bins=10, alpha=0.8, color='red',
                label='Adversaries')
        ax1.axvline(x=0.3, color='black', linestyle='--', label='Threshold')
        ax1.set_xlabel('Average Trust Value')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Trust Distribution - Adversary Detection')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Trust variance vs average trust
        # Note: trust_var should be per-device variance over time, but we only have avg_trust here
        # Use a placeholder: variance based on distance from mean (proxy for variance)
        if len(avg_trust) > 0:
            mean_trust = np.mean(avg_trust)
            # Use squared deviation from mean as a proxy for variance
            trust_var = (avg_trust - mean_trust) ** 2
        else:
            trust_var = np.array([])
        
        if len(trust_var) > 0:
            ax2.scatter(avg_trust, trust_var, c='blue', alpha=0.6, label='Normal')
            if len(adversaries) > 0:
                ax2.scatter(avg_trust[adversaries], trust_var[adversaries],
                           c='red', alpha=0.8, s=50, label='Adversaries')
        ax2.set_xlabel('Average Trust Value')
        ax2.set_ylabel('Trust Variance')
        ax2.set_title('Trust Stability Analysis')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/adversary_detection.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved adversary detection plot to {output_dir}/adversary_detection.png")
    
    @staticmethod
    def plot_detection_panels(detection_scores: np.ndarray,
                             ground_truth: np.ndarray,
                             detection_threshold: float,
                             output_dir: str) -> None:
        """
        Plot ROC, PR, and confusion matrix panels.
        
        Args:
            detection_scores: Detection scores for all devices
            ground_truth: Ground truth labels (boolean array)
            detection_threshold: Detection threshold
            output_dir: Output directory
        """
        y_true = ground_truth.astype(int)
        y_score = np.asarray(detection_scores)
        
        # Log diagnostic information
        logger.info(f"plot_detection_panels: Using {len(y_score)} scores")
        logger.info(f"  Score range: [{np.min(y_score):.6f}, {np.max(y_score):.6f}]")
        logger.info(f"  Score mean: {np.mean(y_score):.6f}, std: {np.std(y_score):.6f}")
        logger.info(f"  Ground truth: {np.sum(y_true)} positives out of {len(y_true)}")
        logger.info(f"  Threshold: {detection_threshold:.6f}")
        
        # ROC and PR curves
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        pr_auc = auc(rec, prec)
        
        logger.info(f"  ROC AUC: {roc_auc:.6f}, PR AUC: {pr_auc:.6f}")
        
        # Confusion matrix
        y_pred = (y_score >= detection_threshold)
        cm = confusion_matrix(y_true, y_pred, labels=[False, True])
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # ROC
        ax1.plot(fpr, tpr, color='blue', linewidth=2, label=f'ROC (AUC={roc_auc:.3f})')
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curve')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # PR
        ax2.plot(rec, prec, color='green', linewidth=2, label=f'PR (AUC={pr_auc:.3f})')
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Confusion Matrix
        from matplotlib.colors import LinearSegmentedColormap
        colors_cm = ['#ccffcc', '#ffcccc']
        cmap_cm = LinearSegmentedColormap.from_list('green_red', colors_cm, N=256)
        im = ax3.imshow(cm, cmap=cmap_cm)
        ax3.set_title(f'Confusion Matrix @ threshold={detection_threshold:.2f}')
        ax3.set_xticks([0, 1])
        ax3.set_yticks([0, 1])
        ax3.set_xticklabels(['Normal', 'Adversary'])
        ax3.set_yticklabels(['Normal', 'Adversary'])
        for (i, j), v in np.ndenumerate(cm):
            ax3.text(j, i, f'{v}', ha='center', va='center', color='black')
        plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/detection_panels.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved detection panels to {output_dir}/detection_panels.png")
    
    @staticmethod
    def plot_adversary_detection_joint(detection_result: Dict[str, Any],
                                      joint_trust: np.ndarray,
                                      output_dir: str) -> None:
        """
        Plot comprehensive adversary detection performance for joint trust.
        
        Args:
            detection_result: Dictionary with detection results
            joint_trust: Joint trust evolution
            output_dir: Output directory
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        anomaly_scores = detection_result['anomaly_scores']
        detected_indices = detection_result['detected_indices']
        ground_truth = detection_result['ground_truth']
        
        # Plot 1: Anomaly Score Distribution
        normal_scores = [anomaly_scores[i] for i in range(len(anomaly_scores)) if not ground_truth[i]]
        adversary_scores = [anomaly_scores[i] for i in range(len(anomaly_scores)) if ground_truth[i]]
        
        if normal_scores:
            ax1.hist(normal_scores, bins=20, alpha=0.7, color='blue',
                    label='Normal Devices', density=True)
        if adversary_scores:
            ax1.hist(adversary_scores, bins=20, alpha=0.7, color='red',
                    label='Adversarial Devices', density=True)
        
        ax1.set_title('Anomaly Score Distribution')
        ax1.set_xlabel('Anomaly Score')
        ax1.set_ylabel('Density')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Detection Performance Metrics
        if detection_result.get('performance_metrics'):
            metrics = detection_result['performance_metrics']
            metric_names = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
            metric_values = [metrics['precision'], metrics['recall'],
                            metrics['f1_score'], metrics['accuracy']]
            
            bars = ax2.bar(metric_names, metric_values,
                          color=['green', 'blue', 'purple', 'orange'], alpha=0.7)
            ax2.set_title('Detection Performance Metrics')
            ax2.set_ylabel('Score')
            ax2.set_ylim(0, 1)
            ax2.grid(True, alpha=0.3)
            
            for bar, value in zip(bars, metric_values):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
            
            # Compute ROC/PR AUCs
            y_true = ground_truth.astype(int)
            y_score = anomaly_scores
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            prec, rec, _ = precision_recall_curve(y_true, y_score)
            pr_auc = auc(rec, prec)
            ax2.text(0.95, 0.05, f'ROC AUC={roc_auc:.3f}\nPR AUC={pr_auc:.3f}',
                    ha='right', va='bottom', transform=ax2.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        else:
            ax2.text(0.5, 0.5, 'No performance metrics available',
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Detection Performance Metrics')
        
        # Plot 3: Trust vs Anomaly Score Correlation
        joint_trust_final = joint_trust[-1]
        ax3.scatter(joint_trust_final, anomaly_scores,
                   c=['red' if ground_truth[i] else 'blue' for i in range(len(anomaly_scores))],
                   alpha=0.6, s=50)
        ax3.set_title('Trust vs Anomaly Score')
        ax3.set_xlabel('Final Joint Trust Value')
        ax3.set_ylabel('Anomaly Score')
        ax3.grid(True, alpha=0.3)
        
        if 'detection_threshold' in detection_result:
            ax3.axhline(y=detection_result['detection_threshold'], color='red',
                       linestyle='--', label=f'Threshold: {detection_result["detection_threshold"]:.3f}')
            ax3.legend()
        
        # Plot 4: Detection Summary Statistics
        total_devices = len(anomaly_scores)
        num_ground_truth_adversaries = int(np.sum(ground_truth))
        num_detected = len(detected_indices)
        detection_rate = detection_result.get('detection_rate', 0.0)
        
        summary_labels = ['Total Devices', 'Ground Truth\nAdversaries',
                         'Detected\nAdversaries', 'Detection Rate']
        summary_values = [total_devices, num_ground_truth_adversaries,
                         num_detected, detection_rate * 100]
        
        bars = ax4.bar(summary_labels, summary_values,
                      color=['gray', 'red', 'orange', 'green'], alpha=0.7)
        ax4.set_title('Detection Summary Statistics')
        ax4.set_ylabel('Count / Percentage')
        ax4.grid(True, alpha=0.3)
        
        # Confusion counts
        y_pred = (y_score >= detection_result.get('detection_threshold',
                  np.percentile(y_score, 75)))
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        ax4.text(0.95, 0.95, f"TN={cm[0,0]}  FP={cm[0,1]}\nFN={cm[1,0]}  TP={cm[1,1]}",
                ha='right', va='top', transform=ax4.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        for i, (bar, value) in enumerate(zip(bars, summary_values)):
            if i == 3:  # Detection rate in percentage
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{value:.1f}%', ha='center', va='bottom')
            else:
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{int(value)}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/adversary_detection_joint.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved adversary detection joint plot to {output_dir}/adversary_detection_joint.png")


class MalfunctionTriagePlotter:
    """Plot malfunction triage panels."""
    
    @staticmethod
    def plot_malfunction_triage_panel(trust_evolution: np.ndarray,
                                     normal_indices: np.ndarray,
                                     malfunctioning_indices: np.ndarray,
                                     num_devices: int,
                                     output_dir: str) -> None:
        """
        Generate malfunction-triage panel for reliability diagnostics.
        
        Args:
            trust_evolution: Trust evolution array
            normal_indices: Normal device indices
            malfunctioning_indices: Malfunctioning device indices
            num_devices: Total number of devices
            output_dir: Output directory
        """
        # Validate data before plotting
        from visualization.common_plots import validate_plotting_data, validate_device_indices
        
        if not validate_plotting_data(trust_evolution, "trust_evolution", allow_empty=False):
            logger.warning("plot_malfunction_triage_panel: No trust evolution data")
            return
        
        if trust_evolution.size == 0:
            logger.warning("plot_malfunction_triage_panel: No trust evolution data")
            return
        
        if len(malfunctioning_indices) == 0:
            logger.info("plot_malfunction_triage_panel: No malfunctioning devices to triage")
            malfunctioning_indices = np.array([], dtype=int)
            normal_indices = np.arange(num_devices)
        
        # Ensure trust_evolution has shape (num_time_steps, num_devices)
        num_time_steps, num_devices_actual = trust_evolution.shape
        if num_time_steps > num_devices_actual:
            # Transpose if shape is (num_devices, num_time_steps)
            trust_evolution = trust_evolution.T
            num_time_steps, num_devices_actual = trust_evolution.shape
        
        # Ensure num_devices matches actual shape
        if num_devices_actual != num_devices:
            logger.warning(f"Device count mismatch: expected {num_devices}, got {num_devices_actual}. Using actual count.")
            num_devices = num_devices_actual
            # Adjust indices to be within bounds
            normal_indices = normal_indices[normal_indices < num_devices]
            malfunctioning_indices = malfunctioning_indices[malfunctioning_indices < num_devices]
        
        # Calculate metrics
        trust_variance = np.var(trust_evolution, axis=0)  # Variance across time for each device
        coordination_scores = np.zeros(num_devices)
        for i in range(num_devices):
            device_trust = trust_evolution[:, i]  # Time series for device i
            peer_indices = np.setdiff1d(np.arange(num_devices), i)
            if len(peer_indices) > 0:
                peer_trusts = trust_evolution[:, peer_indices[:min(10, len(peer_indices))]]  # Limit to 10 peers
                if peer_trusts.size > 0:
                    correlations = [np.corrcoef(device_trust, peer_trusts[:, j])[0, 1]
                                  for j in range(peer_trusts.shape[1])]
                    coordination_scores[i] = np.mean([c for c in correlations if not np.isnan(c)])
        
        trust_drop = trust_evolution[0] - trust_evolution[-1]  # First time step - last time step for each device
        variance_norm = (trust_variance - trust_variance.min()) / (trust_variance.max() - trust_variance.min() + 1e-6)
        coordination_norm = 1 - (coordination_scores - coordination_scores.min()) / (coordination_scores.max() - coordination_scores.min() + 1e-6)
        drop_norm = (trust_drop - trust_drop.min()) / (trust_drop.max() - trust_drop.min() + 1e-6)
        malfunction_likelihood = 0.4 * variance_norm + 0.3 * coordination_norm + 0.3 * drop_norm
        
        # Create triage panel
        fig = plt.figure(figsize=(21, 14))
        gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.32, height_ratios=[1, 1])
        
        # Panel 1: Variance Signature vs Coordination
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.scatter(coordination_scores[normal_indices], trust_variance[normal_indices],
                   c='green', alpha=0.6, s=40, label='Normal',
                   edgecolors='darkgreen', linewidth=0.5)
        if len(malfunctioning_indices) > 0:
            ax1.scatter(coordination_scores[malfunctioning_indices],
                       trust_variance[malfunctioning_indices],
                       c='orange', alpha=0.8, s=60, marker='s', label='Malfunctioning',
                       edgecolors='darkorange', linewidth=0.5)
        ax1.set_xlabel('Coordination Score (correlation with peers)', fontsize=10)
        ax1.set_ylabel('Trust Variance (over time)', fontsize=10)
        ax1.set_title('Malfunction Signature: Variance vs Coordination',
                     fontsize=11, fontweight='bold', pad=10)
        ax1.legend(fontsize=9, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Panel 2: Trust Drop Distribution
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.hist(trust_drop[normal_indices], bins=25, alpha=0.7, color='green',
                label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            ax2.hist(trust_drop[malfunctioning_indices], bins=20, alpha=0.8,
                    color='orange', label='Malfunctioning',
                    edgecolor='darkorange', linewidth=0.8)
        ax2.set_xlabel('Trust Drop (initial - final)', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Trust Degradation Pattern', fontsize=11, fontweight='bold', pad=10)
        ax2.legend(fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        # Panel 3: Malfunction Likelihood Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(malfunction_likelihood[normal_indices], bins=25, alpha=0.7,
                color='green', label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            ax3.hist(malfunction_likelihood[malfunctioning_indices], bins=20, alpha=0.8,
                    color='orange', label='Malfunctioning',
                    edgecolor='darkorange', linewidth=0.8)
        ax3.axvline(x=0.5, color='red', linestyle='--', linewidth=2,
                   label='Triage Threshold', alpha=0.8)
        ax3.set_xlabel('Malfunction Likelihood Score', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.set_title('Malfunction Likelihood Distribution',
                     fontsize=11, fontweight='bold', pad=10)
        ax3.legend(fontsize=9, framealpha=0.9)
        ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        # Panel 4: Device Distribution (Pie Chart)
        ax4 = fig.add_subplot(gs[1, 0])
        device_counts = [len(normal_indices), len(malfunctioning_indices)]
        device_labels = [f'Normal\n({len(normal_indices)})',
                        f'Malfunctioning\n({len(malfunctioning_indices)})']
        colors_pie = ['#2ecc71', '#e67e22']
        explode = (0.05, 0.1) if len(malfunctioning_indices) > 0 else (0, 0)
        if sum(device_counts) > 0:
            wedges, texts, autotexts = ax4.pie(device_counts, labels=device_labels,
                                               colors=colors_pie, autopct='%1.1f%%',
                                               startangle=90,
                                               textprops={'fontsize': 10, 'weight': 'bold'},
                                               explode=explode, shadow=True)
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontsize(11)
            ax4.set_title('Device Distribution', fontsize=11, fontweight='bold', pad=15)
        
        # Panel 5: Triage Performance Metrics
        ax5 = fig.add_subplot(gs[1, 1])
        flagged = np.sum(malfunction_likelihood > 0.5)
        tp = np.sum(malfunction_likelihood[malfunctioning_indices] > 0.5) if len(malfunctioning_indices) > 0 else 0
        fp = np.sum(malfunction_likelihood[normal_indices] > 0.5)
        metrics_names = ['Total\nFlagged', 'True\nPositives', 'False\nPositives']
        metrics_values = [flagged, tp, fp]
        colors = ['#3498db', '#2ecc71', '#e74c3c']
        bars = ax5.bar(metrics_names, metrics_values, color=colors, alpha=0.8,
                      edgecolor='black', linewidth=1.5)
        ax5.set_title('Triage Performance', fontsize=11, fontweight='bold', pad=10)
        ax5.set_ylabel('Device Count', fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y', linestyle='--')
        max_val = max(metrics_values) if metrics_values and max(metrics_values) > 0 else 1
        for bar, value in zip(bars, metrics_values):
            ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_val*0.03,
                    f'{int(value)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Panel 6: Average Metrics Comparison
        ax6 = fig.add_subplot(gs[1, 2])
        if len(malfunctioning_indices) > 0:
            normal_metrics = [
                trust_variance[normal_indices].mean(),
                abs(coordination_scores[normal_indices].mean()),
                abs(trust_drop[normal_indices].mean()),
                malfunction_likelihood[normal_indices].mean()
            ]
            malf_metrics = [
                trust_variance[malfunctioning_indices].mean(),
                abs(coordination_scores[malfunctioning_indices].mean()),
                abs(trust_drop[malfunctioning_indices].mean()),
                malfunction_likelihood[malfunctioning_indices].mean()
            ]
            metric_labels = ['Variance', 'Coordination', 'Trust Drop', 'Likelihood']
            x = np.arange(len(metric_labels))
            width = 0.35
            
            ax6.bar(x - width/2, normal_metrics, width, label='Normal',
                   color='#2ecc71', alpha=0.8, edgecolor='darkgreen', linewidth=1.2)
            ax6.bar(x + width/2, malf_metrics, width, label='Malfunctioning',
                   color='#e67e22', alpha=0.8, edgecolor='darkorange', linewidth=1.2)
            
            ax6.set_ylabel('Metric Value', fontsize=10)
            ax6.set_title('Average Metrics Comparison',
                         fontsize=11, fontweight='bold', pad=10)
            ax6.set_xticks(x)
            ax6.set_xticklabels(metric_labels, fontsize=9)
            ax6.legend(fontsize=9, framealpha=0.9)
            ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax6.set_ylim(bottom=0)
        else:
            ax6.text(0.5, 0.5, 'No malfunctioning devices to compare',
                    ha='center', va='center', transform=ax6.transAxes,
                    fontsize=11, style='italic', color='gray')
            ax6.set_title('Average Metrics Comparison',
                         fontsize=11, fontweight='bold', pad=10)
            ax6.set_xticks([])
            ax6.set_yticks([])
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/malfunction_triage_panel.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved malfunction triage panel to {output_dir}/malfunction_triage_panel.png")
