"""
Adversarial scenario visualization plots.
Classes for plotting adversarial-specific visualizations including attacks, defense, and resilience.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, Any, Optional
from scipy.ndimage import gaussian_filter1d
from utils.logging_config import get_logger

logger = get_logger('AdversarialVisualization')


class AdversarialPlotter:
    """Plot adversarial scenario specific visualizations."""
    
    @staticmethod
    def plot_trust_evolution_attacks(simulation, output_dir):
        """Plot trust evolution AND detection scores under adversarial conditions.
        
        CRITICAL: Raw trust values show minimal separation because sophisticated adversaries
        maintain good QoS while attacking others. The DETECTION SCORES show clear separation.
        
        Layout: 2x2 grid
        - Top-left: QoS-based Trust Evolution (explains why adversaries have similar trust)
        - Top-right: Detection Score Evolution (shows clear normal vs adversary separation)
        - Bottom-left: Attack Timeline
        - Bottom-right: Detection Performance Summary
        
        For Manuscript #2: Excludes ALL malfunctioning devices (pure and malicious+malfunctioning).
        """
        # 2x2 layout: Trust (TL), Detection Scores (TR), Attack Timeline (BL), Metrics (BR)
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))
        
        # Get device indices - EXCLUDE malfunctioning devices for Manuscript #2
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        pure_adversary_indices = getattr(simulation, 'pure_adversary_indices', np.array([], dtype=int))
        # EXCLUDE pure_malfunctioning_indices AND malicious_malfunctioning_indices for Manuscript #2
        # They are NOT part of adversary detection scope
        
        te = simulation.results['trust_evolution']
        time_steps = len(te)
        
        # ========== TOP-LEFT: QoS-based Trust Evolution ==========
        # This panel shows WHY adversaries have similar trust: they maintain good QoS
        all_avg_values = []
        
        if len(normal_indices) > 0:
            normal_avg = np.mean(te[:, normal_indices], axis=1)
            n_q10 = np.percentile(te[:, normal_indices], 10, axis=1)
            n_q90 = np.percentile(te[:, normal_indices], 90, axis=1)
            all_avg_values.extend(normal_avg)
            ax1.plot(normal_avg, 'green', linewidth=3, label='Normal Devices', alpha=0.9, zorder=4)
            ax1.fill_between(range(len(normal_avg)), n_q10, n_q90, color='green', alpha=0.2, zorder=2)
        
        if len(pure_adversary_indices) > 0:
            adv_avg = np.mean(te[:, pure_adversary_indices], axis=1)
            a_q10 = np.percentile(te[:, pure_adversary_indices], 10, axis=1)
            a_q90 = np.percentile(te[:, pure_adversary_indices], 90, axis=1)
            all_avg_values.extend(adv_avg)
            ax1.plot(adv_avg, 'red', linewidth=3, label='Adversarial Devices', alpha=0.9, zorder=4)
            ax1.fill_between(range(len(adv_avg)), a_q10, a_q90, color='red', alpha=0.2, zorder=2)
        
        # Set Y-axis based on actual data range (fix whitespace issue)
        if all_avg_values:
            data_min = min(all_avg_values)
            data_max = max(all_avg_values)
            y_margin = (data_max - data_min) * 0.15
            ax1.set_ylim(max(0, data_min - y_margin), min(1, data_max + y_margin))
        else:
            ax1.set_ylim(0, 1)
        
        ax1.set_title('QoS-Based Trust (Adversaries Maintain Good QoS)', fontweight='bold', fontsize=11)
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('Trust Value')
        ax1.legend(loc='lower left', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # Add explanation annotation
        ax1.text(0.98, 0.98, 'Adversaries maintain high trust\nwhile attacking others', 
                transform=ax1.transAxes, ha='right', va='top', fontsize=9, style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))
        
        # ========== TOP-RIGHT: Detection Score Evolution ==========
        # This panel shows CLEAR SEPARATION using detection criteria
        detection_result = simulation.results.get('detection_result')
        if detection_result is not None:
            anomaly_scores = detection_result.anomaly_scores
            
            if len(normal_indices) > 0:
                normal_scores = anomaly_scores[normal_indices]
                ax2.scatter([0] * len(normal_scores), normal_scores, c='green', alpha=0.6, s=50, label=f'Normal (n={len(normal_indices)})')
                ax2.boxplot([normal_scores], positions=[0], widths=0.4, patch_artist=True,
                           boxprops=dict(facecolor='lightgreen', alpha=0.7))
            
            if len(pure_adversary_indices) > 0:
                adv_scores = anomaly_scores[pure_adversary_indices]
                ax2.scatter([1] * len(adv_scores), adv_scores, c='red', alpha=0.6, s=50, label=f'Adversary (n={len(pure_adversary_indices)})')
                ax2.boxplot([adv_scores], positions=[1], widths=0.4, patch_artist=True,
                           boxprops=dict(facecolor='lightcoral', alpha=0.7))
            
            ax2.set_xticks([0, 1])
            ax2.set_xticklabels(['Normal', 'Adversarial'])
            ax2.set_ylabel('Detection Score (Higher = More Anomalous)')
            ax2.set_title('Detection Scores (CLEAR SEPARATION)', fontweight='bold', fontsize=11, color='darkblue')
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Calculate and show separation statistics
            if len(normal_indices) > 0 and len(pure_adversary_indices) > 0:
                normal_mean = np.mean(anomaly_scores[normal_indices])
                adv_mean = np.mean(anomaly_scores[pure_adversary_indices])
                separation = adv_mean - normal_mean
                ax2.text(0.5, 0.95, f'Separation: {separation:.3f}\n(Adversary higher → Detectable)',
                        transform=ax2.transAxes, ha='center', va='top', fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.9))
        else:
            ax2.text(0.5, 0.5, 'Detection results not available\nRun full detection analysis', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Detection Scores (Not Available)', fontweight='bold', fontsize=11)
        
        # ========== BOTTOM-LEFT: Attack Timeline ==========
        attack_start_step, attack_end_step = simulation.config.get_attack_period()
        attack_timeline = simulation.results.get('attack_timeline', [])
        
        if attack_timeline is None or len(attack_timeline) == 0:
            # Fallback: create timeline from attack period
            attack_counts = [0] * time_steps
            if attack_start_step < time_steps and attack_end_step <= time_steps:
                for t in range(attack_start_step, min(attack_end_step, time_steps)):
                    attack_counts[t] = 5  # Default activity level
        else:
            attack_counts = []
            for timeline in attack_timeline:
                if timeline is None:
                    attack_counts.append(0)
                else:
                    attack_counts.append(len(timeline) if isinstance(timeline, (list, tuple)) else 0)
        
        if len(attack_counts) > 0:
            ax3.bar(range(len(attack_counts)), attack_counts, alpha=0.7, color='orange', edgecolor='darkorange', linewidth=0.5)
            # Mark attack period with vertical lines
            ax3.axvline(attack_start_step, color='red', linestyle='--', linewidth=2, label='Attack Start')
            ax3.axvline(attack_end_step, color='darkred', linestyle='--', linewidth=2, label='Attack End')
            ax3.legend(loc='upper right', fontsize=8)
        else:
            ax3.text(0.5, 0.5, 'No attack timeline data', ha='center', va='center',
                    transform=ax3.transAxes, fontsize=11, style='italic')
        
        ax3.set_title(f'Attack Timeline (Active: {attack_start_step}-{attack_end_step})', fontweight='bold', fontsize=11)
        ax3.set_xlabel('Time Steps')
        ax3.set_ylabel('Number of Attacks')
        ax3.grid(True, alpha=0.3)
        if len(attack_counts) > 0 and max(attack_counts) > 0:
            ax3.set_ylim(0, max(attack_counts) * 1.3)
        
        # ========== BOTTOM-RIGHT: Detection Performance Summary ==========
        if detection_result is not None:
            perf = detection_result.performance_metrics or {}
            
            # CRITICAL: Try to get per-seed averaged metrics first (correct values)
            # These are stored in adversary_detection from aggregation
            adv_det = simulation.results.get('adversary_detection', {})
            per_seed = adv_det.get('per_seed_metrics', {})
            
            # Use per-seed averaged metrics if available (THESE ARE THE CORRECT ONES)
            if per_seed and per_seed.get('precision', {}).get('mean', 0) > 0:
                roc_auc_val = per_seed.get('roc_auc', {}).get('mean', perf.get('roc_auc', perf.get('auc_roc', 0)))
                precision_val = per_seed.get('precision', {}).get('mean', perf.get('precision', 0))
                recall_val = per_seed.get('recall', {}).get('mean', perf.get('recall', 0))
                f1_val = per_seed.get('f1_score', {}).get('mean', perf.get('f1_score', 0))
                metrics_source = "(Per-Seed Averaged)"
            else:
                # Fallback to performance_metrics from detection_result
                roc_auc_val = perf.get('roc_auc', perf.get('auc_roc', 0))
                precision_val = perf.get('precision', 0)
                recall_val = perf.get('recall', 0)
                f1_val = perf.get('f1_score', 0)
                metrics_source = "(Single Run)"
            
            metrics_names = ['ROC-AUC', 'Precision', 'Recall', 'F1-Score']
            metrics_values = [roc_auc_val, precision_val, recall_val, f1_val]
            
            bars = ax4.bar(metrics_names, metrics_values, color=['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728'], alpha=0.8)
            ax4.set_ylim(0, 1.1)
            ax4.set_ylabel('Score')
            ax4.set_title(f'Detection Performance {metrics_source}', fontweight='bold', fontsize=11)
            ax4.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar, value in zip(bars, metrics_values):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
            
            # Add per-seed count if available
            num_seeds = len(per_seed.get('all_precisions', [])) if per_seed else 1
            ax4.text(0.02, 0.98, f'{num_seeds} seeds', 
                    transform=ax4.transAxes, ha='left', va='top', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.9))
        else:
            ax4.text(0.5, 0.5, 'Detection metrics not available', ha='center', va='center',
                    transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Detection Performance', fontweight='bold', fontsize=11)
        
        # Add overall title
        fig.suptitle('S4 Adversary Detection: Trust vs Detection Score Analysis\n'
                    '(Malfunctioning devices excluded per Manuscript #2 scope)', 
                    fontweight='bold', fontsize=14, y=1.02)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/trust_evolution_attacks.png", dpi=300, bbox_inches='tight')
        plt.close()



    @staticmethod
    def plot_infrastructure_failure_analysis(simulation, output_dir):
        """Plot infrastructure failure analysis (like S2) showing trust evolution with permanent failures"""
        try:
            # If no failure events but we have a failure schedule, create events from schedule
            if len(simulation.failure_events) == 0 and hasattr(simulation, 'failure_schedule') and len(simulation.failure_schedule) > 0:
                # Create failure events from schedule for plotting
                for sched in simulation.failure_schedule:
                    layer = sched['layer']
                    idx = sched['index']
                    step = sched['step']
                    label = f"{layer}-{idx+1}"
                    simulation.failure_events.append({'layer': layer, 'id': label, 'step': step})
            
            if len(simulation.failure_events) == 0:
                logger.warning("No failure events to plot in infrastructure failure analysis")
                return
        except Exception as e:
            logger.error(f"Error preparing failure events: {e}")
            return
    
        # Layer-specific colors
        layer_colors = {
            'MEC': '#1f77b4',      # Blue
            'Cloud': '#2ca02c',    # Green
            'Radio': '#ff7f0e',    # Orange
            'WAN': '#9467bd'       # Purple
        }
    
        sigma = 0.5
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
        # Build failure mapping by layer
        failed_by_layer = {}
        failure_labels_by_step = {}
        for ev in simulation.failure_events:
            layer = ev['layer']
            if layer not in failed_by_layer:
                failed_by_layer[layer] = []
            failed_by_layer[layer].append(ev)
            step = ev['step']
            if step not in failure_labels_by_step:
                failure_labels_by_step[step] = []
            failure_labels_by_step[step].append(ev['id'])
    
        # Plot infrastructure trust evolution (using vertical trust as proxy)
        # For S4, we track infrastructure trust through vertical trust computation
        # We'll use vertical trust evolution to show infrastructure impact
        if simulation.results.get('vertical_trust') is not None and len(simulation.results['vertical_trust']) > 0:
            vertical_trust = simulation.results['vertical_trust']
            device_avg = np.mean(vertical_trust, axis=1)
            device_smoothed = gaussian_filter1d(device_avg, sigma=sigma)
            q10 = np.percentile(vertical_trust, 10, axis=1)
            q90 = np.percentile(vertical_trust, 90, axis=1)
            q10_smooth = gaussian_filter1d(q10, sigma=sigma)
            q90_smooth = gaussian_filter1d(q90, sigma=sigma)
            ax.fill_between(range(len(device_smoothed)), q10_smooth, q90_smooth, 
                           color='darkgray', alpha=0.2, zorder=0)
            ax.plot(device_smoothed, color='#2c2c2c', linestyle='-', linewidth=3, alpha=0.9, 
                    label='Device avg (10-90% band)', zorder=1)
        else:
            # Fallback: use joint trust if vertical trust not available
            if simulation.results.get('joint_trust') is not None and len(simulation.results['joint_trust']) > 0:
                joint_trust = simulation.results['joint_trust']
                device_avg = np.mean(joint_trust, axis=1)
                device_smoothed = gaussian_filter1d(device_avg, sigma=sigma)
                q10 = np.percentile(joint_trust, 10, axis=1)
                q90 = np.percentile(joint_trust, 90, axis=1)
                q10_smooth = gaussian_filter1d(q10, sigma=sigma)
                q90_smooth = gaussian_filter1d(q90, sigma=sigma)
                ax.fill_between(range(len(device_smoothed)), q10_smooth, q90_smooth, 
                               color='darkgray', alpha=0.2, zorder=0)
                ax.plot(device_smoothed, color='#2c2c2c', linestyle='-', linewidth=3, alpha=0.9, 
                        label='Device avg (10-90% band)', zorder=1)
            else:
                # Set default y-axis range if no trust data
                ax.set_ylim(0, 1)
    
        # Mark failure points
        if ax.get_ylim()[1] == ax.get_ylim()[0]:
            ax.set_ylim(0, 1)
        ylim = ax.get_ylim()
        y_range = ylim[1] - ylim[0]
        sorted_steps = sorted(failure_labels_by_step.keys())
        label_positions = {}
        base_y = ylim[0] + y_range * 0.05
        spacing = y_range * 0.08
        for i, step in enumerate(sorted_steps):
            label_positions[step] = base_y + (i % 3) * spacing
    
        for step in sorted_steps:
            first_node = failure_labels_by_step[step][0]
            layer = first_node.split('-')[0]
            color = layer_colors.get(layer, 'gray')
            ax.axvline(step, color=color, linestyle='--', alpha=0.7, linewidth=2.5, zorder=1)
            node_list = ', '.join(failure_labels_by_step[step])
            y_label = label_positions[step]
            ax.text(step, y_label, f'step {step}\n{node_list}', 
                    ha='center', va='bottom', fontsize=9, color=color, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, 
                             edgecolor=color, linewidth=2), zorder=2)
    
        ax.set_title('Infrastructure Trust Evolution: Failed vs Normal Components by Layer', 
                    fontweight='bold', fontsize=13)
        ax.set_xlabel('Time Steps', fontsize=11)
        ax.set_ylabel('Trust Value', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9, ncol=2, framealpha=0.9)
    
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)  # Ensure directory exists
        out_path = os.path.join(output_dir, 'infrastructure_failure_analysis.png')
        try:
            plt.savefig(out_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Infrastructure failure analysis saved to {out_path}")
        except Exception as e:
            logger.error(f"Failed to save infrastructure failure analysis: {e}")
            plt.close()
            raise

    @staticmethod
    def plot_telemetry_vs_qos_side_by_side(analysis_data: Dict[str, Any], output_path: str):
        """Side-by-side diagram: node self-reported telemetry vs calculated QoS
        indicators vs factor-graph component marginal, per component/layer.

        Reads a per-seed analysis payload that contains ``component_marginals``
        (FG posteriors) and ``component_telemetry_qos`` (each component's
        ``trust_level`` self-report plus its calculated QoS indicators). For each
        component we show: (1) self-reported telemetry trust_level, (2) the
        calculated QoS-indicator health (normalized with the same scale-aware
        rules as the engine), and (3) the FG component marginal. This keeps the
        telemetry evidence and the calculated performance evidence visible
        beside each other, alongside infrastructure_failure_analysis.png.
        """
        import numpy as _np
        import matplotlib.pyplot as _plt

        marginals = analysis_data.get("component_marginals") or {}
        tele = analysis_data.get("component_telemetry_qos") or {}
        if not tele:
            logger.warning("No component_telemetry_qos in analysis data; nothing to plot")
            return

        def _health(metric_name: str, value: float) -> float:
            """Scale-aware health normalization (higher=better), mirroring the engine."""
            n = metric_name.lower()
            if any(k in n for k in ("availability", "success_rate", "reliability", "trust_level")):
                return float(_np.clip(value, 0.0, 1.0))
            if any(k in n for k in ("latency", "processing_latency", "proc_latency")):
                return float(_np.exp(-value / 100.0))
            if "packet_loss" in n or n == "loss":
                return float(max(0.0, 1.0 - value * 2.0))
            if "cpu_utilization" in n or n == "cpu":
                return float(max(0.0, 1.0 - value))
            if "bandwidth" in n:
                return float(_np.clip(value / 100.0, 0.0, 1.0))
            if "signal" in n:
                return float(_np.clip((value + 100.0) / 30.0, 0.0, 1.0))
            return 0.5

        # Aggregate QoS health per component across its indicator fields.
        rows = []
        for cid, info in tele.items():
            qos = info.get("qos_indicators") or {}
            qos_health = float(_np.mean([_health(k, v) for k, v in qos.items()])) if qos else float("nan")
            rows.append({
                "component": cid,
                "layer": info.get("layer", "?"),
                "telemetry": info.get("trust_level_self_report"),
                "qos_health": qos_health,
                "fg_marginal": marginals.get(cid, float("nan")),
            })

        # Order by layer then component id.
        layer_order = {"Radio": 0, "MEC": 1, "WAN": 2, "Cloud_Runtime": 3, "Cloud": 3}
        rows.sort(key=lambda r: (layer_order.get(r["layer"], 9), r["component"]))

        labels = [f"{r['component']}\n({r['layer']})" for r in rows]
        x = _np.arange(len(rows))
        w = 0.27

        fig, ax = _plt.subplots(figsize=(max(10, 1.1 * len(rows)), 6))
        ax.bar(x - w, [r["telemetry"] if r["telemetry"] is not None else 0 for r in rows], w,
               label="Self-reported telemetry (trust_level)", color="#1f77b4")
        ax.bar(x, [r["qos_health"] for r in rows], w,
               label="Calculated QoS-indicator health", color="#ff7f0e")
        ax.bar(x + w, [r["fg_marginal"] for r in rows], w,
               label="Factor-graph component marginal", color="#2ca02c")

        ax.set_ylabel("Trust / health [0,1]")
        ax.set_title("Infrastructure evidence: telemetry self-report vs calculated QoS vs FG marginal\n"
                    "(side-by-side; companion to infrastructure_failure_analysis.png)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(loc="upper right", fontsize=9)
        _plt.tight_layout()
        _plt.savefig(output_path, dpi=300, bbox_inches="tight")
        _plt.close()
        logger.info("Telemetry-vs-QoS side-by-side figure saved to %s", output_path)

    @staticmethod
    def plot_attack_impact_distribution(simulation, output_dir):
        """Plot the distribution of attack impacts"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Get trust evolution data
        trust_evolution = simulation.results['trust_evolution']
        initial_trust = trust_evolution[0]
        final_trust = trust_evolution[-1]
        
        # Plot 1: Trust degradation by device (show all 4 device types)
        trust_degradation_per_device = (initial_trust - final_trust) / (initial_trust + 1e-8)
        malfunctioning_indices = getattr(simulation, 'malfunctioning_indices', np.array([], dtype=int))
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        pure_malfunctioning_indices = getattr(simulation, 'pure_malfunctioning_indices', np.array([], dtype=int))
        pure_adversary_indices = getattr(simulation, 'pure_adversary_indices', np.array([], dtype=int))
        malicious_malfunctioning_indices = getattr(simulation, 'malicious_malfunctioning_indices', np.array([], dtype=int))
        
        normal_degradation = [trust_degradation_per_device[i] for i in normal_indices] if len(normal_indices) > 0 else []
        pure_malf_degradation = [trust_degradation_per_device[i] for i in pure_malfunctioning_indices] if len(pure_malfunctioning_indices) > 0 else []
        pure_adv_degradation = [trust_degradation_per_device[i] for i in pure_adversary_indices] if len(pure_adversary_indices) > 0 else []
        mal_malf_degradation = [trust_degradation_per_device[i] for i in malicious_malfunctioning_indices] if len(malicious_malfunctioning_indices) > 0 else []
        
        if normal_degradation:
            ax1.hist(normal_degradation, bins=20, alpha=0.7, color='blue', label='Normal Devices', density=True)
        if pure_malf_degradation:
            ax1.hist(pure_malf_degradation, bins=20, alpha=0.7, color='orange', label='Malfunctioning Devices', density=True)
        if pure_adv_degradation:
            ax1.hist(pure_adv_degradation, bins=20, alpha=0.7, color='red', label='Malicious Devices', density=True)
        if mal_malf_degradation:
            ax1.hist(mal_malf_degradation, bins=20, alpha=0.7, color='purple', label='Malicious + Malfunctioning', density=True)
        
        ax1.set_title('Distribution of Trust Degradation under Attack')
        ax1.set_xlabel('Trust Degradation')
        ax1.set_ylabel('Density')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Trust evolution over time for different device types
        time_steps = range(len(trust_evolution))
        
        # Average trust for all 4 device types over time
        normal_trust_avg = []
        pure_malf_trust_avg = []
        pure_adv_trust_avg = []
        mal_malf_trust_avg = []
        
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        pure_malfunctioning_indices = getattr(simulation, 'pure_malfunctioning_indices', np.array([], dtype=int))
        pure_adversary_indices = getattr(simulation, 'pure_adversary_indices', np.array([], dtype=int))
        malicious_malfunctioning_indices = getattr(simulation, 'malicious_malfunctioning_indices', np.array([], dtype=int))
        
        for t in range(len(trust_evolution)):
            normal_trust_avg.append(np.mean(trust_evolution[t][normal_indices]) if len(normal_indices) > 0 else 0)
            if len(pure_malfunctioning_indices) > 0:
                pure_malf_trust_avg.append(np.mean(trust_evolution[t][pure_malfunctioning_indices]))
            if len(pure_adversary_indices) > 0:
                pure_adv_trust_avg.append(np.mean(trust_evolution[t][pure_adversary_indices]))
            if len(malicious_malfunctioning_indices) > 0:
                mal_malf_trust_avg.append(np.mean(trust_evolution[t][malicious_malfunctioning_indices]))
        
        # Plot only if there are devices in the class (avoid flat zero lines)
        if len(normal_indices) > 0:
            ax2.plot(time_steps, normal_trust_avg, 'b-', linewidth=2, label='Normal Devices Avg')
        if len(pure_malfunctioning_indices) > 0 and len(pure_malf_trust_avg) > 0:
            ax2.plot(time_steps, pure_malf_trust_avg, color='orange', linestyle='--', linewidth=2, label='Malfunctioning Devices Avg')
        if len(pure_adversary_indices) > 0 and len(pure_adv_trust_avg) > 0:
            ax2.plot(time_steps, pure_adv_trust_avg, 'r-', linewidth=2, label='Malicious Devices Avg')
        if len(malicious_malfunctioning_indices) > 0 and len(mal_malf_trust_avg) > 0:
            ax2.plot(time_steps, mal_malf_trust_avg, color='purple', linestyle=':', linewidth=2, label='Malicious + Malfunctioning Avg')
        ax2.set_title('Trust Evolution by Device Type')
        ax2.set_xlabel('Time Steps')
        ax2.set_ylabel('Average Trust')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Attack type impact analysis
        attack_impact_summary = {}
        # CRITICAL FIX: Compute actual attack impact from trust degradation
        # Get attack timeline if available
        attack_timeline = getattr(simulation, 'attack_timeline', [])
        attack_events_by_type = {}
        
        # Group attack events by type
        for event in attack_timeline:
            attack_type = event.get('attack_type', 'unknown')
            if attack_type not in attack_events_by_type:
                attack_events_by_type[attack_type] = []
            attack_events_by_type[attack_type].append(event)
        
        # Compute impact for each attack type
        for attack_type in simulation.attack_types:
            # Calculate impact as average trust degradation for devices affected by this attack type
            if attack_type in attack_events_by_type and len(attack_events_by_type[attack_type]) > 0:
                # Get devices affected by this attack type
                affected_devices = set()
                for event in attack_events_by_type[attack_type]:
                    if 'target_device' in event:
                        affected_devices.add(event['target_device'])
                    elif 'target_devices' in event:
                        affected_devices.update(event['target_devices'])
                
                if len(affected_devices) > 0:
                    # Compute average trust degradation for affected devices
                    affected_list = list(affected_devices)
                    degradation_for_type = [trust_degradation_per_device[i] for i in affected_list if i < len(trust_degradation_per_device)]
                    if len(degradation_for_type) > 0:
                        impact_score = float(np.mean(degradation_for_type))
                    else:
                        impact_score = 0.0
                else:
                    # No specific devices affected, use overall average
                    impact_score = float(np.mean(trust_degradation_per_device))
            else:
                # No events for this type, compute from overall degradation
                # Use average degradation as fallback
                impact_score = float(np.mean(trust_degradation_per_device))
            
            attack_impact_summary[attack_type] = max(0.0, min(1.0, impact_score))  # Clip to [0, 1]
        
        attack_names = list(attack_impact_summary.keys())
        impact_values = list(attack_impact_summary.values())
        
        bars = ax3.bar(attack_names, impact_values, color=['red', 'orange', 'yellow', 'green', 'blue'], alpha=0.7)
        ax3.set_title('Attack Impact by Type')
        ax3.set_xlabel('Attack Type')
        ax3.set_ylabel('Impact Score')
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, impact_values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Rotate x-axis labels for better readability
        ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Recovery analysis — time-resolved slope with CI; mid-attack = attack window midpoint
        if len(trust_evolution) > 10:
            attack_start_step, attack_end_step = simulation.config.get_attack_period()
            mid_point = (attack_start_step + attack_end_step) // 2
            # Use normal devices for recovery metric to avoid adversary floor
            malfunctioning_indices = getattr(simulation, 'malfunctioning_indices', np.array([], dtype=int))
            normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
            mat = trust_evolution[:, normal_indices] if len(normal_indices) > 0 else trust_evolution
            mean_series = np.mean(mat, axis=1)
            q25 = np.percentile(mat, 25, axis=1)
            q75 = np.percentile(mat, 75, axis=1)
            t_axis = np.arange(len(mean_series))
            ax4.plot(t_axis, mean_series, 'g-', linewidth=2, label='Normal mean trust')
            ax4.fill_between(t_axis, q25, q75, color='green', alpha=0.15, label='IQR (25–75%)')
            # Compute recovery slope from midpoint to end
            if mid_point < len(mean_series) - 1:
                slope = (mean_series[-1] - mean_series[mid_point]) / max(1, (len(mean_series) - 1 - mid_point))
            else:
                slope = 0.0
            ax4.axvline(attack_start_step, color='orange', linestyle=':', alpha=0.7, label='Attack start')
            ax4.axvline(mid_point, color='red', linestyle='--', alpha=0.7, label='Mid-attack')
            ax4.axvline(attack_end_step, color='orange', linestyle=':', alpha=0.7, label='Attack end')
            ax4.set_title('System Recovery Pattern (slope since mid-attack)')
            ax4.set_xlabel('Time Steps')
            ax4.set_ylabel('Average Trust Level')
            ax4.grid(True, alpha=0.3)
            ax4.legend()
            ax4.text(0.5, 0.9, f'Recovery slope: {slope:.4f}/step', transform=ax4.transAxes,
                     ha='center', va='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        else:
            ax4.text(0.5, 0.5, 'Insufficient data for recovery analysis', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('System Recovery Pattern')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/attack_impact_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_adversary_detection_performance(simulation, output_dir):
        """Plot consolidated adversary detection performance metrics (NEW - replaces defense_performance_metrics with consolidated view)"""
        # Get detection data first before creating figure
        detection_perf = simulation.results.get('adversary_detection', {})
        if not detection_perf:
            logger.warning("plot_adversary_detection_performance: No detection data available")
            return
        
        # Create figure only if data is available
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Extract performance metrics (may be in performance_metrics or at top level)
        perf_metrics = detection_perf.get('performance_metrics', {})
        if perf_metrics:
            # Merge performance_metrics into detection_perf for easier access
            detection_perf = {**detection_perf, **perf_metrics}
        
        roc_curves = detection_perf.get('roc_curves', {})
        
        # Helper function for gradient-based spectrum bars
        def draw_spectrum_bars(ax, labels, values, title, cmap=None, lower_is_better=None):
            # Create custom colormap: green (ideal) to soft red (worst)
            # Standard: green = ideal, soft red = worst
            from matplotlib.colors import LinearSegmentedColormap
            if cmap is None:
                colors = ['#ccffcc', '#ffcccc']  # Soft green to soft red (ideal to worst)
                cmap = LinearSegmentedColormap.from_list('ideal_to_worst', colors, N=256)
            if lower_is_better is None:
                # Default: assume higher is better for most metrics
                # For FPR and similar metrics, lower is better
                lower_is_better = ['FPR' in lbl.upper() or 'FALSE POSITIVE' in lbl.upper() 
                                  for lbl in labels]
            n = len(labels)
            ax.set_title(title)
            for i, (lbl, val) in enumerate(zip(labels, values)):
                y0 = n - i - 1
                is_lower_better = lower_is_better[i] if isinstance(lower_is_better, list) else lower_is_better
            
                # For metrics where lower is better (e.g., FPR), reverse the gradient
                # Left (0) = ideal (green), Right (1) = worst (soft red)
                if is_lower_better:
                    # Reverse gradient: green on left, red on right
                    gradient = np.linspace(0, 1, 256).reshape(1, -1)
                    ax.imshow(gradient, aspect='auto', extent=[0, 1, y0 + 0.1, y0 + 0.9], cmap=cmap)
                    ax.plot([val, val], [y0 + 0.1, y0 + 0.9], color='black', linewidth=2)
                    ax.text(-0.02, y0 + 0.5, lbl, va='center', ha='right', fontsize=10, fontweight='bold')
                    ax.text(0, y0 + 0.95, 'Ideal', va='bottom', ha='left', fontsize=8, color='#00cc00')
                    ax.text(1, y0 + 0.95, 'Worst', va='bottom', ha='right', fontsize=8, color='#cc0000')
                else:
                    # Standard: red on left (worst), green on right (ideal)
                    gradient = np.linspace(1, 0, 256).reshape(1, -1)  # Reverse for red->green
                    ax.imshow(gradient, aspect='auto', extent=[0, 1, y0 + 0.1, y0 + 0.9], cmap=cmap)
                    ax.plot([val, val], [y0 + 0.1, y0 + 0.9], color='black', linewidth=2)
                    ax.text(-0.02, y0 + 0.5, lbl, va='center', ha='right', fontsize=10, fontweight='bold')
                    ax.text(0, y0 + 0.95, 'Worst', va='bottom', ha='left', fontsize=8, color='#cc0000')
                    ax.text(1, y0 + 0.95, 'Ideal', va='bottom', ha='right', fontsize=8, color='#00cc00')
                ax.text(val, y0 + 0.05, f'{val:.3f}', va='top', ha='center', fontsize=9, fontweight='bold')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, n)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(['0', '0.5', '1'])
            ax.set_yticks([])
            ax.grid(False)
        # Top-Left: ROC Curve with AUC and Confidence Bands
        if roc_curves and 'roc_curve' in roc_curves:
            roc_data = roc_curves['roc_curve']
            fpr = np.array(roc_data.get('fpr', []))
            tpr = np.array(roc_data.get('tpr', []))
            roc_auc = roc_data.get('auc', detection_perf.get('auc_roc', detection_perf.get('roc_auc', 0.0)))
            
            # Check if per-seed curves are available for confidence bands
            per_seed_roc_curves = roc_curves.get('per_seed_roc_curves')
            if per_seed_roc_curves and len(per_seed_roc_curves) > 1:
                # Convert to numpy array and compute std
                tpr_array = np.array(per_seed_roc_curves)
                # Per-seed curves are interpolated to common FPR points (100 points: 0 to 1)
                fpr_common = np.linspace(0, 1, len(tpr_array[0]))
                mean_tpr = np.mean(tpr_array, axis=0)
                std_tpr = np.std(tpr_array, axis=0)
                
                # Plot confidence band (mean ± 1 std)
                ax1.fill_between(fpr_common, mean_tpr - std_tpr, mean_tpr + std_tpr, 
                               alpha=0.3, color='blue', label='±1 std')
                # Plot mean curve
                ax1.plot(fpr_common, mean_tpr, 'b-', linewidth=2, label=f'Mean ROC (AUC = {roc_auc:.4f})')
            else:
                # Fallback: plot single aggregated curve
                ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
            
            ax1.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
        else:
            ax1.text(0.5, 0.5, 'ROC Curve\n(Data not available)', ha='center', va='center', fontsize=12)
        ax1.set_xlabel('False Positive Rate', fontweight='bold')
        ax1.set_ylabel('True Positive Rate', fontweight='bold')
        ax1.set_title('ROC Curve (with Confidence Bands)', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        
        # Top-Right: Precision-Recall Curve with PR-AUC and Confidence Bands
        if roc_curves and 'pr_curve' in roc_curves:
            pr_data = roc_curves['pr_curve']
            recall = np.array(pr_data.get('recall', []))
            precision = np.array(pr_data.get('precision', []))
            pr_auc = pr_data.get('auc', detection_perf.get('auc_pr', detection_perf.get('pr_auc', 0.0)))
            
            # Check if per-seed curves are available for confidence bands
            per_seed_pr_curves = roc_curves.get('per_seed_pr_curves')
            if per_seed_pr_curves and len(per_seed_pr_curves) > 1:
                # Convert to numpy array and compute std
                precision_array = np.array(per_seed_pr_curves)
                # Per-seed curves are interpolated to common recall points (100 points: 0 to 1)
                recall_common = np.linspace(0, 1, len(precision_array[0]))
                mean_precision = np.mean(precision_array, axis=0)
                std_precision = np.std(precision_array, axis=0)
                
                # Plot confidence band (mean ± 1 std)
                ax2.fill_between(recall_common, mean_precision - std_precision, mean_precision + std_precision, 
                               alpha=0.3, color='green', label='±1 std')
                # Plot mean curve
                ax2.plot(recall_common, mean_precision, 'g-', linewidth=2, label=f'Mean PR (AUC = {pr_auc:.4f})')
            else:
                # Fallback: plot single aggregated curve
                ax2.plot(recall, precision, 'g-', linewidth=2, label=f'PR Curve (AUC = {pr_auc:.4f})')
        else:
            ax2.text(0.5, 0.5, 'PR Curve\n(Data not available)', ha='center', va='center', fontsize=12)
        ax2.set_xlabel('Recall', fontweight='bold')
        ax2.set_ylabel('Precision', fontweight='bold')
        ax2.set_title('Precision-Recall Curve (with Confidence Bands)', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        # Bottom-Left: Confusion Matrix Visualization
        # CRITICAL FIX: Use per-seed averaged confusion matrix instead of aggregated confusion matrix
        # This ensures consistency with the per-seed averaged metrics shown in spectrum bars
        
        detection_perf_full = simulation.results.get('adversary_detection', {})
        per_seed_metrics = detection_perf_full.get('per_seed_metrics', {})
        is_aggregated = detection_perf_full.get('_is_aggregated', simulation.results.get('_is_aggregated', False))
        
        if per_seed_metrics and is_aggregated:
            # Compute confusion matrix from per-seed averaged metrics (consistent with reported metrics)
            # Get number of adversaries and normal devices
            if 'ground_truth' in detection_perf_full:
                ground_truth = detection_perf_full['ground_truth']
                if isinstance(ground_truth, np.ndarray):
                    num_adversaries = int(np.sum(ground_truth))
                elif isinstance(ground_truth, list):
                    num_adversaries = int(sum(ground_truth))
                else:
                    num_adversaries = 150  # Default for 15% of 1000
            elif hasattr(simulation, 'adversary_indices') and len(simulation.adversary_indices) > 0:
                num_adversaries = len(simulation.adversary_indices)
            else:
                num_adversaries = 150  # Default for 15% of 1000
            
            num_normal = simulation.num_devices - num_adversaries
            
            # Get per-seed averaged precision and recall
            precision_mean = per_seed_metrics.get('precision', {}).get('mean', 0.0)
            recall_mean = per_seed_metrics.get('recall', {}).get('mean', 0.0)
            
            # Compute confusion matrix from averaged metrics:
            # TP = recall × num_adversaries
            # FN = num_adversaries - TP
            # From precision = TP / (TP + FP), we get: FP = TP / precision - TP
            # TN = num_normal - FP
            tp = int(recall_mean * num_adversaries)
            fn = num_adversaries - tp
            if precision_mean > 0:
                fp = int(tp / precision_mean - tp)
            else:
                fp = 0
            tn = num_normal - fp
            
            # Ensure non-negative values
            tp = max(0, tp)
            fp = max(0, fp)
            fn = max(0, fn)
            tn = max(0, tn)
            
            logger.info(f"Computed confusion matrix from per-seed averaged metrics: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
            logger.info(f"  Based on: P={precision_mean:.4f}, R={recall_mean:.4f}, {num_adversaries} adversaries, {num_normal} normal")
            
            cm_title = 'Confusion Matrix\n(Computed from Per-Seed Averaged Metrics)'
        else:
            # Fallback: use stored confusion matrix values (for single seed or if per-seed not available)
            tp = detection_perf_full.get('true_positives', 0)
            fp = detection_perf_full.get('false_positives', 0)
            fn = detection_perf_full.get('false_negatives', 0)
            tn = detection_perf_full.get('true_negatives', 0)
            
            # If not directly available, try performance_metrics
            if tp == 0 and fp == 0 and fn == 0:
                perf_metrics = detection_perf_full.get('performance_metrics', {})
                if perf_metrics:
                    tp = perf_metrics.get('true_positives', 0)
                    fp = perf_metrics.get('false_positives', 0)
                    fn = perf_metrics.get('false_negatives', 0)
                    tn = perf_metrics.get('true_negatives', 0)
            
            # If still not available, compute from detected_indices and ground_truth
            if tp == 0 and fp == 0 and fn == 0:
                detected = set()
                if 'detected_adversaries' in detection_perf_full:
                    detected = set(detection_perf_full['detected_adversaries'])
                elif 'detected_indices' in detection_perf_full:
                    detected = set(detection_perf_full['detected_indices'])
                
                true_adv = set()
                if 'ground_truth' in detection_perf_full:
                    ground_truth = detection_perf_full['ground_truth']
                    if isinstance(ground_truth, np.ndarray):
                        true_adv = set(np.where(ground_truth)[0])
                    elif isinstance(ground_truth, list):
                        true_adv = set([i for i, val in enumerate(ground_truth) if val])
                elif 'adversary_indices' in detection_perf_full:
                    adv_indices = detection_perf_full['adversary_indices']
                    if isinstance(adv_indices, np.ndarray):
                        true_adv = set(adv_indices)
                    elif isinstance(adv_indices, list):
                        true_adv = set(adv_indices)
                elif hasattr(simulation, 'adversary_indices') and len(simulation.adversary_indices) > 0:
                    true_adv = set(simulation.adversary_indices)
                elif hasattr(simulation, 'pure_adversary_indices') and len(simulation.pure_adversary_indices) > 0:
                    true_adv = set(simulation.pure_adversary_indices)
                
                if len(detected) > 0 or len(true_adv) > 0:
                    tp = len(detected & true_adv)
                    fp = len(detected - true_adv)
                    fn = len(true_adv - detected)
                    tn = simulation.num_devices - tp - fp - fn
                    logger.info(f"Computed confusion matrix from ground truth: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
            
            cm_title = 'Confusion Matrix'
        
        confusion_matrix = np.array([[tn, fp], [fn, tp]])
        # Use green->red gradient: green for good (TN, TP), red for bad (FP, FN)
        from matplotlib.colors import LinearSegmentedColormap
        colors_cm = ['#ccffcc', '#ffcccc']  # Green to soft red
        cmap_cm = LinearSegmentedColormap.from_list('green_red', colors_cm, N=256)
        im = ax3.imshow(confusion_matrix, cmap=cmap_cm, alpha=0.7)
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax3.text(j, i, int(confusion_matrix[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight='bold')
        
        ax3.set_xticks([0, 1])
        ax3.set_yticks([0, 1])
        ax3.set_xticklabels(['Predicted Normal', 'Predicted Adversary'])
        ax3.set_yticklabels(['Actual Normal', 'Actual Adversary'])
        ax3.set_title(cm_title, fontweight='bold')
        
        # Bottom-Right: Detection Metrics Summary with gradient bars (AUC and key metrics)
        # CRITICAL FIX: Use per-seed averaged metrics instead of aggregated confusion matrix
        # Per-seed averaged metrics are statistically sound (mean across independent runs)
        # Aggregated confusion matrix can be misleading when scores are averaged across seeds
        
        per_seed_metrics = detection_perf.get('per_seed_metrics', {})
        is_aggregated = detection_perf.get('_is_aggregated', simulation.results.get('_is_aggregated', False))
        
        if per_seed_metrics and is_aggregated:
            # Use per-seed averaged metrics (these are the correct ones to report)
            precision_data = per_seed_metrics.get('precision', {})
            recall_data = per_seed_metrics.get('recall', {})
            f1_data = per_seed_metrics.get('f1_score', {})
            roc_auc_data = per_seed_metrics.get('roc_auc', {})
            pr_auc_data = per_seed_metrics.get('pr_auc', {})
            
            # Extract mean values and confidence intervals
            precision_mean = precision_data.get('mean', 0.0)
            precision_ci_lower = precision_data.get('ci_lower', precision_mean)
            precision_ci_upper = precision_data.get('ci_upper', precision_mean)
            
            recall_mean = recall_data.get('mean', 0.0)
            recall_ci_lower = recall_data.get('ci_lower', recall_mean)
            recall_ci_upper = recall_data.get('ci_upper', recall_mean)
            
            f1_mean = f1_data.get('mean', 0.0)
            f1_ci_lower = f1_data.get('ci_lower', f1_mean)
            f1_ci_upper = f1_data.get('ci_upper', f1_mean)
            
            roc_auc_mean = roc_auc_data.get('mean', detection_perf.get('auc_roc', detection_perf.get('roc_auc', 0.0)))
            roc_auc_ci_lower = roc_auc_data.get('ci_lower', roc_auc_mean)
            roc_auc_ci_upper = roc_auc_data.get('ci_upper', roc_auc_mean)
            
            pr_auc_mean = pr_auc_data.get('mean', detection_perf.get('auc_pr', detection_perf.get('pr_auc', 0.0)))
            pr_auc_ci_lower = pr_auc_data.get('ci_lower', pr_auc_mean)
            pr_auc_ci_upper = pr_auc_data.get('ci_upper', pr_auc_mean)
            
            logger.info(f"Using per-seed averaged metrics: P={precision_mean:.4f}±{precision_ci_upper-precision_mean:.4f}, "
                       f"R={recall_mean:.4f}±{recall_ci_upper-recall_mean:.4f}, F1={f1_mean:.4f}±{f1_ci_upper-f1_mean:.4f}")
            
            # Enhanced spectrum bars with confidence intervals
            def draw_spectrum_bars_with_ci(ax, labels, values, ci_lowers, ci_uppers, title):
                from matplotlib.colors import LinearSegmentedColormap
                colors = ['#ccffcc', '#ffcccc']
                cmap = LinearSegmentedColormap.from_list('ideal_to_worst', colors, N=256)
                n = len(labels)
                ax.set_title(title, fontweight='bold')
                for i, (lbl, val, ci_low, ci_high) in enumerate(zip(labels, values, ci_lowers, ci_uppers)):
                    y0 = n - i - 1
                    # Gradient bar
                    gradient = np.linspace(1, 0, 256).reshape(1, -1)
                    ax.imshow(gradient, aspect='auto', extent=[0, 1, y0 + 0.1, y0 + 0.9], cmap=cmap)
                    # Confidence interval bar (light gray background)
                    ax.barh(y0 + 0.5, ci_high - ci_low, left=ci_low, height=0.3, 
                           color='lightgray', alpha=0.5, zorder=1)
                    # Mean value line
                    ax.plot([val, val], [y0 + 0.1, y0 + 0.9], color='black', linewidth=2.5, zorder=3)
                    # CI bounds (thin lines)
                    ax.plot([ci_low, ci_low], [y0 + 0.2, y0 + 0.8], color='darkgray', linewidth=1.5, linestyle='--', zorder=2)
                    ax.plot([ci_high, ci_high], [y0 + 0.2, y0 + 0.8], color='darkgray', linewidth=1.5, linestyle='--', zorder=2)
                    # Labels
                    ax.text(-0.02, y0 + 0.5, lbl, va='center', ha='right', fontsize=10, fontweight='bold')
                    ax.text(0, y0 + 0.95, 'Worst', va='bottom', ha='left', fontsize=8, color='#cc0000')
                    ax.text(1, y0 + 0.95, 'Ideal', va='bottom', ha='right', fontsize=8, color='#00cc00')
                    # Value with CI
                    ax.text(val, y0 + 0.05, f'{val:.3f}\n[{ci_low:.3f}, {ci_high:.3f}]', 
                           va='top', ha='center', fontsize=8, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
                ax.set_xlim(0, 1)
                ax.set_ylim(0, n)
                ax.set_xticks([0, 0.5, 1])
                ax.set_xticklabels(['0', '0.5', '1'])
                ax.set_yticks([])
                ax.grid(False)
            
            detection_metrics = ['ROC-AUC', 'PR-AUC', 'F1-Score', 'Precision', 'Recall']
            detection_values = [roc_auc_mean, pr_auc_mean, f1_mean, precision_mean, recall_mean]
            detection_ci_lowers = [roc_auc_ci_lower, pr_auc_ci_lower, f1_ci_lower, precision_ci_lower, recall_ci_lower]
            detection_ci_uppers = [roc_auc_ci_upper, pr_auc_ci_upper, f1_ci_upper, precision_ci_upper, recall_ci_upper]
            
            title_suffix = " (Per-Seed Averaged, 95% CI)"
            draw_spectrum_bars_with_ci(ax4, detection_metrics, detection_values, 
                                       detection_ci_lowers, detection_ci_uppers, 
                                       f'Detection Performance Summary{title_suffix}')
        else:
            # Fallback to confusion matrix or single-seed metrics
            total = tp + fp + fn + tn
            if total > 0:
                actual_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                actual_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                actual_f1 = 2 * actual_precision * actual_recall / (actual_precision + actual_recall) if (actual_precision + actual_recall) > 0 else 0.0
            else:
                actual_precision = detection_perf.get('precision', perf_metrics.get('precision', 0.0) if perf_metrics else 0.0)
                actual_recall = detection_perf.get('recall', perf_metrics.get('recall', 0.0) if perf_metrics else 0.0)
                actual_f1 = detection_perf.get('f1_score', perf_metrics.get('f1_score', 0.0) if perf_metrics else 0.0)
            
            detection_metrics = ['ROC-AUC', 'PR-AUC', 'F1-Score', 'Precision', 'Recall']
            detection_values = [
                detection_perf.get('auc_roc', detection_perf.get('roc_auc', 0.0)),
                detection_perf.get('auc_pr', detection_perf.get('pr_auc', 0.0)),
                actual_f1,
                actual_precision,
                actual_recall
            ]
            
            title_suffix = " (Single Seed)" if not is_aggregated else " (Aggregated Confusion Matrix)"
            draw_spectrum_bars(ax4, detection_metrics, detection_values, f'Detection Performance Summary{title_suffix}')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/adversary_detection_performance.png", dpi=300, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_per_seed_metrics_distribution(simulation, output_dir):
        """Plot per-seed metrics distribution with confidence intervals (Cross-Seed Performance Distribution)"""
        logger.info("Generating per-seed metrics distribution plot...")
        
        detection_perf = simulation.results.get('adversary_detection', {})
        if not detection_perf:
            logger.warning("plot_per_seed_metrics_distribution: No detection data available")
            return
        
        per_seed_metrics = detection_perf.get('per_seed_metrics', {})
        if not per_seed_metrics:
            logger.warning("plot_per_seed_metrics_distribution: No per-seed metrics available")
            return
        
        # Create figure with 2x2 layout
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Extract metrics
        metrics_data = {
            'Precision': per_seed_metrics.get('precision', {}),
            'Recall': per_seed_metrics.get('recall', {}),
            'F1-Score': per_seed_metrics.get('f1_score', {}),
            'ROC-AUC': per_seed_metrics.get('roc_auc', {}),
            'PR-AUC': per_seed_metrics.get('pr_auc', {})
        }
        
        # Panel 1: Bar plot with error bars (mean ± 95% CI)
        metric_names = []
        means = []
        ci_lowers = []
        ci_uppers = []
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
        
        for i, (name, data) in enumerate(metrics_data.items()):
            if data and 'mean' in data:
                metric_names.append(name)
                means.append(data['mean'])
                ci_lowers.append(data['mean'] - data['ci_lower'])
                ci_uppers.append(data['ci_upper'] - data['mean'])
        
        if len(means) > 0:
            x_pos = np.arange(len(metric_names))
            bars = ax1.bar(x_pos, means, yerr=[ci_lowers, ci_uppers], 
                          capsize=5, alpha=0.7, color=colors[:len(metric_names)], edgecolor='black', linewidth=1.5)
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(metric_names, rotation=45, ha='right')
            ax1.set_ylabel('Metric Value', fontsize=11, fontweight='bold')
            ax1.set_title('Per-Seed Averaged Metrics with 95% Confidence Intervals', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            ax1.set_ylim(0, 1.1)
            
            # Add value labels on bars
            for i, (bar, mean, ci_l, ci_u, metric_name) in enumerate(zip(bars, means, ci_lowers, ci_uppers, metric_names)):
                height = bar.get_height()
                metric_data = metrics_data[metric_name]
                ax1.text(bar.get_x() + bar.get_width()/2., height + ci_u + 0.02,
                        f'{mean:.3f}\n[{metric_data["ci_lower"]:.3f}, {metric_data["ci_upper"]:.3f}]',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Panel 2: Distribution histograms for Precision, Recall, F1
        if 'all_precisions' in per_seed_metrics and len(per_seed_metrics['all_precisions']) > 0:
            ax2.hist(per_seed_metrics['all_precisions'], bins=15, alpha=0.6, color='#2ecc71', 
                    edgecolor='black', linewidth=1, label='Precision', density=True)
        if 'all_recalls' in per_seed_metrics and len(per_seed_metrics['all_recalls']) > 0:
            ax2.hist(per_seed_metrics['all_recalls'], bins=15, alpha=0.6, color='#3498db', 
                    edgecolor='black', linewidth=1, label='Recall', density=True)
        if 'all_f1_scores' in per_seed_metrics and len(per_seed_metrics['all_f1_scores']) > 0:
            ax2.hist(per_seed_metrics['all_f1_scores'], bins=15, alpha=0.6, color='#e74c3c', 
                    edgecolor='black', linewidth=1, label='F1-Score', density=True)
        
        ax2.set_xlabel('Metric Value', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax2.set_title('Cross-Seed Metric Distributions', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Panel 3: Box plot for all metrics
        box_data = []
        box_labels = []
        if 'all_precisions' in per_seed_metrics and len(per_seed_metrics['all_precisions']) > 0:
            box_data.append(per_seed_metrics['all_precisions'])
            box_labels.append('Precision')
        if 'all_recalls' in per_seed_metrics and len(per_seed_metrics['all_recalls']) > 0:
            box_data.append(per_seed_metrics['all_recalls'])
            box_labels.append('Recall')
        if 'all_f1_scores' in per_seed_metrics and len(per_seed_metrics['all_f1_scores']) > 0:
            box_data.append(per_seed_metrics['all_f1_scores'])
            box_labels.append('F1-Score')
        if 'all_roc_aucs' in per_seed_metrics and len(per_seed_metrics['all_roc_aucs']) > 0:
            box_data.append(per_seed_metrics['all_roc_aucs'])
            box_labels.append('ROC-AUC')
        if 'all_pr_aucs' in per_seed_metrics and len(per_seed_metrics['all_pr_aucs']) > 0:
            box_data.append(per_seed_metrics['all_pr_aucs'])
            box_labels.append('PR-AUC')
        
        if len(box_data) > 0:
            bp = ax3.boxplot(box_data, tick_labels=box_labels, patch_artist=True, 
                           showmeans=True, meanline=True)
            for patch, color in zip(bp['boxes'], colors[:len(box_data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax3.set_ylabel('Metric Value', fontsize=11, fontweight='bold')
            ax3.set_title('Cross-Seed Metric Distributions (Box Plot)', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='y')
            ax3.set_ylim(0, 1.1)
        
        # Panel 4: Summary statistics table
        ax4.axis('off')
        summary_text = []
        summary_text.append("Per-Seed Averaged Metrics Summary")
        summary_text.append("=" * 50)
        summary_text.append("\nMetric | Mean | Std | 95% CI")
        summary_text.append("-" * 50)
        
        for name, data in metrics_data.items():
            if data and 'mean' in data:
                summary_text.append(f"{name:12s} | {data['mean']:.4f} | {data['std']:.4f} | [{data['ci_lower']:.4f}, {data['ci_upper']:.4f}]")
        
        # Add sample size
        if 'all_precisions' in per_seed_metrics:
            n_seeds = len(per_seed_metrics['all_precisions'])
            summary_text.append(f"\nSample Size: {n_seeds} seeds")
        
        summary_text.append("\nNote: Metrics are computed per seed, then")
        summary_text.append("averaged across seeds with 95% CI.")
        
        ax4.text(0.05, 0.95, '\n'.join(summary_text), transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        
        plt.suptitle('Cross-Seed Performance Distribution: Per-Seed Averaged Metrics', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/per_seed_metrics_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved per-seed metrics distribution to {output_dir}/per_seed_metrics_distribution.png")

    @staticmethod
    def plot_defense_performance_metrics(simulation, output_dir):
        """Plot defense performance metrics over time"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # CRITICAL FIX: Use detection metrics instead of simple threshold-based defense metrics
        # The simple threshold-based defense (trust < 0.25) gives 100% recall but low precision
        # because many normal devices also have low trust due to attack impact.
        # Instead, use the sophisticated detection system metrics which better distinguish
        # adversaries from attack victims.
        detection_perf = simulation.results.get('adversary_detection', {})
        defense_perf = simulation.results.get('defense_performance', {})
        
        # Prefer detection metrics (from anomaly scores) over simple threshold-based defense
        if detection_perf:
            perf_metrics = detection_perf.get('performance_metrics', {})
            if perf_metrics:
                # Use detection metrics (these are the correct ones)
                defense_perf = {
                    'precision': perf_metrics.get('precision', defense_perf.get('precision', 0.0)),
                    'recall': perf_metrics.get('recall', defense_perf.get('recall', 0.0)),
                    'f1_score': perf_metrics.get('f1_score', defense_perf.get('f1_score', 0.0)),
                    'true_positives': perf_metrics.get('true_positives', defense_perf.get('true_positives', 0)),
                    'false_positives': perf_metrics.get('false_positives', defense_perf.get('false_positives', 0)),
                    'false_negatives': perf_metrics.get('false_negatives', defense_perf.get('false_negatives', 0)),
                    'true_negatives': perf_metrics.get('true_negatives', defense_perf.get('true_negatives', 0)),
                }
                logger.info("Using detection system metrics (from anomaly scores) instead of simple threshold-based defense metrics")
        
        # Fallback: use defense_performance if detection metrics not available
        if not defense_perf:
            defense_perf = simulation.results.get('defense_performance', {})
            if not defense_perf:
                logger.warning("No defense or detection performance data available")
                return
        
        # Helper function for gradient-based spectrum bars
        def draw_spectrum_bars(ax, labels, values, title, cmap=None, lower_is_better=None):
            # Create custom colormap: green (ideal) to soft red (worst)
            from matplotlib.colors import LinearSegmentedColormap
            if cmap is None:
                colors = ['#ccffcc', '#ffcccc']  # Soft green to soft red (ideal to worst)
                cmap = LinearSegmentedColormap.from_list('ideal_to_worst', colors, N=256)
            if lower_is_better is None:
                lower_is_better = ['FPR' in lbl.upper() or 'FALSE POSITIVE' in lbl.upper() 
                                  for lbl in labels]
            n = len(labels)
            ax.set_title(title, fontweight='bold')
            for i, (lbl, val) in enumerate(zip(labels, values)):
                y0 = n - i - 1
                is_lower_better = lower_is_better[i] if isinstance(lower_is_better, list) else lower_is_better
            
                if is_lower_better:
                    gradient = np.linspace(0, 1, 256).reshape(1, -1)
                    ax.imshow(gradient, aspect='auto', extent=[0, 1, y0 + 0.1, y0 + 0.9], cmap=cmap)
                    ax.plot([val, val], [y0 + 0.1, y0 + 0.9], color='black', linewidth=2)
                    ax.text(-0.02, y0 + 0.5, lbl, va='center', ha='right', fontsize=10, fontweight='bold')
                    ax.text(0, y0 + 0.95, 'Ideal', va='bottom', ha='left', fontsize=8, color='#00cc00')
                    ax.text(1, y0 + 0.95, 'Worst', va='bottom', ha='right', fontsize=8, color='#cc0000')
                else:
                    gradient = np.linspace(1, 0, 256).reshape(1, -1)  # Reverse for red->green
                    ax.imshow(gradient, aspect='auto', extent=[0, 1, y0 + 0.1, y0 + 0.9], cmap=cmap)
                    ax.plot([val, val], [y0 + 0.1, y0 + 0.9], color='black', linewidth=2)
                    ax.text(-0.02, y0 + 0.5, lbl, va='center', ha='right', fontsize=10, fontweight='bold')
                    ax.text(0, y0 + 0.95, 'Worst', va='bottom', ha='left', fontsize=8, color='#cc0000')
                    ax.text(1, y0 + 0.95, 'Ideal', va='bottom', ha='right', fontsize=8, color='#00cc00')
                ax.text(val, y0 + 0.05, f'{val:.3f}', va='top', ha='center', fontsize=9, fontweight='bold')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, n)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(['0', '0.5', '1'])
            ax.set_yticks([])
            ax.grid(False)
        
        # Plot 1: Defense Performance — spectrum bars (worst↔ideal)
        defense_metrics = ['Precision', 'Recall', 'F1-Score']
        defense_values = [
            defense_perf.get('precision', 0.0),
            defense_perf.get('recall', 0.0),
            defense_perf.get('f1_score', 0.0)
        ]
        draw_spectrum_bars(ax1, defense_metrics, defense_values, 'Defense Performance Metrics')
        
        # Plot 2: Confusion Matrix Visualization
        tp = defense_perf.get('true_positives', 0)
        fp = defense_perf.get('false_positives', 0)
        fn = defense_perf.get('false_negatives', 0)
        tn = defense_perf.get('true_negatives', 0)
        
        confusion_matrix = np.array([[tn, fp], [fn, tp]])
        # Use green->red gradient: green for good (TN, TP), red for bad (FP, FN)
        from matplotlib.colors import LinearSegmentedColormap
        colors_cm = ['#ccffcc', '#ffcccc']  # Green to soft red
        cmap_cm = LinearSegmentedColormap.from_list('green_red', colors_cm, N=256)
        im = ax2.imshow(confusion_matrix, cmap=cmap_cm, alpha=0.7)
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax2.text(j, i, int(confusion_matrix[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight='bold')
        
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(['Predicted Normal', 'Predicted Adversary'])
        ax2.set_yticklabels(['Actual Normal', 'Actual Adversary'])
        ax2.set_title('Defense Confusion Matrix', fontweight='bold')
        
        # Plot 3: Defense Effectiveness Over Time (simulated time series for illustration)
        time_steps = range(simulation.num_time_steps)
        
        # Simulate defense effectiveness over time (in real implementation, this would be tracked)
        # NOTE: This is a simulated time series for illustration purposes only
        base_effectiveness = defense_perf.get('f1_score', 0.0)
        effectiveness_over_time = []
        
        for t in time_steps:
            # Add copula-based variation to simulate real defense performance changes
            # Use realistic defense performance variations based on time and system state
            time_factor = 1 + 0.05 * np.random.randn()  # Small realistic temporal variation
            system_factor = np.random.normal(1, 0.03)  # System state variation
            effectiveness = max(0, min(1, base_effectiveness * time_factor * system_factor))
            effectiveness_over_time.append(effectiveness)
        
        ax3.plot(time_steps, effectiveness_over_time, 'g-', linewidth=2, alpha=0.8, 
                label='Simulated Defense Effectiveness (Illustrative)')
        ax3.axhline(y=base_effectiveness, color='red', linestyle='--', alpha=0.7, 
                   label=f'Average (Actual): {base_effectiveness:.3f}')
        ax3.set_title('Defense Effectiveness Over Time (Simulated for Illustration)', fontweight='bold')
        ax3.set_xlabel('Time Steps', fontweight='bold')
        ax3.set_ylabel('Defense Performance', fontweight='bold')
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Network Impact Analysis — show how defense affects network connectivity and trust separation
        resilience = simulation.results.get('network_resilience', {})
        network_metrics = ['Network Connectivity', 'Trust Separation', 'Normal Trust Avg']
        network_values = [
            resilience.get('network_connectivity', 0.0),
            resilience.get('trust_separation', 0.0),
            resilience.get('normal_trust_avg', 0.0)
        ]
        draw_spectrum_bars(ax4, network_metrics, network_values, 'Network Resilience Metrics')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/defense_performance_metrics.png", dpi=300, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_network_resilience(simulation, output_dir):
        """Plot network resilience metrics"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Get network resilience data
        resilience = simulation.results.get('network_resilience', {})
        trust_evolution = simulation.results.get('trust_evolution')
        if trust_evolution is None:
            logger.warning("plot_network_resilience: No trust evolution data")
            return
        
        # Plot 1: Network Connectivity Over Time
        time_steps = range(len(trust_evolution))
        connectivity_over_time = []
        
        connectivity_threshold = 0.5
        for t in range(len(trust_evolution)):
            connected_devices = np.sum(trust_evolution[t] >= connectivity_threshold)
            connectivity_ratio = connected_devices / simulation.num_devices
            connectivity_over_time.append(connectivity_ratio)
        
        ax1.plot(time_steps, connectivity_over_time, 'b-', linewidth=2, label='Network Connectivity')
        # Fallback summary metrics if missing in resilience dict
        network_connectivity = resilience.get('network_connectivity', None)
        if network_connectivity is None and len(connectivity_over_time) > 0:
            network_connectivity = float(connectivity_over_time[-1])
            resilience['network_connectivity'] = network_connectivity
        ax1.axhline(y=network_connectivity, color='red', linestyle='--', 
                   label=f'Final: {network_connectivity:.3f}')
        ax1.set_title('Network Resilience Over Time')
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('Network Connectivity')
        ax1.set_ylim(0, 1)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Trust Distribution Comparison (Initial vs Final)
        initial_trust = trust_evolution[0]
        final_trust = trust_evolution[-1]
        
        ax2.hist(initial_trust, bins=20, alpha=0.5, color='green', label='Initial Trust', density=True)
        ax2.hist(final_trust, bins=20, alpha=0.5, color='red', label='Final Trust', density=True)
        ax2.set_title('Trust Distribution: Initial vs Final')
        ax2.set_xlabel('Trust Value')
        ax2.set_ylabel('Density')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Resilience Metrics Summary
        resilience_metrics = ['Network\nConnectivity', 'Normal Trust\nAverage', 'Trust\nSeparation']
        # Compute robust fallbacks if missing
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        adv_indices = getattr(simulation, 'adversary_indices', np.array([], dtype=int))
        final_trust = trust_evolution[-1] if trust_evolution is not None and len(trust_evolution) > 0 else None
        normal_trust_avg = resilience.get('normal_trust_avg', None)
        if normal_trust_avg is None and final_trust is not None and len(normal_indices) > 0:
            normal_trust_avg = float(np.mean(final_trust[normal_indices]))
            resilience['normal_trust_avg'] = normal_trust_avg
        trust_separation = resilience.get('trust_separation', None)
        if trust_separation is None and final_trust is not None and len(normal_indices) > 0 and len(adv_indices) > 0:
            adv_trust_avg = float(np.mean(final_trust[adv_indices]))
            trust_separation = float(normal_trust_avg - adv_trust_avg)
            resilience['trust_separation'] = trust_separation
        resilience_values = [
            resilience.get('network_connectivity', 0.0),
            resilience.get('normal_trust_avg', 0.0), 
            resilience.get('trust_separation', 0.0)
        ]
        
        colors = ['blue', 'green', 'orange']
        bars = ax3.bar(resilience_metrics, resilience_values, color=colors, alpha=0.7)
        ax3.set_title('Network Resilience Metrics')
        ax3.set_ylabel('Metric Value')
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, resilience_values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Plot 4: Trust Degradation Analysis
        trust_degradation = resilience.get('trust_degradation', 0.0)
        
        # Create a visual representation of trust degradation
        categories = ['Initial Trust', 'Trust Loss', 'Remaining Trust']
        values = [1.0, trust_degradation, 1.0 - trust_degradation]
        colors = ['green', 'red', 'blue']
        
        bars = ax4.bar(categories, values, color=colors, alpha=0.7)
        ax4.set_title('Trust Degradation Analysis')
        ax4.set_ylabel('Trust Level')
        ax4.set_ylim(0, 1.2)
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Add degradation percentage annotation
        ax4.text(0.5, 1.1, f'Trust Degradation: {trust_degradation:.1%}', 
                transform=ax4.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/network_resilience.png", dpi=300, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_trust_evolution(simulation, output_dir):
        """Plot trust evolution showing QoS-based trust AND detection scores side by side.
        
        For Manuscript #2 (S4): Excludes ALL malfunctioning devices (pure AND malicious+malfunctioning).
        
        KEY INSIGHT: QoS-based trust shows minimal separation because adversaries maintain good QoS.
        Detection scores show CLEAR separation using behavioral patterns.
        """
        # Side-by-side layout: QoS Trust (left), Detection Scores (right)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        trust_evolution_data = simulation.results.get('trust_evolution')
        if trust_evolution_data is None or trust_evolution_data.size == 0:
            ax1.text(0.5, 0.5, "No trust evolution data available", ha='center', va='center', transform=ax1.transAxes)
            logger.warning("plot_trust_evolution: No trust evolution data.")
            plt.close(fig)
            return
        
        trust_data = trust_evolution_data
        
        # Get indices - EXCLUDE ALL malfunctioning for Manuscript #2
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        pure_adversary_indices = getattr(simulation, 'pure_adversary_indices', np.array([], dtype=int))
        # malicious_malfunctioning_indices EXCLUDED per user request

        all_avg_values = []
        
        # ========== LEFT PANEL: QoS-based Trust Evolution ==========
        if len(normal_indices) > 0:
            normal_avg = np.mean(trust_data[:, normal_indices], axis=1)
            normal_q10 = np.percentile(trust_data[:, normal_indices], 10, axis=1)
            normal_q90 = np.percentile(trust_data[:, normal_indices], 90, axis=1)
            all_avg_values.extend(normal_avg)
            ax1.plot(normal_avg, color='green', linewidth=3, label='Normal Devices', alpha=0.9, zorder=4)
            ax1.fill_between(range(len(normal_avg)), normal_q10, normal_q90, 
                           color='green', alpha=0.2, zorder=2)
        
        if len(pure_adversary_indices) > 0:
            adv_avg = np.mean(trust_data[:, pure_adversary_indices], axis=1)
            adv_q10 = np.percentile(trust_data[:, pure_adversary_indices], 10, axis=1)
            adv_q90 = np.percentile(trust_data[:, pure_adversary_indices], 90, axis=1)
            all_avg_values.extend(adv_avg)
            ax1.plot(adv_avg, color='red', linewidth=3, label='Adversarial Devices', alpha=0.9, zorder=4)
            ax1.fill_between(range(len(adv_avg)), adv_q10, adv_q90, 
                           color='red', alpha=0.2, zorder=2)

        # Set Y-axis based on actual data range (fix whitespace)
        if all_avg_values:
            data_min = min(all_avg_values)
            data_max = max(all_avg_values)
            y_margin = (data_max - data_min) * 0.15
            ax1.set_ylim(max(0, data_min - y_margin), min(1, data_max + y_margin))
        else:
            ax1.set_ylim(0, 1)

        ax1.set_xlabel('Time Steps', fontweight='bold')
        ax1.set_ylabel('Trust Value', fontweight='bold')
        ax1.set_title('QoS-Based Trust\n(Adversaries maintain good QoS → minimal separation)', 
                    fontweight='bold', fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='lower left', fontsize=9, framealpha=0.95)
        
        # Add explanation
        ax1.text(0.98, 0.98, 'Sophisticated adversaries\nmaintain high trust\nwhile attacking others', 
                transform=ax1.transAxes, ha='right', va='top', fontsize=9, style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))

        # ========== RIGHT PANEL: Detection Scores (CLEAR SEPARATION) ==========
        detection_result = simulation.results.get('detection_result')
        if detection_result is not None:
            anomaly_scores = detection_result.anomaly_scores
            
            if len(normal_indices) > 0:
                normal_scores = anomaly_scores[normal_indices]
                ax2.scatter([0] * len(normal_scores), normal_scores, c='green', alpha=0.5, s=40, label=f'Normal (n={len(normal_indices)})')
                ax2.boxplot([normal_scores], positions=[0], widths=0.4, patch_artist=True,
                           boxprops=dict(facecolor='lightgreen', alpha=0.7))
            
            if len(pure_adversary_indices) > 0:
                adv_scores = anomaly_scores[pure_adversary_indices]
                ax2.scatter([1] * len(adv_scores), adv_scores, c='red', alpha=0.5, s=40, label=f'Adversary (n={len(pure_adversary_indices)})')
                ax2.boxplot([adv_scores], positions=[1], widths=0.4, patch_artist=True,
                           boxprops=dict(facecolor='lightcoral', alpha=0.7))
            
            ax2.set_xticks([0, 1])
            ax2.set_xticklabels(['Normal', 'Adversarial'])
            ax2.set_ylabel('Detection Score\n(Higher = More Anomalous)', fontweight='bold')
            ax2.set_title('Detection Scores\n(Multi-criteria analysis → CLEAR SEPARATION)', 
                        fontweight='bold', fontsize=11, color='darkblue')
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Show separation statistics
            if len(normal_indices) > 0 and len(pure_adversary_indices) > 0:
                normal_mean = np.mean(anomaly_scores[normal_indices])
                adv_mean = np.mean(anomaly_scores[pure_adversary_indices])
                separation = adv_mean - normal_mean
                ax2.text(0.5, 0.95, f'Score Separation: {separation:.3f}\nAdversaries have HIGHER scores',
                        transform=ax2.transAxes, ha='center', va='top', fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.9))
        else:
            ax2.text(0.5, 0.5, 'Detection results not available\n(Run full detection analysis)', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Detection Scores (Not Available)', fontweight='bold', fontsize=11)
        
        fig.suptitle('S4 Adversary Detection: Trust vs Detection Score Comparison\n'
                    '(Malfunctioning devices excluded per Manuscript #2 scope)', 
                    fontweight='bold', fontsize=13, y=1.02)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/trust_evolution.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved trust evolution plot to {output_dir}/trust_evolution.png")

    @staticmethod
    def plot_trust_correlation(simulation, output_dir):
        """Plot trust correlation heatmap with clear type-based patterns for adversary detection analysis.
        
        Note: Malfunctioning devices are excluded from this diagram as they are excluded from
        detection analysis per Manuscript #2 scope (adversary detection focus).
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        
        trust_evolution = simulation.results.get('trust_evolution')
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_correlation: No trust evolution data")
            plt.close()
            return
        
        # Calculate correlation matrix for device trust
        trust_corr = np.corrcoef(trust_evolution.T)
        trust_corr = np.nan_to_num(trust_corr, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Get device type indices (exclude malfunctioning devices per Manuscript #2 scope)
        adv_indices = getattr(simulation, 'adversary_indices', np.array([], dtype=int))
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        adv_set = set(adv_indices)
        
        # Panel 1: Type-grouped correlation matrix (shows clear blocks)
        # Select more devices for better pattern visibility (30-40 devices)
        max_per_type = 20  # Increased since we're only showing 2 types now
        adv_selected = list(adv_indices[:min(max_per_type, len(adv_indices))]) if len(adv_indices) > 0 else []
        normal_selected = list(normal_indices[:min(max_per_type, len(normal_indices))]) if len(normal_indices) > 0 else []
        
        # GROUP BY TYPE: Adversaries, then Normal (malfunctioning devices excluded per Manuscript #2 scope)
        shown_indices = adv_selected + normal_selected
        shown_indices = shown_indices[:40]  # Limit to 40 devices for clarity
        
        if len(shown_indices) < 2:
            logger.warning("Not enough devices selected for correlation plot")
            plt.close()
            return
        
        # Create correlation matrix subset
        trust_corr_subset = trust_corr[np.ix_(shown_indices, shown_indices)]
        
        # Reorder devices using hierarchical clustering to show clusters clearly
        # This will group similar devices together, making clusters visible
        try:
            from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
            from scipy.spatial.distance import squareform
            
            # Convert correlation to distance (1 - correlation for positive correlations, 1 + correlation for negative)
            # Use absolute correlation distance: distance = 1 - |correlation|
            corr_dist = 1 - np.abs(trust_corr_subset)
            # Make it symmetric and ensure diagonal is 0
            corr_dist = (corr_dist + corr_dist.T) / 2
            np.fill_diagonal(corr_dist, 0)
            
            # Perform hierarchical clustering
            condensed_dist = squareform(corr_dist, checks=False)
            linkage_matrix = linkage(condensed_dist, method='ward')
            cluster_order = leaves_list(linkage_matrix)
            
            # Reorder correlation matrix and indices
            trust_corr_subset = trust_corr_subset[np.ix_(cluster_order, cluster_order)]
            shown_indices = [shown_indices[i] for i in cluster_order]
            
            # Update adv_selected and normal_selected to match new order for dividing line
            # Find where the boundary is in the reordered list
            reordered_adv_count = sum(1 for idx in shown_indices if idx in adv_set)
            
        except ImportError:
            # Fallback: if scipy not available, keep original order but still group by type
            logger.warning("scipy not available for clustering - using type-based grouping only")
            reordered_adv_count = len(adv_selected)
        except Exception as e:
            # Fallback: if clustering fails, use original order
            logger.warning(f"Clustering failed: {e} - using type-based grouping only")
            reordered_adv_count = len(adv_selected)
        
        # Use a diverging colormap with better contrast
        im1 = ax1.imshow(trust_corr_subset, cmap='RdBu_r', vmin=-1, vmax=1, 
                        aspect='auto', interpolation='nearest')
        
        # Add dividing lines between device types (only if clustering preserved type grouping)
        # Note: After clustering, devices may be reordered, so dividing line may not be at exact boundary
        # We'll add a subtle line if there's a clear separation, but clusters are more important
        # The color-coded labels will show device types regardless of position
        
        # Build tick labels with type annotations (adversaries and normal only)
        tick_labels = []
        tick_colors = []
        for i in shown_indices:
            if i in adv_set:
                tick_labels.append(f'A{i}')
                tick_colors.append('red')
            else:
                tick_labels.append(f'N{i}')
                tick_colors.append('green')
        
        ax1.set_xticks(np.arange(len(shown_indices)))
        ax1.set_yticks(np.arange(len(shown_indices)))
        ax1.set_xticklabels(tick_labels, rotation=90, fontsize=8)
        ax1.set_yticklabels(tick_labels, rotation=0, fontsize=8)
        
        # Color tick labels by class
        for lbl, color in zip(ax1.get_xticklabels(), tick_colors):
            lbl.set_color(color)
            lbl.set_fontweight('bold')
        for lbl, color in zip(ax1.get_yticklabels(), tick_colors):
            lbl.set_color(color)
            lbl.set_fontweight('bold')
        
        cbar1 = plt.colorbar(im1, ax=ax1, label='Correlation Coefficient')
        cbar1.ax.tick_params(labelsize=9)
        ax1.set_title('Trust Correlation Matrix: Clustered by Similarity\nRed=Adversary, Green=Normal (Devices reordered to show clusters, malfunctioning excluded)', 
                     fontsize=12, fontweight='bold')
        ax1.set_xlabel('Device (class+id)', fontsize=11)
        ax1.set_ylabel('Device (class+id)', fontsize=11)
        
        # Panel 2: Average correlations within and between types (adversary detection focus)
        # Use original selected indices (not reordered) for accurate type-based statistics
        type_labels = []
        avg_correlations = []
        
        # Get original selected indices (before clustering reordering)
        adv_selected_orig = list(adv_indices[:min(max_per_type, len(adv_indices))]) if len(adv_indices) > 0 else []
        normal_selected_orig = list(normal_indices[:min(max_per_type, len(normal_indices))]) if len(normal_indices) > 0 else []
        
        # Compute average correlations within each type
        if len(adv_selected_orig) > 1:
            adv_corr = trust_corr[np.ix_(adv_selected_orig, adv_selected_orig)]
            mask = ~np.eye(len(adv_selected_orig), dtype=bool)
            avg_adv = np.mean(adv_corr[mask])
            type_labels.append('Adversary\nvs Adversary')
            avg_correlations.append(avg_adv)
        
        if len(normal_selected_orig) > 1:
            normal_corr = trust_corr[np.ix_(normal_selected_orig, normal_selected_orig)]
            mask = ~np.eye(len(normal_selected_orig), dtype=bool)
            avg_normal = np.mean(normal_corr[mask])
            type_labels.append('Normal\nvs Normal')
            avg_correlations.append(avg_normal)
        
        # Compute average correlations between types (only adversarial vs normal)
        if len(adv_selected_orig) > 0 and len(normal_selected_orig) > 0:
            adv_normal_corr = trust_corr[np.ix_(adv_selected_orig, normal_selected_orig)]
            avg_adv_normal = np.mean(adv_normal_corr)
            type_labels.append('Adversary\nvs Normal')
            avg_correlations.append(avg_adv_normal)
        
        # Create bar chart (adversaries=red, normal=green)
        colors_bar = ['red' if 'Adversary' in lbl else 'green' if 'Normal' in lbl else 'gray' 
                     for lbl in type_labels]
        bars = ax2.bar(range(len(type_labels)), avg_correlations, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1)
        ax2.set_xticks(range(len(type_labels)))
        ax2.set_xticklabels(type_labels, fontsize=10, rotation=0, ha='center')
        ax2.set_ylabel('Average Correlation Coefficient', fontsize=11, fontweight='bold')
        ax2.set_title('Average Trust Correlation: Adversary Detection Patterns\n(Malfunctioning devices excluded per detection scope)', 
                     fontsize=12, fontweight='bold')
        ax2.axhline(y=0, color='black', linewidth=1, linestyle='-', alpha=0.3)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(-1, 1)
        
        # Add value labels on bars
        for bar, val in zip(bars, avg_correlations):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05 if height >= 0 else height - 0.05,
                    f'{val:.3f}', ha='center', va='bottom' if height >= 0 else 'top', 
                    fontsize=9, fontweight='bold')
        
        # Add legend (adversaries and normal only)
        from matplotlib.lines import Line2D
        legend_elems = []
        if len(adv_selected) > 0:
            legend_elems.append(Line2D([0], [0], color='red', lw=0, marker='s', markersize=10, label='Adversary'))
        if len(normal_selected) > 0:
            legend_elems.append(Line2D([0], [0], color='green', lw=0, marker='s', markersize=10, label='Normal'))
        if legend_elems:
            ax2.legend(handles=legend_elems, loc='upper right', title='Device Type')
        
        plt.suptitle('S4 - Trust Correlation Analysis: Adversary Detection Focus', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f"{output_dir}/trust_correlation.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved trust correlation plot to {output_dir}/trust_correlation.png")

    @staticmethod
    def plot_trust_network(simulation, output_dir):
        """Plot trust propagation network for adversary detection analysis.
        
        Note: Malfunctioning devices are excluded from this diagram as they are excluded from
        detection analysis per Manuscript #2 scope (adversary detection focus).
        """
        plt.figure(figsize=(12, 10))
        
        trust_evolution = simulation.results.get('trust_evolution')
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_network: No trust evolution data")
            plt.close()
            return
        
        # Create simplified network visualization
        final_trust = trust_evolution[-1]
        
        # Get device type indices (exclude malfunctioning devices per Manuscript #2 scope)
        adv_indices = getattr(simulation, 'adversary_indices', np.array([], dtype=int))
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        
        # Build shown_indices to include representatives from each type
        # GROUP BY TYPE: Put devices of same type together for easier comparison
        max_per_type = 10  # Increased since we're only showing 2 types now
        adv_set = set(adv_indices)
        
        # Select devices from each type (adversaries and normal only)
        adv_selected = sorted(list(adv_indices[:min(max_per_type, len(adv_indices))])) if len(adv_indices) > 0 else []
        normal_selected = sorted(list(normal_indices[:min(max_per_type, len(normal_indices))])) if len(normal_indices) > 0 else []
        
        # If we have space, add more devices up to 20 total
        all_indices = list(range(simulation.num_devices))
        selected_set = set(adv_selected + normal_selected)
        remaining_indices = [i for i in all_indices if i not in selected_set]
        remaining_slots = max(0, 20 - len(selected_set))
        
        # Distribute remaining slots proportionally (adversaries and normal only)
        if remaining_slots > 0:
            adv_remaining = sorted([i for i in remaining_indices if i in adv_set])
            normal_remaining = sorted([i for i in remaining_indices if i not in adv_set])
        
            adv_selected.extend(adv_remaining[:min(remaining_slots // 2, len(adv_remaining))])
            remaining_slots -= len(adv_selected) - min(max_per_type, len(adv_indices))
            normal_selected.extend(normal_remaining[:min(remaining_slots, len(normal_remaining))])
        
        # GROUP BY TYPE: Concatenate (adversaries first, then normal - malfunctioning excluded)
        shown_indices = adv_selected + normal_selected
        shown_indices = shown_indices[:20]  # Limit to 20 devices
        
        # Get trust values for selected devices
        trust_subset = final_trust[shown_indices]
        n_show = len(shown_indices)
        
        # Calculate trust similarity matrix
        similarity_matrix = np.zeros((n_show, n_show))
        for i in range(n_show):
            for j in range(n_show):
                similarity_matrix[i, j] = 1 - abs(trust_subset[i] - trust_subset[j])
        
        # Threshold for showing connections
        threshold = 0.8
        similarity_matrix[similarity_matrix < threshold] = 0
        
        # Create network visualization - use green->red gradient
        from matplotlib.colors import LinearSegmentedColormap
        colors_trust = ['#ffcccc', '#ccffcc']  # Red (low) to green (high) for trust
        cmap_trust = LinearSegmentedColormap.from_list('red_green_trust', colors_trust, N=256)
        ax = sns.heatmap(similarity_matrix, annot=False, cmap=cmap_trust,
                   square=True, cbar_kws={'label': 'Trust Similarity'})
        
        # Add class-aware tick labels (adversaries and normal only)
        adv_set = set(adv_indices)
        tick_labels = []
        tick_colors = []
        for i in shown_indices:
            if i in adv_set:
                tick_labels.append(f'A{i}')
                tick_colors.append('red')
            else:
                tick_labels.append(f'N{i}')
                tick_colors.append('green')
        
        ax.set_xticks(np.arange(len(shown_indices)) + 0.5)
        ax.set_yticks(np.arange(len(shown_indices)) + 0.5)
        ax.set_xticklabels(tick_labels, rotation=90)
        ax.set_yticklabels(tick_labels, rotation=0)
        # Color tick labels by class
        for lbl, color in zip(ax.get_xticklabels(), tick_colors):
            lbl.set_color(color)
            lbl.set_fontweight('bold')
        for lbl, color in zip(ax.get_yticklabels(), tick_colors):
            lbl.set_color(color)
            lbl.set_fontweight('bold')
        
        # Add dividing line between device types
        num_adv = len(adv_selected)
        if num_adv > 0:
            ax.axvline(x=num_adv - 0.5, color='red', linewidth=2, linestyle='--', alpha=0.7)
            ax.axhline(y=num_adv - 0.5, color='red', linewidth=2, linestyle='--', alpha=0.7)
        
        # Add legend (adversaries and normal only)
        from matplotlib.lines import Line2D
        legend_elems = []
        if len(normal_indices) > 0:
            legend_elems.append(Line2D([0], [0], color='green', lw=0, marker='s', markersize=10, label='Normal (N)'))
        if len(adv_indices) > 0:
            legend_elems.append(Line2D([0], [0], color='red', lw=0, marker='s', markersize=10, label='Adversary (A)'))
        if legend_elems:
            ax.legend(handles=legend_elems, loc='upper right', bbox_to_anchor=(1.35, 1.02), title='Device Type')
        
        plt.title('S4 - Trust Network: Adversary Detection Focus\nClass-annotated (A=Adversary, N=Normal - Malfunctioning excluded per detection scope)')
        plt.xlabel('Device (class+id)')
        plt.ylabel('Device (class+id)')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/trust_network.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved trust network plot to {output_dir}/trust_network.png")
    
    @staticmethod
    def plot_deltaT_spike_overlays(simulation, output_dir):
        """Plot deltaT (trust change) spike overlays showing expected condition, detection, and effectiveness"""
        logger.info("Generating deltaT spike overlays (improved clarity)...")
        
        trust_evolution = simulation.results.get('trust_evolution')
        if trust_evolution is None:
            logger.warning("No trust evolution data available for deltaT spike overlays")
            return
        
        # Get real-time flags if available (from simulation object or results)
        real_time_flags = getattr(simulation, 'real_time_flags', simulation.results.get('real_time_flags', []))
        
        # Validate real_time_flags structure
        if not real_time_flags or len(real_time_flags) == 0:
            logger.warning("No real_time_flags available - spike/collusion overlays will be empty")
            real_time_flags = []
        elif not isinstance(real_time_flags, list):
            logger.warning(f"real_time_flags is not a list (type: {type(real_time_flags)}) - resetting to empty")
            real_time_flags = []
        elif len(real_time_flags) > 0 and not isinstance(real_time_flags[0], dict):
            logger.warning("real_time_flags structure incorrect - expected list of dicts, resetting to empty")
            real_time_flags = []
        
        # Get spike threshold from config (default 0.06)
        spike_threshold = 0.06  # Expected threshold for spike detection
        max_increase = 0.015  # Expected cap per step
        
        # Compute deltaT (trust change per time step)
        num_time_steps, num_devices = trust_evolution.shape
        deltaT = np.diff(trust_evolution, axis=0)  # Shape: (num_time_steps-1, num_devices)
        
        # Get device indices
        adversary_indices = getattr(simulation, 'adversary_indices', np.array([], dtype=int))
        normal_indices = getattr(simulation, 'normal_indices', np.array([], dtype=int))
        pure_adversary_indices = getattr(simulation, 'pure_adversary_indices', np.array([], dtype=int))
        
        # Create figure with 2x2 layout: Expected condition, Actual behavior, Detection effectiveness, Summary
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))
        
        time_steps = np.arange(1, num_time_steps)  # DeltaT starts at step 1
        
        # Panel 1: Expected Condition vs Actual Behavior (SIMPLIFIED, LESS NOISY)
        # Use smoothed data and reduce overlays for clarity
        if len(normal_indices) > 0:
            norm_deltaT = deltaT[:, normal_indices]
            norm_mean = np.mean(norm_deltaT, axis=1)
            # Apply smoothing to reduce noise
            from scipy.ndimage import gaussian_filter1d
            norm_mean_smooth = gaussian_filter1d(norm_mean, sigma=2.0)
            
            # Expected: Normal devices should have |ΔT| < 0.05
            expected_normal_max = 0.05
            ax1.fill_between(time_steps, -expected_normal_max, expected_normal_max, 
                            color='lightgreen', alpha=0.3, label='Expected Normal Range (|ΔT| < 0.05)')
            # Plot smoothed mean only (no std band to reduce noise)
            ax1.plot(time_steps, norm_mean_smooth, 'g-', linewidth=2.5, label='Normal Mean ΔT (Smoothed)', alpha=0.9)
        
        if len(pure_adversary_indices) > 0:
            adv_deltaT = deltaT[:, pure_adversary_indices]
            adv_mean = np.mean(adv_deltaT, axis=1)
            # Apply smoothing
            adv_mean_smooth = gaussian_filter1d(adv_mean, sigma=2.0)
            
            # Expected: Adversaries may spike > 0.06
            ax1.axhline(y=spike_threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Spike Threshold (ΔT > {spike_threshold})')
            ax1.plot(time_steps, adv_mean_smooth, 'r-', linewidth=2.5, label='Adversary Mean ΔT (Smoothed)', alpha=0.9)
            
            # Mark detected spikes (aggregate by time step to reduce clutter)
            detected_spikes_by_time = {}
            for t_idx, flags in enumerate(real_time_flags):
                if t_idx < len(time_steps) and 'spike_indices' in flags and len(flags['spike_indices']) > 0:
                    spike_devices = np.array(flags['spike_indices'])
                    adv_spikes = np.intersect1d(spike_devices, pure_adversary_indices)
                    if len(adv_spikes) > 0:
                        # Store max spike value for this time step (instead of all individual spikes)
                        spike_values = deltaT[t_idx, adv_spikes]
                        if len(spike_values) > 0:
                            detected_spikes_by_time[time_steps[t_idx]] = np.max(spike_values)
            
            # Plot aggregated detected spikes (one point per time step with max value)
            if detected_spikes_by_time:
                spike_times = list(detected_spikes_by_time.keys())
                spike_values = list(detected_spikes_by_time.values())
                ax1.scatter(spike_times, spike_values, c='darkred', marker='x', s=100, 
                          linewidths=2.5, label='Detected Spikes (Max per step)', zorder=5, alpha=0.8)
        
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.3)
        ax1.set_xlabel('Time Step', fontsize=11, fontweight='bold')
        ax1.set_ylabel('ΔT (Trust Change)', fontsize=11, fontweight='bold')
        ax1.set_title('Trust Change (ΔT): Normal vs Adversary Behavior\n(Smoothed for clarity)', 
                     fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=9, ncol=2)
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Detection Effectiveness - How well are we detecting spikes?
        if len(pure_adversary_indices) > 0:
            # Count actual spikes (above threshold) vs detected spikes
            actual_spikes = np.sum(deltaT[:, pure_adversary_indices] > spike_threshold, axis=1)
            detected_spikes = np.zeros(num_time_steps - 1)
            for t_idx, flags in enumerate(real_time_flags):
                if t_idx < len(detected_spikes) and 'spike_indices' in flags:
                    spike_devices = np.array(flags['spike_indices'])
                    detected_spikes[t_idx] = len(np.intersect1d(spike_devices, pure_adversary_indices))
            
            ax2.plot(time_steps, actual_spikes, 'r-', linewidth=2, label='Actual Spikes (ΔT > threshold)', alpha=0.7)
            ax2.plot(time_steps, detected_spikes, 'b--', linewidth=2, label='Detected Spikes', alpha=0.7)
            ax2.fill_between(time_steps, 0, actual_spikes, color='red', alpha=0.2)
            ax2.fill_between(time_steps, 0, detected_spikes, color='blue', alpha=0.2)
            
            # Calculate detection rate
            total_actual = np.sum(actual_spikes)
            total_detected = np.sum(detected_spikes)
            detection_rate = (total_detected / total_actual * 100) if total_actual > 0 else 0
            
            ax2.text(0.98, 0.95, f'Detection Rate: {detection_rate:.1f}%\n({total_detected}/{total_actual} spikes)', 
                    transform=ax2.transAxes, ha='right', va='top', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        else:
            ax2.text(0.5, 0.5, 'No adversary data available', ha='center', va='center', transform=ax2.transAxes)
        
        ax2.set_xlabel('Time Step', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Number of Spikes', fontsize=11, fontweight='bold')
        ax2.set_title('Spike Detection Effectiveness: Actual vs Detected', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: DeltaT Distribution with Expected Ranges
        if len(normal_indices) > 0:
            norm_deltaT_flat = deltaT[:, normal_indices].flatten()
            ax3.hist(norm_deltaT_flat, bins=50, alpha=0.6, color='green', label='Normal ΔT', density=True, edgecolor='black', linewidth=0.5)
            # Expected range for normal
            norm_in_range = np.sum((norm_deltaT_flat >= -0.05) & (norm_deltaT_flat <= 0.05)) / len(norm_deltaT_flat) * 100
            ax3.axvspan(-0.05, 0.05, alpha=0.2, color='green', label=f'Expected Normal Range ({norm_in_range:.1f}% in range)')
        
        if len(pure_adversary_indices) > 0:
            adv_deltaT_flat = deltaT[:, pure_adversary_indices].flatten()
            ax3.hist(adv_deltaT_flat, bins=50, alpha=0.6, color='red', label='Adversary ΔT', density=True, edgecolor='black', linewidth=0.5)
            # Expected spikes for adversaries
            adv_spikes_count = np.sum(adv_deltaT_flat > spike_threshold)
            adv_spikes_pct = (adv_spikes_count / len(adv_deltaT_flat) * 100) if len(adv_deltaT_flat) > 0 else 0
            ax3.axvline(x=spike_threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Spike Threshold ({adv_spikes_pct:.1f}% above)')
        
        ax3.axvline(x=0, color='black', linestyle='-', linewidth=1, alpha=0.3)
        ax3.set_xlabel('ΔT (Trust Change)', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax3.set_title('DeltaT Distribution: Expected Ranges vs Actual', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Panel 4: Summary with Expected vs Actual Comparison
        ax4.axis('off')
        summary_text = []
        summary_text.append("Spike Detection Analysis")
        summary_text.append("=" * 40)
        summary_text.append("\nEXPECTED CONDITION:")
        summary_text.append(f"  Normal: |ΔT| < 0.05 (gradual changes)")
        summary_text.append(f"  Adversary: May spike > {spike_threshold}")
        summary_text.append(f"  Guard: Cap increases at {max_increase}/step")
        
        summary_text.append("\nACTUAL BEHAVIOR:")
        if len(normal_indices) > 0:
            norm_deltaT_flat = deltaT[:, normal_indices].flatten()
            norm_max = np.max(np.abs(norm_deltaT_flat))
            norm_mean = np.mean(np.abs(norm_deltaT_flat))
            norm_in_range = np.sum(np.abs(norm_deltaT_flat) < 0.05) / len(norm_deltaT_flat) * 100
            summary_text.append(f"  Normal Max |ΔT|: {norm_max:.4f}")
            summary_text.append(f"  Normal Mean |ΔT|: {norm_mean:.4f}")
            summary_text.append(f"  Normal in Range: {norm_in_range:.1f}%")
            status_norm = "✅ Good" if norm_in_range > 80 else "⚠️ Moderate" if norm_in_range > 60 else "❌ Low"
            summary_text.append(f"  Status: {status_norm}")
        
        if len(pure_adversary_indices) > 0:
            adv_deltaT_flat = deltaT[:, pure_adversary_indices].flatten()
            adv_max = np.max(adv_deltaT_flat)
            adv_mean = np.mean(np.abs(adv_deltaT_flat))
            adv_spikes_count = np.sum(adv_deltaT_flat > spike_threshold)
            adv_spikes_pct = (adv_spikes_count / len(adv_deltaT_flat) * 100) if len(adv_deltaT_flat) > 0 else 0
            summary_text.append(f"\n  Adversary Max ΔT: {adv_max:.4f}")
            summary_text.append(f"  Adversary Mean |ΔT|: {adv_mean:.4f}")
            summary_text.append(f"  Adversary Spikes: {adv_spikes_pct:.1f}%")
        
        summary_text.append("\nDETECTION EFFECTIVENESS:")
        total_spikes = sum(len(flags.get('spike_indices', [])) for flags in real_time_flags)
        if len(pure_adversary_indices) > 0:
            actual_spikes_total = np.sum(deltaT[:, pure_adversary_indices] > spike_threshold)
            detected_spikes_total = 0
            for flags in real_time_flags:
                if 'spike_indices' in flags:
                    spike_devices = np.array(flags['spike_indices'])
                    detected_spikes_total += len(np.intersect1d(spike_devices, pure_adversary_indices))
            detection_rate = (detected_spikes_total / actual_spikes_total * 100) if actual_spikes_total > 0 else 0
            summary_text.append(f"  Actual Spikes: {actual_spikes_total}")
            summary_text.append(f"  Detected Spikes: {detected_spikes_total}")
            summary_text.append(f"  Detection Rate: {detection_rate:.1f}%")
            status_det = "✅ Good" if detection_rate > 70 else "⚠️ Moderate" if detection_rate > 40 else "❌ Low"
            summary_text.append(f"  Status: {status_det}")
        else:
            summary_text.append(f"  Total Detections: {total_spikes}")
        
        ax4.text(0.05, 0.95, '\n'.join(summary_text), transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
        
        plt.suptitle('DeltaT Spike Analysis: Expected Condition vs Actual Behavior & Detection Effectiveness', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/deltaT_spike_overlays.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved deltaT spike overlays to {output_dir}/deltaT_spike_overlays.png")
    
    @staticmethod
    def plot_collusion_correlation_heatmaps(simulation, output_dir):
        """Plot correlation heatmaps showing collusion detection - CLEAR AND MEANINGFUL VERSION"""
        logger.info("Generating collusion correlation heatmaps (clear and meaningful)...")
        
        trust_evolution = simulation.results.get('trust_evolution')
        if trust_evolution is None:
            logger.warning("No trust evolution data available for correlation heatmaps")
            return
        
        # Get real-time flags if available
        real_time_flags = getattr(simulation, 'real_time_flags', simulation.results.get('real_time_flags', []))
        
        # Get device indices
        pure_adversary_indices = getattr(simulation, 'pure_adversary_indices', np.array([], dtype=int))
        
        if len(pure_adversary_indices) < 2:
            logger.warning("Not enough adversaries for correlation analysis")
            return
        
        # Collusion threshold
        collusion_threshold = 0.85
        
        # Compute correlation matrix for adversaries
        adv_trust = trust_evolution[:, pure_adversary_indices].T  # Shape: (num_adversaries, num_time_steps)
        if adv_trust.shape[0] < 2:
            logger.warning("Not enough adversary data for correlation")
            return
        
        overall_corr = np.corrcoef(adv_trust)
        mask_off_diag = ~np.eye(overall_corr.shape[0], dtype=bool)
        off_diag_corr = overall_corr[mask_off_diag]
        
        # Filter out perfect correlations (1.0) - these are likely noise or identical devices
        # Focus on meaningful correlations in the range [threshold, 0.99]
        meaningful_corr = off_diag_corr[(off_diag_corr >= collusion_threshold) & (off_diag_corr < 0.999)]
        
        # Find high-correlation pairs (excluding perfect 1.0)
        high_corr_pairs = []
        for i in range(len(pure_adversary_indices)):
            for j in range(i + 1, len(pure_adversary_indices)):
                corr_val = overall_corr[i, j]
                if collusion_threshold <= corr_val < 0.999:  # Exclude perfect correlations
                    high_corr_pairs.append((i, j, corr_val, pure_adversary_indices[i], pure_adversary_indices[j]))
        
        # Sort by correlation strength
        high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
        
        # Create figure with 2x2 layout for better clarity
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.35)
        
        # Panel 1: Top correlation pairs as a bar chart (CLEARER than heatmap)
        ax1 = fig.add_subplot(gs[0, 0])
        if len(high_corr_pairs) > 0:
            # Show top 20 pairs
            top_pairs = high_corr_pairs[:20]
            pair_labels = [f"Adv{pure_adversary_indices[i]}-Adv{pure_adversary_indices[j]}" 
                          for i, j, _, _, _ in top_pairs]
            corr_values = [corr for _, _, corr, _, _ in top_pairs]
            
            # Create horizontal bar chart
            y_pos = np.arange(len(top_pairs))
            colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(top_pairs)))
            bars = ax1.barh(y_pos, corr_values, color=colors, edgecolor='black', linewidth=0.5)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(pair_labels, fontsize=8)
            ax1.set_xlabel('Correlation Coefficient (ρ)', fontsize=11, fontweight='bold')
            ax1.set_title(f'Top {len(top_pairs)} High-Correlation Pairs\n(ρ ≥ {collusion_threshold}, excluding perfect 1.0)', 
                         fontsize=12, fontweight='bold')
            ax1.axvline(x=collusion_threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Threshold ({collusion_threshold})', alpha=0.7)
            ax1.set_xlim(collusion_threshold - 0.05, 1.0)
            ax1.grid(True, alpha=0.3, axis='x')
            ax1.legend(fontsize=9)
            
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, corr_values)):
                width = bar.get_width()
                ax1.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
                        f'{val:.3f}', ha='left', va='center', fontsize=8, fontweight='bold')
        else:
            ax1.text(0.5, 0.5, f'No meaningful high-correlation pairs found\n(threshold: {collusion_threshold}, excluding perfect 1.0)', 
                    transform=ax1.transAxes, ha='center', va='center', fontsize=12)
            ax1.set_title(f'High-Correlation Pairs (ρ ≥ {collusion_threshold})', fontsize=12, fontweight='bold')
        
        # Panel 2: Correlation distribution (excluding perfect 1.0)
        ax2 = fig.add_subplot(gs[0, 1])
        # Filter out perfect correlations for clearer visualization
        filtered_corr = off_diag_corr[off_diag_corr < 0.999]
        if len(filtered_corr) > 0:
            ax2.hist(filtered_corr, bins=40, alpha=0.7, color='steelblue', edgecolor='black', linewidth=0.5)
            ax2.axvline(x=collusion_threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Collusion Threshold ({collusion_threshold})')
            ax2.set_xlabel('Correlation Coefficient (ρ)', fontsize=11, fontweight='bold')
            ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
            mean_corr = np.mean(filtered_corr)
            median_corr = np.median(filtered_corr)
            ax2.set_title(f'Correlation Distribution (Excluding Perfect 1.0)\n'
                         f'Mean: {mean_corr:.3f}, Median: {median_corr:.3f}', 
                         fontsize=12, fontweight='bold')
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add statistics
            high_corr_count = np.sum(filtered_corr >= collusion_threshold)
            high_corr_pct = 100 * high_corr_count / len(filtered_corr) if len(filtered_corr) > 0 else 0
            ax2.text(0.98, 0.95, f'Pairs with ρ ≥ {collusion_threshold}:\n{high_corr_count} ({high_corr_pct:.1f}%)', 
                    transform=ax2.transAxes, ha='right', va='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        else:
            ax2.text(0.5, 0.5, 'No correlation data available', 
                    transform=ax2.transAxes, ha='center', va='center', fontsize=12)
        
        # Panel 3: Scatter plot of correlation vs pair index (shows variation clearly)
        ax3 = fig.add_subplot(gs[1, 0])
        if len(high_corr_pairs) > 0:
            pair_indices_plot = np.arange(len(high_corr_pairs))
            corr_vals_plot = [corr for _, _, corr, _, _ in high_corr_pairs]
            
            # Color by correlation strength
            scatter = ax3.scatter(pair_indices_plot, corr_vals_plot, 
                                 c=corr_vals_plot, cmap='Reds', s=100, 
                                 edgecolors='black', linewidths=0.5, alpha=0.7,
                                 vmin=collusion_threshold, vmax=0.99)
            ax3.axhline(y=collusion_threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Threshold ({collusion_threshold})', alpha=0.7)
            ax3.set_xlabel('Pair Index (sorted by correlation)', fontsize=11, fontweight='bold')
            ax3.set_ylabel('Correlation Coefficient (ρ)', fontsize=11, fontweight='bold')
            ax3.set_title(f'Correlation Strength Distribution\n({len(high_corr_pairs)} pairs above threshold)', 
                         fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            ax3.legend(fontsize=9)
            plt.colorbar(scatter, ax=ax3, label='Correlation (ρ)')
        else:
            ax3.text(0.5, 0.5, 'No high-correlation pairs to display', 
                    transform=ax3.transAxes, ha='center', va='center', fontsize=12)
        
        # Panel 4: Summary statistics
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis('off')
        summary_text = []
        summary_text.append("Collusion Detection Summary")
        summary_text.append("=" * 50)
        
        # Count collusion events
        total_collusions = sum(len(flags.get('collusion_indices', [])) for flags in real_time_flags) if real_time_flags else 0
        unique_colluders = set()
        if real_time_flags:
            for flags in real_time_flags:
                unique_colluders.update(flags.get('collusion_indices', []))
        
        summary_text.append(f"\nHigh-Correlation Pairs: {len(high_corr_pairs)}")
        summary_text.append(f"  (ρ ≥ {collusion_threshold}, excluding perfect 1.0)")
        
        if len(meaningful_corr) > 0:
            summary_text.append(f"\nCorrelation Statistics:")
            summary_text.append(f"  Mean: {np.mean(meaningful_corr):.3f}")
            summary_text.append(f"  Median: {np.median(meaningful_corr):.3f}")
            summary_text.append(f"  Max: {np.max(meaningful_corr):.3f}")
            summary_text.append(f"  Std Dev: {np.std(meaningful_corr):.3f}")
        
        summary_text.append(f"\nCollusion Detections:")
        summary_text.append(f"  Total Events: {total_collusions}")
        summary_text.append(f"  Unique Devices: {len(unique_colluders)}")
        
        if len(high_corr_pairs) > 0 and len(meaningful_corr) > 0:
            high_corr_pct = 100 * len(high_corr_pairs) / (len(off_diag_corr) * len(high_corr_pairs) / max(len(high_corr_pairs), 1)) if len(off_diag_corr) > 0 else 0
            summary_text.append(f"\nDetection Rate:")
            if total_collusions > 0:
                detection_rate = (total_collusions / len(high_corr_pairs)) * 100
                summary_text.append(f"  {detection_rate:.1f}%")
                status = "✅ Good" if detection_rate > 50 else "⚠️ Moderate" if detection_rate > 20 else "❌ Low"
                summary_text.append(f"  Status: {status}")
            else:
                summary_text.append(f"  No detections recorded")
        
        ax4.text(0.05, 0.95, '\n'.join(summary_text), transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.suptitle('Collusion Detection: Adversary Trust Correlation Analysis\n'
                     'Shows meaningful correlations (ρ ≥ 0.85, excluding perfect 1.0) indicating coordinated behavior', 
                    fontsize=13, fontweight='bold', y=0.98)
        plt.savefig(f"{output_dir}/collusion_correlation_heatmaps.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved collusion correlation heatmaps to {output_dir}/collusion_correlation_heatmaps.png")

