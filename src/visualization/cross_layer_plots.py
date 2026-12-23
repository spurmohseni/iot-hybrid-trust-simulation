"""
Cross-layer feature visualization plots.
Classes for plotting cross-layer features and interdependence analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional
from utils.logging_config import get_logger

logger = get_logger('CrossLayerVisualization')


class CrossLayerFeaturePlotter:
    """Plot cross-layer features broken down by behavioral device type."""
    
    @staticmethod
    def plot_cross_layer_features(criteria_scores: Dict[str, np.ndarray],
                                  normal_indices: np.ndarray,
                                  malfunctioning_indices: np.ndarray,
                                  adversary_indices: np.ndarray,
                                  output_dir: str,
                                  exclude_malfunctioning: bool = False,
                                  manuscript_filter: str = None) -> None:
        """
        Visualize cross-layer features broken down by behavioral device type.
        
        Panels:
          - hv_divergence_level by behavioral type (boxplots)
          - hv_divergence_trend by behavioral type (boxplots)
          - hv_slope_mismatch by behavioral type (boxplots)
          - layer_weighted_isolation vs peer_isolation scatter by behavioral type
        
        Args:
            criteria_scores: Dictionary with criteria scores
            normal_indices: Normal device indices
            malfunctioning_indices: Malfunctioning device indices
            adversary_indices: Adversary device indices
            output_dir: Output directory
            exclude_malfunctioning: If True, exclude malfunctioning devices from plots (for Manuscript #2)
            manuscript_filter: Filter for manuscript-specific versions ('m1' excludes adversaries)
        """
        # Apply manuscript filter
        exclude_adversaries = (manuscript_filter == 'm1')
        if exclude_adversaries:
            logger.info("Manuscript filter 'm1': Excluding adversary devices from cross-layer features plot")
        
        # Prefer raw values for visualization, fall back to normalized
        hv_divergence_level = np.asarray(criteria_scores.get('hv_divergence_level_raw',
                                        criteria_scores.get('hv_divergence_level', [])))
        hv_divergence_trend = np.asarray(criteria_scores.get('hv_divergence_trend_raw',
                                        criteria_scores.get('hv_divergence_trend', [])))
        hv_slope_mismatch = np.asarray(criteria_scores.get('hv_slope_mismatch_raw',
                                      criteria_scores.get('hv_slope_mismatch', [])))
        layer_weighted_isolation = np.asarray(criteria_scores.get('layer_weighted_isolation_raw',
                                             criteria_scores.get('layer_weighted_isolation', [])))
        peer_isolation = np.asarray(criteria_scores.get('peer_isolation_raw',
                               criteria_scores.get('peer_isolation', []))) if 'peer_isolation' in criteria_scores or 'peer_isolation_raw' in criteria_scores else None
        
        # Validate arrays are not empty
        if len(hv_divergence_level) == 0:
            logger.warning("hv_divergence_level is empty, cannot plot cross-layer features")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No cross-layer feature data available.\nAll feature arrays are empty.',
                   ha='center', va='center', fontsize=12, wrap=True)
            ax.set_title('Cross-Layer Features', fontsize=14, fontweight='bold')
            plt.savefig(f"{output_dir}/cross_layer_features.png", dpi=300, bbox_inches='tight')
            plt.close()
            return
        
        logger.info(f"Cross-layer features: hv_divergence_level shape={hv_divergence_level.shape}, "
                   f"hv_divergence_trend shape={hv_divergence_trend.shape}, "
                   f"hv_slope_mismatch shape={hv_slope_mismatch.shape}")
        
        # Behavioral type colors
        type_colors = {
            'normal': '#22c55e',
            'malfunctioning': '#f59e0b',
            'adversary': '#ef4444'
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        ax1, ax2 = axes[0]
        ax3, ax4 = axes[1]
        
        # Helper function to get data by behavioral type
        def get_data_by_type(data_array, type_indices):
            if len(type_indices) == 0 or len(data_array) == 0:
                return np.array([])
            valid_indices = type_indices[type_indices < len(data_array)]
            if len(valid_indices) == 0:
                return np.array([])
            return data_array[valid_indices]
        
        # 1. HV Divergence Level by Behavioral Type
        data_by_type = []
        labels_by_type = []
        colors_by_type = []
        
        if len(normal_indices) > 0:
            normal_data = get_data_by_type(hv_divergence_level, normal_indices)
            if len(normal_data) > 0:
                data_by_type.append(normal_data)
                labels_by_type.append(f"Normal\n(n={len(normal_data)})")
                colors_by_type.append(type_colors['normal'])
        
        if len(malfunctioning_indices) > 0 and not exclude_malfunctioning:
            malf_data = get_data_by_type(hv_divergence_level, malfunctioning_indices)
            if len(malf_data) > 0:
                data_by_type.append(malf_data)
                labels_by_type.append(f"Malfunctioning\n(n={len(malf_data)})")
                colors_by_type.append(type_colors['malfunctioning'])
        
        if len(adversary_indices) > 0 and not exclude_adversaries:
            adv_data = get_data_by_type(hv_divergence_level, adversary_indices)
            if len(adv_data) > 0:
                data_by_type.append(adv_data)
                labels_by_type.append(f"Adversary\n(n={len(adv_data)})")
                colors_by_type.append(type_colors['adversary'])
        
        if data_by_type:
            bp = ax1.boxplot(data_by_type, tick_labels=labels_by_type, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_by_type):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax1.set_ylabel('HV Divergence Level', fontsize=11)
            ax1.set_title('HV Divergence Level by Behavioral Type', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.axhline(0.3, color='green', linestyle='--', alpha=0.5, label='Good threshold')
            ax1.axhline(0.6, color='red', linestyle='--', alpha=0.5, label='Suspicious threshold')
            ax1.legend()
        else:
            ax1.text(0.5, 0.5, 'No data available', ha='center', va='center')
            ax1.set_title('HV Divergence Level by Behavioral Type', fontsize=12, fontweight='bold')
        
        # 2. HV Divergence Trend by Behavioral Type
        data_by_type = []
        labels_by_type = []
        colors_by_type = []
        
        if len(normal_indices) > 0:
            normal_data = get_data_by_type(hv_divergence_trend, normal_indices)
            if len(normal_data) > 0:
                data_by_type.append(normal_data)
                labels_by_type.append(f"Normal\n(n={len(normal_data)})")
                colors_by_type.append(type_colors['normal'])
        
        if len(malfunctioning_indices) > 0 and not exclude_malfunctioning:
            malf_data = get_data_by_type(hv_divergence_trend, malfunctioning_indices)
            if len(malf_data) > 0:
                data_by_type.append(malf_data)
                labels_by_type.append(f"Malfunctioning\n(n={len(malf_data)})")
                colors_by_type.append(type_colors['malfunctioning'])
        
        if len(adversary_indices) > 0 and not exclude_adversaries:
            adv_data = get_data_by_type(hv_divergence_trend, adversary_indices)
            if len(adv_data) > 0:
                data_by_type.append(adv_data)
                labels_by_type.append(f"Adversary\n(n={len(adv_data)})")
                colors_by_type.append(type_colors['adversary'])
        
        if data_by_type:
            bp = ax2.boxplot(data_by_type, tick_labels=labels_by_type, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_by_type):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax2.set_ylabel('HV Divergence Trend (Total Change)', fontsize=11)
            ax2.set_title('HV Divergence Trend by Behavioral Type', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(0, color='black', linestyle='-', alpha=0.3)
            if data_by_type:
                all_trends = np.concatenate(data_by_type)
                trend_75th = np.percentile(all_trends, 75)
                ax2.axhline(trend_75th, color='red', linestyle='--', alpha=0.5,
                           label=f'75th percentile ({trend_75th:.2f})')
            ax2.legend()
        else:
            ax2.text(0.5, 0.5, 'No data available', ha='center', va='center')
            ax2.set_title('HV Divergence Trend by Behavioral Type', fontsize=12, fontweight='bold')
        
        # 3. HV Slope Mismatch by Behavioral Type
        data_by_type = []
        labels_by_type = []
        colors_by_type = []
        
        if len(normal_indices) > 0:
            normal_data = get_data_by_type(hv_slope_mismatch, normal_indices)
            if len(normal_data) > 0:
                data_by_type.append(normal_data)
                labels_by_type.append(f"Normal\n(n={len(normal_data)})")
                colors_by_type.append(type_colors['normal'])
        
        if len(malfunctioning_indices) > 0 and not exclude_malfunctioning:
            malf_data = get_data_by_type(hv_slope_mismatch, malfunctioning_indices)
            if len(malf_data) > 0:
                data_by_type.append(malf_data)
                labels_by_type.append(f"Malfunctioning\n(n={len(malf_data)})")
                colors_by_type.append(type_colors['malfunctioning'])
        
        if len(adversary_indices) > 0 and not exclude_adversaries:
            adv_data = get_data_by_type(hv_slope_mismatch, adversary_indices)
            if len(adv_data) > 0:
                data_by_type.append(adv_data)
                labels_by_type.append(f"Adversary\n(n={len(adv_data)})")
                colors_by_type.append(type_colors['adversary'])
        
        if data_by_type:
            bp = ax3.boxplot(data_by_type, tick_labels=labels_by_type, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_by_type):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax3.set_ylabel('HV Slope Mismatch (Total Difference)', fontsize=11)
            ax3.set_title('HV Slope Mismatch by Behavioral Type', fontsize=12, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            if data_by_type:
                all_mismatches = np.concatenate(data_by_type)
                mismatch_25th = np.percentile(all_mismatches, 25)
                mismatch_75th = np.percentile(all_mismatches, 75)
                ax3.axhline(mismatch_25th, color='green', linestyle='--', alpha=0.5,
                           label=f'25th percentile ({mismatch_25th:.2f})')
                ax3.axhline(mismatch_75th, color='red', linestyle='--', alpha=0.5,
                           label=f'75th percentile ({mismatch_75th:.2f})')
            ax3.legend()
        else:
            ax3.text(0.5, 0.5, 'No data available', ha='center', va='center')
            ax3.set_title('HV Slope Mismatch by Behavioral Type', fontsize=12, fontweight='bold')
        
        # 4. Layer-Weighted Isolation vs Peer Isolation (scatter by behavioral type)
        ax4.set_title('Isolation Patterns by Behavioral Type', fontsize=12, fontweight='bold')
        if layer_weighted_isolation.size > 0 and peer_isolation is not None and np.asarray(peer_isolation).size > 0:
            peer_iso = np.asarray(peer_isolation).flatten()
            layer_iso = layer_weighted_isolation.flatten()
            
            # Check if peer isolation has meaningful variation
            peer_iso_range = np.max(peer_iso) - np.min(peer_iso)
            if peer_iso_range < 0.01:
                logger.warning(f"Peer isolation has very narrow range ({peer_iso_range:.6f}), adding jitter for visualization")
                jitter = (layer_iso - np.min(layer_iso)) / (np.max(layer_iso) - np.min(layer_iso) + 1e-6) * 0.01
                peer_iso_plot = peer_iso + jitter - 0.005
            else:
                peer_iso_plot = peer_iso
            
            # Plot by behavioral type
            if len(normal_indices) > 0:
                normal_mask = np.isin(np.arange(len(peer_iso)), normal_indices) & (np.arange(len(peer_iso)) < len(peer_iso))
                if np.any(normal_mask):
                    ax4.scatter(peer_iso_plot[normal_mask], layer_iso[normal_mask],
                               alpha=0.6, s=50, label='Normal', color=type_colors['normal'],
                               edgecolors='black', linewidth=0.5)
            
            if len(malfunctioning_indices) > 0 and not exclude_malfunctioning:
                malf_mask = np.isin(np.arange(len(peer_iso)), malfunctioning_indices) & (np.arange(len(peer_iso)) < len(peer_iso))
                if np.any(malf_mask):
                    ax4.scatter(peer_iso_plot[malf_mask], layer_iso[malf_mask],
                               alpha=0.6, s=50, label='Malfunctioning', color=type_colors['malfunctioning'],
                               edgecolors='black', linewidth=0.5)
            
            if len(adversary_indices) > 0 and not exclude_adversaries:
                adv_mask = np.isin(np.arange(len(peer_iso)), adversary_indices) & (np.arange(len(peer_iso)) < len(peer_iso))
                if np.any(adv_mask):
                    ax4.scatter(peer_iso_plot[adv_mask], layer_iso[adv_mask],
                               alpha=0.6, s=50, label='Adversary', color=type_colors['adversary'],
                               edgecolors='black', linewidth=0.5)
            
            ax4.set_xlabel('Peer Isolation', fontsize=11)
            ax4.set_ylabel('Layer-Weighted Isolation', fontsize=11)
            ax4.grid(True, alpha=0.3)
            
            # Only show legend if we have labels
            handles, labels = ax4.get_legend_handles_labels()
            if handles:
                ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            if peer_iso_range < 0.01:
                ax4.text(0.02, 0.98, 'Note: Peer isolation range very narrow,\njitter applied for visualization',
                        transform=ax4.transAxes, fontsize=8, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            horizontal_final = np.asarray(criteria_scores.get('horizontal_trust_final', [])).flatten()
            vertical_final = np.asarray(criteria_scores.get('vertical_trust_final', [])).flatten()
            shared_devices = min(len(horizontal_final), len(vertical_final))
            if shared_devices:
                device_groups = [
                    ('Normal', np.asarray(normal_indices, dtype=int), type_colors['normal']),
                    ('Malfunctioning', np.asarray(malfunctioning_indices, dtype=int), type_colors['malfunctioning']),
                    ('Adversary', np.asarray(adversary_indices, dtype=int), type_colors['adversary']),
                ]
                for label, group_indices, color in device_groups:
                    selected = group_indices[group_indices < shared_devices]
                    if len(selected):
                        ax4.scatter(
                            horizontal_final[selected],
                            vertical_final[selected],
                            alpha=0.55,
                            s=24,
                            label=label,
                            color=color,
                            edgecolors='none',
                        )
                ax4.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, alpha=0.7)
                ax4.set_xlim(0, 1)
                ax4.set_ylim(0, 1)
                ax4.set_xlabel('Final Horizontal Trust', fontsize=11)
                ax4.set_ylabel('Final Vertical Trust', fontsize=11)
                handles, labels = ax4.get_legend_handles_labels()
                if handles:
                    ax4.legend()
            else:
                ax4.text(0.5, 0.5, 'Insufficient data for cross-layer comparison', ha='center', va='center')
                ax4.set_xlabel('Final Horizontal Trust', fontsize=11)
                ax4.set_ylabel('Final Vertical Trust', fontsize=11)
            ax4.set_title('Horizontal vs Vertical Trust by Behavioral Type', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save with appropriate filename based on manuscript filter
        filename = "cross_layer_features_m1.png" if manuscript_filter == 'm1' else "cross_layer_features.png"
        plt.savefig(f"{output_dir}/{filename}", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved cross-layer features plot to {output_dir}/{filename}")
