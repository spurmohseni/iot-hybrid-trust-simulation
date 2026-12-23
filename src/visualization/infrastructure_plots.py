"""
Infrastructure and vertical trust visualization plots.
Classes for plotting infrastructure-specific visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import seaborn as sns
import os
from typing import Dict, Any, Optional
from scipy.ndimage import gaussian_filter1d
from utils.logging_config import get_logger

logger = get_logger('InfrastructureVisualization')

TRUST_HEATMAP_CMAP = 'RdYlGn'  # Red=low trust, Yellow=mid, Green=high trust
FAILURE_MARKER_COLOR = '#111111'
FAILURE_MARKER_OUTLINE = 'white'


def _trust_heatmap_scale(values: np.ndarray) -> tuple[float, float, float]:
    """Return robust color limits and a neutral center for trust-level heatmaps."""
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return 0.0, 1.0, 0.5

    vmin, vmax = np.percentile(finite_values, [5, 95])
    if vmax <= vmin:
        vmin, vmax = float(finite_values.min()), float(finite_values.max())
    if vmax <= vmin:
        vmin, vmax = vmin - 1e-6, vmax + 1e-6

    center = 0.5 if vmin <= 0.5 <= vmax else (vmin + vmax) / 2
    return float(vmin), float(vmax), float(center)


class InfrastructurePlotter:
    """Plot infrastructure and vertical trust visualizations."""
    
    @staticmethod
    def plot_vertical_trust_evolution_smoothed(simulation, output_dir):
        """Plot smoothed vertical trust evolution with WAN panel and device overlay indicators."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
        # Smoothing parameter (reduced for more realistic fluctuations)
        sigma = 0.5
    
        # Prepare device overlay (used on all subplots)
        # CRITICAL FIX: Compute normal device trust separately, excluding malfunctioning devices
        normal_indices = getattr(simulation, 'normal_indices', None)
        if normal_indices is not None and len(normal_indices) > 0:
            # Use only normal devices for averaging
            device_trust_normal = simulation.results['device_trust'][:, normal_indices]
            device_avg = np.mean(device_trust_normal, axis=1)
            q10 = np.percentile(device_trust_normal, 10, axis=1)
            q90 = np.percentile(device_trust_normal, 90, axis=1)
        else:
            # Fallback: use all devices if normal_indices not available
            device_avg = np.mean(simulation.results['device_trust'], axis=1)
            q10 = np.percentile(simulation.results['device_trust'], 10, axis=1)
            q90 = np.percentile(simulation.results['device_trust'], 90, axis=1)
        device_smoothed = gaussian_filter1d(device_avg, sigma=sigma)

        # WAN panel (top-left): plot all WAN nodes, highlight failed, overlay device avg
        failed_wan = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'WAN'}
        if simulation.results['wan_trust'].shape[1] > 0:
            wan_mat = simulation.results['wan_trust']
            colors = sns.color_palette('tab10', n_colors=max(10, wan_mat.shape[1]))
            for i in range(wan_mat.shape[1]):
                series = gaussian_filter1d(wan_mat[:, i], sigma=sigma)
                color = 'red' if i in failed_wan else colors[i % len(colors)]
                label = f'WAN-{i+1}' + (' (failed)' if i in failed_wan else '')
                ax1.plot(series, linewidth=2 if i in failed_wan else 1.6, color=color, alpha=0.95 if i in failed_wan else 0.85, label=label)
        # Device indicator overlay
        ax1.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax1.fill_between(range(len(device_smoothed)), q10, q90, alpha=0.08, color='gray', label='Device 10–90%')
        ax1.set_title('WAN Trust Evolution (Smoothed)')
        ax1.set_ylabel('Trust Value')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
    
        # MEC trust (top-right) with failed indices highlighted and device overlay
        failed_mec = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'MEC'}
        for i in range(simulation.results['mec_trust'].shape[1]):
            mec_id = f"MEC-{i+1}" + (" (failed)" if i in failed_mec else "")
            mec_data = simulation.results['mec_trust'][:, i]
            mec_smoothed = gaussian_filter1d(mec_data, sigma=sigma)
            color = 'red' if i in failed_mec else None
            ax2.plot(mec_smoothed, linewidth=2, label=mec_id, color=color, alpha=0.9 if color else 1.0)
        ax2.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax2.set_title('MEC Server Trust Evolution (Smoothed)')
        ax2.set_ylabel('Trust Value')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
    
        # Cloud trust (bottom-left): plot all series with distinct colors, failed in red; band on median; add device overlay
        failed_cloud = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'Cloud'}
        if simulation.results['cloud_trust'].shape[1] > 0:
            cloud_mat = simulation.results['cloud_trust']
            median_series = gaussian_filter1d(np.median(cloud_mat, axis=1), sigma=sigma)
            ax3.fill_between(range(len(median_series)), median_series - 0.05, median_series + 0.05, alpha=0.15, color='green', label='Cloud median ±0.05')
            colors = sns.color_palette('Greens', n_colors=max(3, cloud_mat.shape[1]+1))
            for i in range(cloud_mat.shape[1]):
                series = gaussian_filter1d(cloud_mat[:, i], sigma=sigma)
                color = 'red' if i in failed_cloud else colors[min(i+1, len(colors)-1)]
                label = f'Cloud-{i+1}' + (' (failed)' if i in failed_cloud else ' (ok)')
                ax3.plot(series, linewidth=2 if i in failed_cloud else 1.5, color=color, alpha=0.95 if i in failed_cloud else 0.8, label=label)
        ax3.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax3.set_title('Cloud Server Trust Evolution (Smoothed)')
        ax3.set_xlabel('Time Steps')
        ax3.set_ylabel('Trust Value')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
    
        # Radio trust (bottom-right) with failed highlight and device overlay
        failed_radio = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'Radio'}
        colors = sns.color_palette('tab10', n_colors=max(10, simulation.results['radio_trust'].shape[1]))
        for i in range(simulation.results['radio_trust'].shape[1]):
            radio_id = f'Radio-{i+1}' + (' (failed)' if i in failed_radio else '')
            radio_data = simulation.results['radio_trust'][:, i]
            radio_smoothed = gaussian_filter1d(radio_data, sigma=sigma)
            color = 'red' if i in failed_radio else colors[i % len(colors)]
            ax4.plot(radio_smoothed, linewidth=2 if i in failed_radio else 1.6, label=radio_id, alpha=0.9 if i in failed_radio else 0.85, color=color)
        ax4.plot(device_smoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax4.set_title('Radio Node Trust Evolution (Smoothed)')
        ax4.set_xlabel('Time Steps')
        ax4.set_ylabel('Trust Value')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
    
        # Failure step markers on all subplots
        failure_steps = sorted({ev['step'] for ev in simulation.failure_events})
        for step in failure_steps:
            ax1.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax2.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax3.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax4.axvline(step, color='gray', linestyle=':', alpha=0.4)
    
        plt.tight_layout()
        plt.savefig(f"{output_dir}/vertical_trust_evolution_smoothed.png", dpi=300, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_vertical_trust_evolution_unsmoothed(simulation, output_dir):
        """Plot unsmoothed vertical trust evolution to show natural fluctuations."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # No smoothing - show raw data
        sigma = 0.0

        # Prepare device overlay (used on all subplots)
        # CRITICAL FIX: Compute normal device trust separately, excluding malfunctioning devices
        normal_indices = getattr(simulation, 'normal_indices', None)
        if normal_indices is not None and len(normal_indices) > 0:
            # Use only normal devices for averaging
            device_trust_normal = simulation.results['device_trust'][:, normal_indices]
            device_avg = np.mean(device_trust_normal, axis=1)
            q10 = np.percentile(device_trust_normal, 10, axis=1)
            q90 = np.percentile(device_trust_normal, 90, axis=1)
        else:
            # Fallback: use all devices if normal_indices not available
            device_avg = np.mean(simulation.results['device_trust'], axis=1)
            q10 = np.percentile(simulation.results['device_trust'], 10, axis=1)
            q90 = np.percentile(simulation.results['device_trust'], 90, axis=1)
        device_unsmoothed = device_avg  # No smoothing

        # WAN panel (top-left): plot all WAN nodes, highlight failed, overlay device avg
        failed_wan = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'WAN'}
        if simulation.results['wan_trust'].shape[1] > 0:
            wan_mat = simulation.results['wan_trust']
            colors = sns.color_palette('tab10', n_colors=max(10, wan_mat.shape[1]))
            for i in range(wan_mat.shape[1]):
                series = wan_mat[:, i]  # No smoothing
                color = 'red' if i in failed_wan else colors[i % len(colors)]
                label = f'WAN-{i+1}' + (' (failed)' if i in failed_wan else '')
                ax1.plot(series, linewidth=2 if i in failed_wan else 1.6, color=color, alpha=0.95 if i in failed_wan else 0.85, label=label)
        # Device indicator overlay
        ax1.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax1.fill_between(range(len(device_unsmoothed)), q10, q90, alpha=0.08, color='gray', label='Device 10–90%')
        ax1.set_title('WAN Trust Evolution (Unsmoothed)')
        ax1.set_ylabel('Trust Value')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
    
        # MEC trust (top-right) with failed indices highlighted and device overlay
        failed_mec = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'MEC'}
        for i in range(simulation.results['mec_trust'].shape[1]):
            mec_id = f"MEC-{i+1}" + (" (failed)" if i in failed_mec else "")
            mec_data = simulation.results['mec_trust'][:, i]
            mec_unsmoothed = mec_data  # No smoothing
            color = 'red' if i in failed_mec else None
            ax2.plot(mec_unsmoothed, linewidth=2, label=mec_id, color=color, alpha=0.9 if color else 1.0)
        ax2.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax2.set_title('MEC Server Trust Evolution (Unsmoothed)')
        ax2.set_ylabel('Trust Value')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
    
        # Cloud trust (bottom-left) with failed indices highlighted and device overlay
        failed_cloud = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'Cloud'}
        if simulation.results['cloud_trust'].shape[1] > 0:
            cloud_mat = simulation.results['cloud_trust']
            median_series = np.median(cloud_mat, axis=1)  # No smoothing
            ax3.fill_between(range(len(median_series)), median_series - 0.05, median_series + 0.05, alpha=0.15, color='green', label='Cloud median ±0.05')
            colors = sns.color_palette('Greens', n_colors=max(3, cloud_mat.shape[1]+1))
            for i in range(cloud_mat.shape[1]):
                series = cloud_mat[:, i]  # No smoothing
                color = 'red' if i in failed_cloud else colors[min(i+1, len(colors)-1)]
                label = f'Cloud-{i+1}' + (' (failed)' if i in failed_cloud else ' (ok)')
                ax3.plot(series, linewidth=2 if i in failed_cloud else 1.5, color=color, alpha=0.95 if i in failed_cloud else 0.8, label=label)
        ax3.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax3.set_title('Cloud Server Trust Evolution (Unsmoothed)')
        ax3.set_xlabel('Time Steps')
        ax3.set_ylabel('Trust Value')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
    
        # Radio trust (bottom-right) with failed indices highlighted and device overlay
        failed_radio = {int(ev['id'].split('-')[1]) - 1 for ev in simulation.failure_events if ev['layer'] == 'Radio'}
        colors = sns.color_palette('tab10', n_colors=max(10, simulation.results['radio_trust'].shape[1]))
        for i in range(simulation.results['radio_trust'].shape[1]):
            radio_id = f'Radio-{i+1}' + (' (failed)' if i in failed_radio else '')
            radio_data = simulation.results['radio_trust'][:, i]
            radio_unsmoothed = radio_data  # No smoothing
            color = 'red' if i in failed_radio else colors[i % len(colors)]
            ax4.plot(radio_unsmoothed, linewidth=2 if i in failed_radio else 1.6, label=radio_id, alpha=0.9 if i in failed_radio else 0.85, color=color)
        ax4.plot(device_unsmoothed, color='black', linestyle='--', linewidth=1.2, alpha=0.6, label='Device avg')
        ax4.set_title('Radio Node Trust Evolution (Unsmoothed)')
        ax4.set_xlabel('Time Steps')
        ax4.set_ylabel('Trust Value')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
    
        # Add failure event markers
        for ev in simulation.failure_events:
            step = ev['step']
            ax1.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax2.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax3.axvline(step, color='gray', linestyle=':', alpha=0.4)
            ax4.axvline(step, color='gray', linestyle=':', alpha=0.4)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/vertical_trust_evolution_unsmoothed.png", dpi=300, bbox_inches='tight')
        plt.close()

    @staticmethod
    def plot_infrastructure_component_snapshot(
        infrastructure_data: Dict[str, Any],
        failure_events: list[dict[str, Any]],
        output_dir: str,
        snapshot_label: str,
    ) -> None:
        """Plot saved per-component trust levels when a component-trust trace is unavailable."""
        layer_keys = [
            ('MEC', 'mec_servers'),
            ('Cloud', 'cloud_servers'),
            ('Radio', 'radio_nodes'),
            ('WAN', 'wan_nodes'),
        ]
        failed_labels = {event['id'] for event in failure_events}
        layer_data = []
        for layer, key in layer_keys:
            components = infrastructure_data.get(key, [])
            if components:
                labels = [f"{layer}-{index + 1}" for index in range(len(components))]
                values = np.asarray(
                    [component.get('trust_level', np.nan) for component in components],
                    dtype=float,
                )
                valid = np.isfinite(values)
                if np.any(valid):
                    layer_data.append((layer, np.asarray(labels)[valid], values[valid]))

        if not layer_data:
            logger.warning("No saved infrastructure component trust levels are available for the S3 heatmap")
            return

        fig, axes = plt.subplots(2, 2, figsize=(18, 10), squeeze=False)
        axes_flat = axes.flatten()
        all_values = np.concatenate([values for _, _, values in layer_data])
        vmin, vmax, center = _trust_heatmap_scale(all_values)

        for ax, (layer, labels, values) in zip(axes_flat, layer_data):
            dense_labels = len(labels) > 20
            sns.heatmap(
                values.reshape(1, -1),
                ax=ax,
                cmap=TRUST_HEATMAP_CMAP,
                vmin=vmin,
                vmax=vmax,
                center=center,
                cbar=False,
                annot=not dense_labels,
                fmt='.2f',
                xticklabels=labels.tolist(),
                yticklabels=['Saved trust'],
                linewidths=0.4,
                linecolor='white',
            )
            ax.set_title(f'{layer} components')
            ax.set_xlabel('Component (red: scheduled failure)')
            ax.tick_params(
                axis='x',
                labelrotation=90 if dense_labels else 55,
                labelsize=5 if dense_labels else 7,
            )
            for tick in ax.get_xticklabels():
                if tick.get_text() in failed_labels:
                    tick.set_color('red')
                    tick.set_fontweight('bold')
                    tick.set_fontsize(10)

        for ax in axes_flat[len(layer_data):]:
            ax.set_visible(False)

        scalar = plt.cm.ScalarMappable(cmap=TRUST_HEATMAP_CMAP)
        scalar.set_clim(vmin, vmax)
        colorbar_ax = fig.add_axes((0.92, 0.2, 0.015, 0.6))
        fig.colorbar(scalar, cax=colorbar_ax, label='Saved component trust level')
        fig.suptitle(
            'S3 - Saved Infrastructure Component Trust Snapshot\n'
            f'({snapshot_label}; not a per-device service-path measure)',
            fontsize=14,
        )
        fig.subplots_adjust(left=0.06, right=0.9, bottom=0.25, top=0.82, wspace=0.25, hspace=0.45)
        fig.savefig(f"{output_dir}/infrastructure_trust_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
