"""
Trust visualization plots.
Classes for plotting trust evolution, correlation, and network visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
from typing import Optional, Dict, Any, Tuple
from scipy.ndimage import gaussian_filter1d
from utils.logging_config import get_logger

logger = get_logger('TrustVisualization')


class TrustEvolutionPlotter:
    """Plot trust evolution over time."""
    
    @staticmethod
    def plot_trust_evolution(trust_evolution: np.ndarray,
                            normal_indices: np.ndarray,
                            malfunctioning_indices: np.ndarray,
                            adversary_indices: np.ndarray,
                            output_dir: str,
                            scenario_name: str,
                            title_suffix: str = "",
                            smoothing_window: int = 5,
                            manuscript_filter: Optional[str] = None) -> None:
        """
        Plot trust evolution with smoothing.
        
        Args:
            trust_evolution: Array of shape (time_steps, num_devices)
            normal_indices: Array of normal device indices
            malfunctioning_indices: Array of malfunctioning device indices
            adversary_indices: Array of adversary device indices
            output_dir: Output directory for saving plot
            scenario_name: Scenario name (e.g., "S1", "S4")
            title_suffix: Additional title suffix
            smoothing_window: Rolling average window size
            manuscript_filter: Optional filter for manuscript-specific variants
                - 'm1': Show only normal and malfunctioning devices (Manuscript #1)
                - 'm2': Show all types (Manuscript #2, no filtering)
                - 'm3': Show all types (Manuscript #3, no filtering)
                - None: Show all types (default, backward compatible)
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Validate data before plotting
        from visualization.common_plots import validate_plotting_data, validate_device_indices, create_empty_data_placeholder
        
        if not validate_plotting_data(trust_evolution, "trust_evolution", 
                                     required_shape=None, allow_empty=False):
            create_empty_data_placeholder(ax, "No trust evolution data available", 
                                         title=f"{scenario_name} Trust Evolution")
            plt.close(fig)
            return
        
        # Validate device indices
        num_devices = trust_evolution.shape[1] if trust_evolution.ndim == 2 else len(trust_evolution)
        if normal_indices is not None and len(normal_indices) > 0:
            if not validate_device_indices(normal_indices, "normal_indices", num_devices):
                logger.warning("Invalid normal_indices, using all devices")
                normal_indices = np.arange(num_devices)
        if malfunctioning_indices is not None and len(malfunctioning_indices) > 0:
            validate_device_indices(malfunctioning_indices, "malfunctioning_indices", num_devices)
        if adversary_indices is not None and len(adversary_indices) > 0:
            validate_device_indices(adversary_indices, "adversary_indices", num_devices)
        
        if trust_evolution.size == 0:
            create_empty_data_placeholder(ax, "No trust evolution data available",
                                         title=f"{scenario_name} Trust Evolution")
            plt.close(fig)
            return
        
        # Apply smoothing
        df_trust = pd.DataFrame(trust_evolution)
        smoothed_trust_data = df_trust.rolling(
            window=smoothing_window, center=True, min_periods=1
        ).mean().values
        
        # Apply manuscript filtering
        # FILTERING LOGIC: For Manuscript #1, show only normal and malfunctioning devices
        # See STANDARD_DEVICE_TYPE_TAXONOMY.md and diagram strategy documents
        show_adversaries = True
        if manuscript_filter == 'm1':
            # Manuscript #1: Filter out adversarial devices
            show_adversaries = False
            logger.info("Manuscript #1 filter applied: showing only normal and malfunctioning devices")
        elif manuscript_filter in ['m2', 'm3']:
            # Manuscripts #2 and #3: Show all device types
            show_adversaries = True
        # If manuscript_filter is None, default behavior (show all types)
        
        max_n_normals = min(10, len(normal_indices))
        max_n_malfs = min(5, len(malfunctioning_indices))
        max_n_advs = min(5, len(adversary_indices)) if show_adversaries else 0
        
        # Plot individual normal devices (thin green lines)
        for idx in normal_indices[:max_n_normals]:
            ax.plot(smoothed_trust_data[:, idx], color='green', alpha=0.4,
                   linewidth=0.8, label='Normal (sample)' if idx == normal_indices[0] else None)
        
        # Plot average normal device trust (thick green line)
        if len(normal_indices) > 0:
            normal_avg_trust = smoothed_trust_data[:, normal_indices].mean(axis=1)
            ax.plot(normal_avg_trust, color='green', alpha=0.9,
                   linewidth=2.5, linestyle='-', label='Normal (average)')
        
        # Plot individual malfunctioning devices (thin orange solid lines)
        for idx in malfunctioning_indices[:max_n_malfs]:
            ax.plot(smoothed_trust_data[:, idx], color='orange', alpha=0.5,
                   linewidth=0.8, linestyle='-',
                   label='Malfunctioning (sample)' if idx == malfunctioning_indices[0] else None)
        
        # Plot average malfunctioning device trust (thick orange solid line)
        if len(malfunctioning_indices) > 0:
            malf_avg_trust = smoothed_trust_data[:, malfunctioning_indices].mean(axis=1)
            ax.plot(malf_avg_trust, color='orange', alpha=0.9,
                   linewidth=2.5, linestyle='-', label='Malfunctioning (average)')
        
        # Plot adversary devices (red) - only if not filtered
        if show_adversaries:
            for iadv, idx in enumerate(adversary_indices[:max_n_advs]):
                ax.plot(smoothed_trust_data[:, idx], color='red', alpha=0.7,
                       linewidth=1.8, linestyle='-',
                       label='Adversary' if iadv == 0 else None)
        
        # Uncertainty band and mean
        mean_series = smoothed_trust_data.mean(axis=1)
        q10 = np.percentile(smoothed_trust_data, 10, axis=1)
        q90 = np.percentile(smoothed_trust_data, 90, axis=1)
        ax.plot(mean_series, color='black', linewidth=2, label='Mean Trust')
        ax.fill_between(range(len(mean_series)), q10, q90, color='gray',
                        alpha=0.2, label='10–90% band')
        
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Trust Value')
        # Update title based on filter
        if manuscript_filter == 'm1':
            title_suffix_filter = title_suffix + " (Manuscript #1: Normal+Malfunctioning Only)"
        else:
            title_suffix_filter = title_suffix
        ax.set_title(f'{scenario_name} - Smoothed Trust Evolution{title_suffix_filter}')
        ax.grid(True, alpha=0.3)
        
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc='upper right',
                     bbox_to_anchor=(1.25, 1.02), title="Legend")
        
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        # Save with manuscript-specific filename if filtering is applied
        if manuscript_filter == 'm1':
            output_filename = f"{output_dir}/trust_evolution_m1.png"
        else:
            output_filename = f"{output_dir}/trust_evolution.png"
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved trust evolution plot to {output_filename}")
    
    @staticmethod
    def plot_joint_trust_evolution(horizontal_trust: np.ndarray,
                                  vertical_trust: np.ndarray,
                                  joint_trust: np.ndarray,
                                  num_time_steps: int,
                                  output_dir: str,
                                  scenario_name: str = "S3",
                                  normal_indices: Optional[np.ndarray] = None,
                                  malfunctioning_indices: Optional[np.ndarray] = None,
                                  adversary_indices: Optional[np.ndarray] = None,
                                  horizontal_weight: Optional[float] = None,
                                  vertical_weight: Optional[float] = None,
                                  failure_steps: Optional[list[int]] = None,
                                  stress_periods: Optional[list[dict]] = None) -> None:
        """
        Plot joint trust evolution with horizontal, vertical, and joint components.
        Single panel focusing on trust integration (device trajectories shown in S1).
        
        Args:
            horizontal_trust: Horizontal trust evolution
            vertical_trust: Vertical trust evolution
            joint_trust: Joint trust evolution
            num_time_steps: Number of time steps
            output_dir: Output directory
            scenario_name: Scenario name
            normal_indices: Optional normal device indices for class-level joint-trust means
            malfunctioning_indices: Optional malfunctioning device indices for class-level means
            adversary_indices: Optional adversary device indices (not used)
            horizontal_weight: Configured horizontal-trust fusion weight
            vertical_weight: Configured vertical-trust fusion weight
            failure_steps: Infrastructure failure steps from the scenario schedule
            stress_periods: Device stress periods from the scenario configuration
        """
        trust_series = {
            "horizontal": np.asarray(horizontal_trust),
            "vertical": np.asarray(vertical_trust),
            "joint": np.asarray(joint_trust),
        }
        for name, values in trust_series.items():
            if values.ndim != 2:
                raise ValueError(
                    f"{name} trust must be a 2D time-by-device array; "
                    f"received shape {values.shape}."
                )
        expected_shape = trust_series["horizontal"].shape
        mismatched = {
            name: values.shape
            for name, values in trust_series.items()
            if values.shape != expected_shape
        }
        if mismatched:
            raise ValueError(
                f"S3 trust arrays must have matching time/device dimensions; "
                f"horizontal={expected_shape}, mismatched={mismatched}."
            )

        # Plot against the actual number of saved observations, not the config
        # horizon, which can differ when loading historical result files.
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))
        sigma = 1.2
        time_steps = np.arange(expected_shape[0])
        
        # Combined Trust Evolution (left panel)
        h_trust_avg = np.mean(trust_series["horizontal"], axis=1)
        h_trust_smoothed = gaussian_filter1d(h_trust_avg, sigma=sigma)
        ax1.plot(time_steps, h_trust_smoothed, 'b-', linewidth=2.5,
                label='Horizontal Trust', alpha=0.9)
        
        v_trust_full = np.mean(trust_series["vertical"], axis=1)
        v_trust_smoothed = gaussian_filter1d(v_trust_full, sigma=sigma)
        ax1.plot(time_steps, v_trust_smoothed, color='g', linewidth=2.5,
                label='Vertical Trust', alpha=0.9)
        
        j_full = np.mean(trust_series["joint"], axis=1)
        j_trust_smoothed = gaussian_filter1d(j_full, sigma=sigma)
        jt = trust_series["joint"]
        q25 = np.percentile(jt, 25, axis=1)
        q75 = np.percentile(jt, 75, axis=1)
        ax1.fill_between(time_steps, q25, q75, alpha=0.25, color='red',
                         label='Joint Trust 25–75% band')
        ax1.plot(time_steps, j_trust_smoothed, 'r-', linewidth=2.5,
                label='Joint Trust', alpha=0.9)

        class_trust_lines = (
            ('Normal Joint Trust Mean', normal_indices, '#238b45'),
            ('Malfunctioning Joint Trust Mean', malfunctioning_indices, '#e67e22'),
        )
        class_curves = []
        for label, indices, color in class_trust_lines:
            if indices is None:
                continue
            valid_indices = np.asarray(indices, dtype=int)
            valid_indices = valid_indices[
                (valid_indices >= 0) & (valid_indices < trust_series["joint"].shape[1])
            ]
            if valid_indices.size == 0:
                continue
            class_mean = np.mean(trust_series["joint"][:, valid_indices], axis=1)
            class_mean_smoothed = gaussian_filter1d(class_mean, sigma=sigma)
            class_curves.append(class_mean_smoothed)
            ax1.plot(
                time_steps,
                class_mean_smoothed,
                color=color,
                linestyle='--',
                linewidth=2.2,
                label=label,
                alpha=0.95,
            )
        
        # Plot only the configured infrastructure failure steps.
        for index, step in enumerate(sorted(set(failure_steps or []))):
            if 0 <= step < len(time_steps):
                ax1.axvline(
                    step,
                    color='#FF6B6B',
                    linestyle='--',
                    linewidth=1.5,
                    alpha=0.7,
                    label='Infrastructure failure' if index == 0 else None,
                    zorder=1,
                )

        # Shade configured periods of device-layer stress.
        for index, period in enumerate(stress_periods or []):
            start = period['start']
            end = period['end']
            if start < len(time_steps):
                ax1.axvspan(
                    start,
                    min(end, len(time_steps) - 1),
                    alpha=0.12,
                    color='orange',
                    label='Device stress period' if index == 0 else None,
                    zorder=0,
                )
        
        ax1.set_xlabel('Time Steps', fontsize=11)
        ax1.set_ylabel('Trust Value', fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='best', fontsize=9, framealpha=0.9, ncol=2)
        
        # Set y-limits so that EVERY plotted curve is inside the frame.
        #
        # The three channel means alone are not representative: the
        # malfunctioning-class mean can sit well below them (it does, at ~0.34
        # against a ~0.63 mean), and limiting to the means cut that curve off
        # entirely. Include the class-mean curves whenever they are drawn.
        all_trust_values = [h_trust_smoothed, v_trust_smoothed, j_trust_smoothed]
        all_trust_values.extend(class_curves)
        y_min = max(0.0, min(np.min(arr) for arr in all_trust_values) * 0.95)
        y_max = min(1.0, max(np.max(arr) for arr in all_trust_values) * 1.05)
        ax1.set_ylim(y_min, y_max)
        
        # Add annotations to show key integration insights
        # Calculate average trust values
        h_avg = np.mean(h_trust_smoothed)
        v_avg = np.mean(v_trust_smoothed)
        j_avg = np.mean(j_trust_smoothed)
        
        # Add text box with integration statistics
        # Positioned at bottom-left to avoid overlaying on left-top diagram elements
        textstr = f'Average Trust Values:\n'
        textstr += f'Horizontal: {h_avg:.3f}\n'
        textstr += f'Vertical: {v_avg:.3f}\n'
        textstr += f'Joint: {j_avg:.3f}\n\n'
        if horizontal_weight is not None and vertical_weight is not None:
            textstr += (
                f'Integration: {horizontal_weight:.4f}H + '
                f'{vertical_weight:.4f}V'
            )
        else:
            textstr += 'Integration: configured JointTrust weights'
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax1.text(0.02, 0.05, textstr, transform=ax1.transAxes, fontsize=9,
                verticalalignment='bottom', bbox=props)
        
        # REMOVED: Right panel with device trajectories - redundant with S1
        # S1 already demonstrates individual device trust evolution in detail (Fig. 2)
        # S3 focuses on trust INTEGRATION (horizontal + vertical → joint), not device-level analysis
        # This single-panel design emphasizes the key contribution: combining complementary trust sources
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/joint_trust_evolution_smoothed.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved joint trust evolution plot to {output_dir}/joint_trust_evolution_smoothed.png")


class TrustCorrelationPlotter:
    """Plot trust correlation heatmaps."""
    
    @staticmethod
    def plot_trust_correlation(trust_evolution: np.ndarray,
                              normal_indices: np.ndarray,
                              malfunctioning_indices: np.ndarray,
                              adversary_indices: np.ndarray,
                              num_devices: int,
                              output_dir: str,
                              scenario_name: str,
                              manuscript_filter: Optional[str] = None,
                              infrastructure_trust: Dict[str, np.ndarray] = None,
                              device_paths: Dict[str, np.ndarray] = None,
                              infrastructure_data: Dict = None) -> None:
        """
        Plot trust correlation heatmap (sampled), grouped by (device_class, infra_class)
        when infra context is available.
        """
        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_correlation: No trust evolution data")
            return
        
        trust_corr = np.corrcoef(trust_evolution.T)
        trust_corr = np.nan_to_num(trust_corr, nan=0.0, posinf=1.0, neginf=-1.0)
        
        show_adversaries = True
        if manuscript_filter == 'm1':
            show_adversaries = False
            logger.info("Manuscript #1 filter applied to correlation plot: showing only normal and malfunctioning devices")
        elif manuscript_filter in ['m2', 'm3']:
            show_adversaries = True
        
        max_per_type = 10
        adv_set = set(np.asarray(adversary_indices, dtype=int).tolist() if (adversary_indices is not None and show_adversaries) else [])
        malf_set = set(np.asarray(malfunctioning_indices, dtype=int).tolist() if malfunctioning_indices is not None else [])
        normal_set = set(np.asarray(normal_indices, dtype=int).tolist() if normal_indices is not None else [])
        
        adv_selected = sorted(list(adv_set))[:max_per_type] if adv_set else []
        malf_selected = sorted(list(malf_set))[:max_per_type] if malf_set else []
        normal_selected = sorted(list(normal_set))[:max_per_type] if normal_set else []
        
        selected = (normal_selected + malf_selected + adv_selected)[:30]
        if len(selected) == 0:
            logger.warning("plot_trust_correlation: No devices to plot")
            return
        
        infra_classes, _ = TrustNetworkPlotter._get_device_infra_classes(
            num_devices, infrastructure_trust, device_paths, infrastructure_data
        )
        shown_indices, group_bounds = TrustNetworkPlotter._build_device_groups(
            selected, normal_set, malf_set, adv_set, infra_classes
        )
        if not shown_indices:
            return
        n_show = len(shown_indices)
        
        trust_corr_subset = trust_corr[np.ix_(shown_indices, shown_indices)]
        
        fig = plt.figure(figsize=(14, 12))
        left_margin = 0.22
        bottom_margin = 0.24
        heatmap_width = 0.60
        heatmap_height = 0.62
        ax = fig.add_axes([left_margin, bottom_margin, heatmap_width, heatmap_height])
        
        im = ax.imshow(trust_corr_subset, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        cbar = plt.colorbar(im, ax=ax, label='Trust Correlation', fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        
        for _, end, _, _ in group_bounds:
            if end < n_show:
                ax.axhline(end - 0.5, color='black', linewidth=1.0)
                ax.axvline(end - 0.5, color='black', linewidth=1.0)
        
        tick_labels = []
        tick_colors = []
        for i in shown_indices:
            if i in adv_set:
                tick_labels.append(f'A{i}'); tick_colors.append('#d62728')
            elif i in malf_set:
                tick_labels.append(f'M{i}'); tick_colors.append('#ff7f0e')
            else:
                tick_labels.append(f'N{i}'); tick_colors.append('#2ca02c')
        
        ax.set_xticks(np.arange(n_show))
        ax.set_yticks(np.arange(n_show))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=8)
        ax.set_yticklabels(tick_labels, rotation=0, fontsize=8)
        ax.tick_params(axis='x', pad=18)
        ax.tick_params(axis='y', pad=18)
        for lbl, color in zip(ax.get_xticklabels(), tick_colors):
            lbl.set_color(color); lbl.set_fontweight('bold')
        for lbl, color in zip(ax.get_yticklabels(), tick_colors):
            lbl.set_color(color); lbl.set_fontweight('bold')
        
        TrustNetworkPlotter._draw_strips_and_legend(
            ax, fig, group_bounds, n_show,
            left_margin, bottom_margin, heatmap_width, heatmap_height
        )
        
        # Reflect only the device classes that actually occur in this run.
        class_tokens = [
            token for token, group in (('A', adv_set), ('M', malf_set), ('N', normal_set))
            if group
        ]
        class_label = '/'.join(class_tokens) if class_tokens else 'N'
        title_text = f'{scenario_name} - Trust Correlation Matrix\nGrouped by device type + infrastructure state ({class_label})'
        ax.set_title(title_text, fontsize=13, fontweight='bold', pad=25)
        ax.set_xlabel('Device (class+id)', fontsize=12)
        ax.set_ylabel('Device (class+id)', fontsize=12)
        ax.xaxis.set_label_coords(0.5, -0.18)
        ax.yaxis.set_label_coords(-0.22, 0.5)
        
        output_filename = f"{output_dir}/trust_correlation_m1.png" if manuscript_filter == 'm1' else f"{output_dir}/trust_correlation.png"
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved trust correlation plot to {output_filename}")

    @staticmethod
    def plot_trust_correlation_all_devices(trust_evolution: np.ndarray,
                                      normal_indices: np.ndarray,
                                      malfunctioning_indices: np.ndarray,
                                      adversary_indices: np.ndarray = None,
                                      output_dir: str = ".",
                                      scenario_name: str = "Scenario",
                                      filename: str = "trust_correlation_all_devices.png",
                                      infrastructure_trust: Dict[str, np.ndarray] = None,
                                      device_paths: Dict[str, np.ndarray] = None,
                                      infrastructure_data: Dict = None) -> None:
        """
        Plot trust correlation heatmap for ALL devices without sampling.
        Grouped by 6 (device_class, infra_class) categories when infra context is available.
        """
        import matplotlib.colors as mcolors

        if trust_evolution is None or trust_evolution.size == 0:
            logger.warning("plot_trust_correlation_all_devices: No trust evolution data")
            plt.close()
            return

        num_devices = trust_evolution.shape[1]

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Compute full correlation matrix
        trust_corr = np.corrcoef(trust_evolution.T)
        trust_corr = np.nan_to_num(trust_corr, nan=0.0, posinf=1.0, neginf=-1.0)

        normal_set = set(np.asarray(normal_indices, dtype=int).tolist() if normal_indices is not None else [])
        malf_set = set(np.asarray(malfunctioning_indices, dtype=int).tolist() if malfunctioning_indices is not None else [])
        adv_set = set(np.asarray(adversary_indices, dtype=int).tolist() if adversary_indices is not None else [])

        # Infrastructure classes per device (failed if any linked component trust < 0.5)
        infra_classes, _ = TrustNetworkPlotter._get_device_infra_classes(
            num_devices, infrastructure_trust, device_paths, infrastructure_data
        )

        all_indices = sorted(list(normal_set | malf_set | adv_set))
        shown_indices = [i for i in all_indices if i < num_devices]

        # Build 6-group (device, infra) ordering
        ordered_indices, group_bounds = TrustNetworkPlotter._build_device_groups(
            shown_indices, normal_set, malf_set, adv_set, infra_classes
        )
        shown_indices = ordered_indices
        n_show = len(shown_indices)

        trust_corr_subset = trust_corr[np.ix_(shown_indices, shown_indices)]

        # Unified layout with margins for dual strips, group labels, and legend
        fig = plt.figure(figsize=(14, 12))
        left_margin = 0.22
        bottom_margin = 0.24
        heatmap_width = 0.60
        heatmap_height = 0.62
        ax = fig.add_axes([left_margin, bottom_margin, heatmap_width, heatmap_height])

        im = ax.imshow(
            trust_corr_subset,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            aspect='auto'
        )
        cbar = plt.colorbar(im, ax=ax, label='Trust Correlation', fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)

        for _, end, _, _ in group_bounds:
            if end < n_show:
                ax.axhline(end - 0.5, color='black', linewidth=1.5)
                ax.axvline(end - 0.5, color='black', linewidth=1.5)

        tick_step = max(1, n_show // 10)
        ticks = list(range(0, n_show, tick_step))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(shown_indices[i]) for i in ticks], rotation=90, fontsize=7)
        ax.set_yticklabels([str(shown_indices[i]) for i in ticks], fontsize=7)

        TrustNetworkPlotter._draw_strips_and_legend(
            ax, fig, group_bounds, n_show,
            left_margin, bottom_margin, heatmap_width, heatmap_height
        )

        num_normal = len([d for d in shown_indices if d in normal_set])
        num_malf = len([d for d in shown_indices if d in malf_set])
        num_adv = len([d for d in shown_indices if d in adv_set])

        ax.set_xlabel('Device Index', fontsize=12)
        ax.set_ylabel('Device Index', fontsize=12)
        ax.xaxis.set_label_coords(0.5, -0.18)
        ax.yaxis.set_label_coords(-0.22, 0.5)
        ax.set_title(f'{scenario_name} - Trust Correlation Matrix (All Devices)\n'
                     f'Grouped by device type + infrastructure state (N/M/A × normal/failed) '
                     f'(N={num_normal}, M={num_malf}, A={num_adv})',
                     fontsize=14, fontweight='bold', pad=25)

        plt.savefig(f"{output_dir}/trust_correlation_all_devices.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved all-device trust correlation plot to {output_dir}/trust_correlation_all_devices.png")


class TrustNetworkPlotter:
    """Plot trust network visualizations."""

    @staticmethod
    def _normalize_infrastructure_trust(infrastructure_trust=None, infrastructure_data=None):
        """Return dict[layer] -> final component trust array (1D)."""
        layer_map = {
            'radio': 'radio_nodes',
            'mec': 'mec_servers',
            'cloud': 'cloud_servers',
            'wan': 'wan_nodes',
        }
        out = {}
        infrastructure_trust = infrastructure_trust or {}
        infrastructure_data = infrastructure_data or {}

        # From explicit arrays first
        for layer in layer_map:
            arr = infrastructure_trust.get(layer)
            if arr is None:
                continue
            try:
                arr = np.asarray(arr)
            except Exception:
                continue
            if arr.size == 0:
                continue
            if arr.ndim > 1:
                arr = arr[-1]
            out[layer] = np.asarray(arr, dtype=float).reshape(-1)

        # Fallback/supplement from snapshot infrastructure_data
        if isinstance(infrastructure_data, dict):
            for layer, key in layer_map.items():
                if layer in out and out[layer].size > 0:
                    continue
                comps = infrastructure_data.get(key) or []
                if not isinstance(comps, list) or len(comps) == 0:
                    continue
                vals = []
                for comp in comps:
                    if not isinstance(comp, dict):
                        vals.append(0.5)
                        continue
                    v = None
                    for k in ('trust', 'current_trust', 'trust_score', 'final_trust', 'trust_level'):
                        if k in comp and comp[k] is not None:
                            v = comp[k]
                            break
                    try:
                        fv = float(v)
                    except Exception:
                        if comp.get('failed') or comp.get('is_failed') or str(comp.get('status', '')).lower() == 'failed':
                            fv = 0.0
                        else:
                            fv = 0.5
                    if np.isnan(fv):
                        fv = 0.5
                    vals.append(float(np.clip(fv, 0.0, 1.0)))
                out[layer] = np.array(vals, dtype=float)

        return out

    @staticmethod
    def _get_device_infra_classes(num_devices, infrastructure_trust=None, device_paths=None, infrastructure_data=None):
        """Return (infra_classes_by_device, comp_trust) where infra class is 'normal' or 'failed'."""
        device_paths = device_paths or {}
        if isinstance(infrastructure_data, dict) and not device_paths:
            device_paths = infrastructure_data.get('device_paths', {}) or {}
        comp_trust = TrustNetworkPlotter._normalize_infrastructure_trust(infrastructure_trust, infrastructure_data)

        comp_class = {}
        for layer, arr in comp_trust.items():
            for i, val in enumerate(np.asarray(arr).reshape(-1)):
                try:
                    comp_class[(layer, i)] = 'failed' if float(val) < 0.5 else 'normal'
                except Exception:
                    comp_class[(layer, i)] = 'normal'

        infra_classes = []
        for d in range(int(num_devices)):
            any_failed = False
            any_normal = False
            any_ref = False
            for layer in ('radio', 'mec', 'cloud', 'wan'):
                paths = device_paths.get(layer, None)
                if paths is None or d >= len(paths):
                    continue
                try:
                    ci = int(paths[d])
                except Exception:
                    continue
                any_ref = True
                cls = comp_class.get((layer, ci), 'normal')
                if cls == 'failed':
                    any_failed = True
                else:
                    any_normal = True
            if not any_ref:
                infra_classes.append('normal')
            elif any_failed:
                # classify mixed/failed as failed to surface malfunctioning infrastructure
                infra_classes.append('failed')
            else:
                infra_classes.append('normal')
        return infra_classes, comp_trust

    @staticmethod
    def _build_device_groups(device_indices, normal_set, malf_set, adv_set, infra_classes_by_device=None):
        """Return (ordered_indices, group_bounds) for 6 (device,infra) groups."""
        group_order = [
            ('normal', 'normal'),
            ('normal', 'failed'),
            ('malfunctioning', 'normal'),
            ('malfunctioning', 'failed'),
            ('adversary', 'normal'),
            ('adversary', 'failed'),
        ]

        def dev_cls(d):
            if d in adv_set:
                return 'adversary'
            if d in malf_set:
                return 'malfunctioning'
            if d in normal_set:
                return 'normal'
            return 'unknown'

        def infra_cls(d):
            if infra_classes_by_device is None:
                return 'normal'
            try:
                d = int(d)
            except Exception:
                return 'normal'
            if d < 0 or d >= len(infra_classes_by_device):
                return 'normal'
            return infra_classes_by_device[d] or 'normal'

        ordered = []
        bounds = []
        for dc, ic in group_order:
            grp = [d for d in device_indices if dev_cls(d) == dc and infra_cls(d) == ic]
            if grp:
                start = len(ordered)
                ordered.extend(sorted(grp))
                bounds.append((start, len(ordered), dc, ic))

        included = set(ordered)
        leftovers = [d for d in device_indices if d not in included]
        if leftovers:
            start = len(ordered)
            ordered.extend(sorted(leftovers))
            bounds.append((start, len(ordered), 'normal', 'normal'))
        return ordered, bounds

    @staticmethod
    def _build_strip_legend_handles(group_bounds: list) -> list:
        """Return strip legend patches for the classes present in this run only."""
        present_dev = {dev_cls for _, _, dev_cls, _ in group_bounds}
        present_infra = {infra_cls for _, _, _, infra_cls in group_bounds}

        handles = []
        for dev_cls, color, label in (
            ('normal', '#2ca02c', 'Normal device'),
            ('malfunctioning', '#ff7f0e', 'Malfunctioning device'),
            ('adversary', '#d62728', 'Adversary device'),
        ):
            if dev_cls in present_dev:
                handles.append(mpatches.Patch(facecolor=color, label=label))
        for infra_cls, color, label in (
            ('normal', 'black', 'Normal infrastructure'),
            ('failed', 'gray', 'Failed infrastructure'),
        ):
            if infra_cls in present_infra:
                handles.append(mpatches.Patch(facecolor=color, label=label))
        return handles

    @staticmethod
    def plot_trust_network(trust_evolution: np.ndarray,
                          normal_indices: np.ndarray,
                          malfunctioning_indices: np.ndarray,
                          adversary_indices: np.ndarray,
                          num_devices: int,
                          output_dir: str,
                          scenario_name: str,
                          infrastructure_trust: Dict[str, np.ndarray] = None,
                          device_paths: Dict[str, np.ndarray] = None,
                          infrastructure_data: Dict = None) -> None:
        """
        Plot device-to-device trust similarity network (sampled subset),
        grouped by (device_class, infra_class) when infra context is available.
        """
        final_trust = trust_evolution[-1]

        normal_set = set(np.asarray(normal_indices, dtype=int).tolist() if normal_indices is not None else [])
        malf_set = set(np.asarray(malfunctioning_indices, dtype=int).tolist() if malfunctioning_indices is not None else [])
        adv_set = set(np.asarray(adversary_indices, dtype=int).tolist() if adversary_indices is not None else [])

        candidates = sorted(list(normal_set)) + sorted(list(malf_set)) + sorted(list(adv_set))
        if not candidates:
            candidates = list(range(len(final_trust)))

        max_show = 200
        if len(candidates) > max_show:
            def _sample(idx_list, n_max):
                if len(idx_list) <= n_max:
                    return idx_list
                step = len(idx_list) / n_max
                return [idx_list[int(i * step)] for i in range(n_max)]
            n_part = max_show // 3
            n_s = _sample(sorted(list(normal_set)), n_part) if normal_set else []
            m_s = _sample(sorted(list(malf_set)), n_part) if malf_set else []
            a_s = _sample(sorted(list(adv_set)), n_part) if adv_set else []
            sampled = n_s + m_s + a_s
            if not sampled:
                sampled = _sample(candidates, max_show)
            candidates = sampled

        infra_classes, _ = TrustNetworkPlotter._get_device_infra_classes(
            num_devices, infrastructure_trust, device_paths, infrastructure_data
        )
        shown_indices, group_bounds = TrustNetworkPlotter._build_device_groups(
            candidates, normal_set, malf_set, adv_set, infra_classes
        )
        if not shown_indices:
            return
        n_show = len(shown_indices)

        trust_subset = final_trust[shown_indices]
        diff_matrix = np.abs(trust_subset[:, np.newaxis] - trust_subset[np.newaxis, :])
        similarity_matrix = np.clip(1.0 - diff_matrix, 0.0, 1.0)

        fig = plt.figure(figsize=(14, 12))
        left_margin = 0.22
        bottom_margin = 0.24
        heatmap_width = 0.60
        heatmap_height = 0.62
        ax = fig.add_axes([left_margin, bottom_margin, heatmap_width, heatmap_height])

        im = ax.imshow(similarity_matrix, cmap='RdBu_r', vmin=0, vmax=1, aspect='auto')
        cbar = plt.colorbar(im, ax=ax, label='Trust Similarity (0=blue/cold, 1=red/warm)', fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)

        for _, end, _, _ in group_bounds:
            if end < n_show:
                ax.axhline(end - 0.5, color='black', linewidth=1.5)
                ax.axvline(end - 0.5, color='black', linewidth=1.5)

        tick_step = max(1, n_show // 15)
        ticks = list(range(0, n_show, tick_step))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(shown_indices[i]) for i in ticks], rotation=90, fontsize=7)
        ax.set_yticklabels([str(shown_indices[i]) for i in ticks], fontsize=7)
        ax.tick_params(axis='x', pad=18)
        ax.tick_params(axis='y', pad=18)

        TrustNetworkPlotter._draw_strips_and_legend(
            ax, fig, group_bounds, n_show,
            left_margin, bottom_margin, heatmap_width, heatmap_height
        )

        ax.set_title(f'{scenario_name} - Device Trust Network (Sample)\n'
                     f'Snapshot: final time step (t={trust_evolution.shape[0]-1}), '
                     f'grouped by device type + infrastructure state',
                     fontsize=13, fontweight='bold', pad=25)
        ax.set_xlabel('Device Index', fontsize=12)
        ax.set_ylabel('Device Index', fontsize=12)
        ax.xaxis.set_label_coords(0.5, -0.18)
        ax.yaxis.set_label_coords(-0.22, 0.5)

        plt.savefig(f"{output_dir}/trust_network.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved trust network plot (sample) to {output_dir}/trust_network.png")

    @staticmethod
    def plot_trust_network_all_devices(trust_evolution: np.ndarray,
                                       normal_indices: np.ndarray,
                                       malfunctioning_indices: np.ndarray,
                                       adversary_indices: np.ndarray,
                                       num_devices: int,
                                       output_dir: str,
                                       scenario_name: str,
                                       infrastructure_trust: Dict[str, np.ndarray] = None,
                                       device_paths: Dict[str, np.ndarray] = None,
                                       infrastructure_data: Dict = None) -> None:
        """
        Plot device-to-device trust similarity network for ALL devices,
        grouped by (device_class, infra_class) when infra context is available.
        """
        final_trust = trust_evolution[-1]

        diff_matrix = np.abs(final_trust[:, np.newaxis] - final_trust[np.newaxis, :])
        similarity_matrix = np.clip(1.0 - diff_matrix, 0.0, 1.0)

        normal_set = set(np.asarray(normal_indices, dtype=int).tolist() if normal_indices is not None else [])
        malf_set = set(np.asarray(malfunctioning_indices, dtype=int).tolist() if malfunctioning_indices is not None else [])
        adv_set = set(np.asarray(adversary_indices, dtype=int).tolist() if adversary_indices is not None else [])

        total_n = num_devices if num_devices is not None else similarity_matrix.shape[0]
        class_union = normal_set | malf_set | adv_set
        all_indices = sorted([i for i in class_union if 0 <= i < total_n]) if class_union else list(range(total_n))

        infra_classes, _ = TrustNetworkPlotter._get_device_infra_classes(
            total_n, infrastructure_trust, device_paths, infrastructure_data
        )
        shown_indices, group_bounds = TrustNetworkPlotter._build_device_groups(
            all_indices, normal_set, malf_set, adv_set, infra_classes
        )
        if not shown_indices:
            shown_indices = all_indices
            group_bounds = [(0, len(shown_indices), 'normal', 'normal')]
        n_show = len(shown_indices)

        similarity_matrix = similarity_matrix[np.ix_(shown_indices, shown_indices)]

        fig = plt.figure(figsize=(14, 12))
        left_margin = 0.22
        bottom_margin = 0.24
        heatmap_width = 0.60
        heatmap_height = 0.62
        ax = fig.add_axes([left_margin, bottom_margin, heatmap_width, heatmap_height])

        im = ax.imshow(similarity_matrix, cmap='RdBu_r', vmin=0, vmax=1, aspect='auto')
        cbar = plt.colorbar(im, ax=ax, label='Trust Similarity (0=blue/cold, 1=red/warm)', fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)

        for _, end, _, _ in group_bounds:
            if end < n_show:
                ax.axhline(end - 0.5, color='black', linewidth=1.5)
                ax.axvline(end - 0.5, color='black', linewidth=1.5)

        tick_step = max(1, n_show // 15)
        ticks = list(range(0, n_show, tick_step))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(shown_indices[i]) for i in ticks], rotation=90, fontsize=7)
        ax.set_yticklabels([str(shown_indices[i]) for i in ticks], fontsize=7)
        ax.tick_params(axis='x', pad=18)
        ax.tick_params(axis='y', pad=18)

        TrustNetworkPlotter._draw_strips_and_legend(
            ax, fig, group_bounds, n_show,
            left_margin, bottom_margin, heatmap_width, heatmap_height
        )

        ax.set_xlabel('Device Index', fontsize=12)
        ax.set_ylabel('Device Index', fontsize=12)
        ax.xaxis.set_label_coords(0.5, -0.18)
        ax.yaxis.set_label_coords(-0.22, 0.5)
        ax.set_title(f'{scenario_name} - Device Trust Network (All Devices)\n'
                     f'Snapshot: final time step (t={trust_evolution.shape[0]-1}), '
                     f'grouped by device type + infrastructure state',
                     fontsize=13, fontweight='bold', pad=25)

        plt.savefig(f"{output_dir}/trust_network_all_devices.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved trust network plot (all devices) to {output_dir}/trust_network_all_devices.png")

    # ------------------------------------------------------------------
    # Device-to-Infrastructure Trust Visualizations
    # ------------------------------------------------------------------

    @staticmethod
    def plot_device_to_infrastructure_trust_similarity(
        device_trust: np.ndarray,
        infrastructure_trust: Dict[str, np.ndarray],
        device_paths: Dict[str, np.ndarray],
        normal_indices: np.ndarray,
        malfunctioning_indices: np.ndarray,
        adversary_indices: np.ndarray = None,
        output_dir: str = ".",
        scenario_name: str = "Scenario",
        infrastructure_data: Dict = None,
    ) -> None:
        """
        Plot device-to-infrastructure trust similarity heatmap (device rows, infra component columns).
        Rows: devices grouped by (device_class, infra_class) in 6-group order.
        Columns: infrastructure components grouped by component state (normal, failed).
        """
        if device_trust is None or len(device_trust) == 0:
            return

        dt = np.asarray(device_trust)
        n_total = dt.shape[1] if dt.ndim == 2 else dt.shape[0] if dt.ndim == 1 else 0

        normal_set = set(np.asarray(normal_indices, dtype=int).tolist() if normal_indices is not None else [])
        malf_set = set(np.asarray(malfunctioning_indices, dtype=int).tolist() if malfunctioning_indices is not None else [])
        adv_set = set(np.asarray(adversary_indices, dtype=int).tolist() if adversary_indices is not None else [])

        if isinstance(infrastructure_data, dict) and not device_paths:
            device_paths = infrastructure_data.get('device_paths', {}) or {}
        device_paths = device_paths or {}

        comp_trust = TrustNetworkPlotter._normalize_infrastructure_trust(infrastructure_trust, infrastructure_data)
        infra_classes, _ = TrustNetworkPlotter._get_device_infra_classes(
            n_total, comp_trust, device_paths, infrastructure_data
        )
        device_indices = list(range(n_total))
        ordered_devices, group_bounds = TrustNetworkPlotter._build_device_groups(
            device_indices, normal_set, malf_set, adv_set, infra_classes
        )

        # Component class and ordering (normal then failed)
        comp_class = {}
        all_components = []
        for layer in ['radio', 'mec', 'cloud', 'wan']:
            arr = comp_trust.get(layer)
            if arr is None:
                continue
            arr = np.asarray(arr).reshape(-1)
            for i in range(len(arr)):
                all_components.append((layer, i))
                comp_class[(layer, i)] = 'failed' if float(arr[i]) < 0.5 else 'normal'

        normal_comps = [(layer, i) for (layer, i) in all_components if comp_class.get((layer, i)) == 'normal']
        failed_comps = [(layer, i) for (layer, i) in all_components if comp_class.get((layer, i)) == 'failed']
        ordered_comps = normal_comps + failed_comps

        n_dev = len(ordered_devices)
        n_comp = len(ordered_comps)
        sim_matrix = np.full((n_dev, n_comp), np.nan)

        if dt.ndim == 2 and dt.shape[0] != n_total and dt.shape[1] == n_total:
            dt = dt.T

        def dev_final(d):
            if dt.ndim == 1:
                return float(dt[d])
            return float(dt[d, -1])

        for i, d in enumerate(ordered_devices):
            d_val = dev_final(d)
            for j, (layer, comp_idx) in enumerate(ordered_comps):
                paths = device_paths.get(layer, None)
                if paths is not None and d < len(paths):
                    try:
                        if int(paths[d]) == int(comp_idx):
                            c_val = float(comp_trust[layer][comp_idx])
                            sim_matrix[i, j] = 1.0 - abs(d_val - c_val)
                    except Exception:
                        pass

        # Create figure - taller height to make device-infra cells visible as filled rectangles
        fig = plt.figure(figsize=(14, 30))
        
        # Main heatmap axis - leave space for strips, ticks, labels, and legend
        left_margin = 0.22
        bottom_margin = 0.26
        heatmap_width = 0.58
        heatmap_height = 0.60
        ax = fig.add_axes([left_margin, bottom_margin, heatmap_width, heatmap_height])
        
        masked = np.ma.masked_invalid(sim_matrix)
        im = ax.imshow(masked, cmap='RdBu_r', vmin=0, vmax=1, aspect='auto')
        cbar = plt.colorbar(im, ax=ax,
                            label='Device-Infrastructure Trust Similarity\n(0=blue/dissimilar, 1=red/similar)',
                            fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=9)

        # Draw panel divider lines for devices
        for start, end, dev_cls, infra_cls in group_bounds:
            if end < n_dev:
                ax.axhline(end - 0.5, color='black', linewidth=1.0)
        # Draw panel divider for infrastructure (normal vs failed)
        if len(normal_comps) > 0 and len(failed_comps) > 0:
            ax.axvline(len(normal_comps) - 0.5, color='black', linewidth=1.0)

        # Tick labels
        tick_step_d = max(1, n_dev // 12)
        tick_step_c = max(1, n_comp // 12)
        d_ticks = list(range(0, n_dev, tick_step_d))
        c_ticks = list(range(0, n_comp, tick_step_c))
        ax.set_xticks(c_ticks)
        ax.set_yticks(d_ticks)
        ax.set_xticklabels([f"{ordered_comps[i][0][:3]}{ordered_comps[i][1]}" for i in c_ticks], rotation=90, fontsize=7)
        ax.set_yticklabels([str(ordered_devices[i]) for i in d_ticks], fontsize=7)
        ax.tick_params(axis='x', pad=18)
        ax.tick_params(axis='y', pad=18)

        # ============================================================
        # DRAW STRIPS FOR DEVICE-TO-INFRASTRUCTURE (rectangular matrix)
        # ============================================================
        strip_width = 0.012   # width in axes coordinates (0-1)
        strip_gap = 0.005     # gap between strips in axes coordinates
        device_offset = 2 * strip_width + 2 * strip_gap
        infra_offset = strip_width + strip_gap

        # DEVICE STATE colors (outer strips): Green=Normal, Orange=Malfunctioning, Red=Adversary
        DEVICE_COLORS = {
            'normal':       '#2ca02c',
            'malfunctioning': '#ff7f0e',
            'adversary':    '#d62728',
        }

        # INFRASTRUCTURE STATE colors (inner strips): Black=Normal, Gray=Failed
        INFRA_COLORS = {
            'normal':  'black',
            'failed':  'gray',
        }

        # --- Y-axis strips: Device groups (device state + infra state) ---
        for start, end, dev_cls, infra_cls in group_bounds:
            fraction = (end - start) / n_dev
            y_start = 1 - end / n_dev

            dev_color = DEVICE_COLORS.get(dev_cls, '#cccccc')
            infra_color = INFRA_COLORS.get(infra_cls, '#cccccc')

            # Y strips: x fixed in axes coords (left of heatmap), y spans group range
            # DEVICE STATE (outer)
            rect_y_dev = mpatches.Rectangle(
                (-device_offset, y_start), strip_width, fraction,
                transform=ax.transAxes,
                facecolor=dev_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_y_dev)

            # INFRA STATE (inner)
            rect_y_inf = mpatches.Rectangle(
                (-infra_offset, y_start), strip_width, fraction,
                transform=ax.transAxes,
                facecolor=infra_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_y_inf)

        # --- X-axis strips: Infrastructure groups (normal infra + failed infra) ---
        n_comp = len(ordered_comps)
        if len(normal_comps) > 0:
            fraction = len(normal_comps) / n_comp
            x_start = 0
            infra_color = INFRA_COLORS['normal']  # black

            # INFRA STATE only (no device state on X for device-to-infra)
            rect_x_inf = mpatches.Rectangle(
                (x_start, -infra_offset), fraction, strip_width,
                transform=ax.transAxes,
                facecolor=infra_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_x_inf)

        if len(failed_comps) > 0:
            fraction = len(failed_comps) / n_comp
            x_start = len(normal_comps) / n_comp
            infra_color = INFRA_COLORS['failed']  # gray

            rect_x_inf = mpatches.Rectangle(
                (x_start, -infra_offset), fraction, strip_width,
                transform=ax.transAxes,
                facecolor=infra_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_x_inf)

        # --- Y-axis group labels (left of outer device strip, clear of ticks) ---
        y_label_x_fig = left_margin - device_offset - 0.04
        for start, end, dev_cls, infra_cls in group_bounds:
            if n_dev <= 0:
                continue
            mid = (start + end) / 2 / n_dev
            y_pos_fig = bottom_margin + heatmap_height * (1 - mid)
            label = f'{dev_cls.upper()}\n+ {infra_cls.upper()}_INFRA\n({end-start})'
            fig.text(y_label_x_fig, y_pos_fig, label,
                    ha='right', va='center', color='black', fontweight='bold', fontsize=10,
                    transform=fig.transFigure, clip_on=False)
        
        # --- X-axis group labels (below infra strip, clear of tick labels) ---
        x_label_y_fig = bottom_margin - infra_offset - 0.055
        if len(normal_comps) > 0 and n_comp > 0:
            mid = len(normal_comps) / 2 / n_comp
            label = f'NORM_INF ({len(normal_comps)})'
            fig.text(left_margin + heatmap_width * mid, x_label_y_fig, label,
                    ha='center', va='top', color='black', fontweight='bold', fontsize=9,
                    transform=fig.transFigure, clip_on=False)
        if len(failed_comps) > 0 and n_comp > 0:
            mid = (len(normal_comps) + len(failed_comps) / 2) / n_comp
            label = f'FAIL_INF ({len(failed_comps)})'
            fig.text(left_margin + heatmap_width * mid, x_label_y_fig, label,
                    ha='center', va='top', color='gray', fontweight='bold', fontsize=9,
                    transform=fig.transFigure, clip_on=False)
        
        # Legend placed outside heatmap (right side) to avoid overlaying.
        # Only classes that actually occur in this run are listed.
        legend_handles = TrustNetworkPlotter._build_strip_legend_handles(group_bounds)
        if legend_handles:
            fig.legend(handles=legend_handles, title='Strip colors',
                       loc='upper left', bbox_to_anchor=(left_margin + heatmap_width + 0.06, bottom_margin + heatmap_height),
                       frameon=False, fontsize=9, title_fontsize=10,
                       handlelength=1.2, handleheight=1.0, labelspacing=0.8)
        
        ax.set_xlabel('Infrastructure Component (layer+id)', fontsize=12)
        ax.set_ylabel('Device Index (grouped by device type + infra type)', fontsize=12)
        plt.title(f'{scenario_name} - Device-to-Infrastructure Trust Correlation\n'
                  f'Snapshot: final time step, similarity = 1 - |device_trust - infra_trust|',
                  fontsize=13, fontweight='bold')
        
        plt.savefig(f"{output_dir}/device_to_infrastructure_trust_similarity.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved device-to-infrastructure trust similarity plot to {output_dir}/device_to_infrastructure_trust_similarity.png")

    @staticmethod
    def plot_device_to_device_trust_similarity(
        device_trust: np.ndarray,
        infrastructure_trust: Dict[str, np.ndarray],
        device_paths: Dict[str, np.ndarray],
        normal_indices: np.ndarray,
        malfunctioning_indices: np.ndarray,
        adversary_indices: np.ndarray = None,
        output_dir: str = ".",
        scenario_name: str = "Scenario",
        infrastructure_data: Dict = None,
    ) -> None:
        """
        Plot device-to-device trust similarity heatmap grouped by (device_class, infra_class).
        Groups: 6 categories (normal/malfunctioning/adversary x normal/failed infrastructure).
        """
        if device_trust is None or len(device_trust) == 0:
            return

        dt = np.asarray(device_trust)
        n_total = dt.shape[1] if dt.ndim == 2 else dt.shape[0] if dt.ndim == 1 else 0

        normal_set = set(np.asarray(normal_indices, dtype=int).tolist() if normal_indices is not None else [])
        malf_set = set(np.asarray(malfunctioning_indices, dtype=int).tolist() if malfunctioning_indices is not None else [])
        adv_set = set(np.asarray(adversary_indices, dtype=int).tolist() if adversary_indices is not None else [])

        if isinstance(infrastructure_data, dict) and not device_paths:
            device_paths = infrastructure_data.get('device_paths', {}) or {}
        device_paths = device_paths or {}

        infra_classes, _ = TrustNetworkPlotter._get_device_infra_classes(
            n_total, infrastructure_trust, device_paths, infrastructure_data
        )
        device_indices = list(range(n_total))
        ordered_devices, group_bounds = TrustNetworkPlotter._build_device_groups(
            device_indices, normal_set, malf_set, adv_set, infra_classes
        )

        # Build similarity matrix (device-to-device) using final trust
        n_dev = len(ordered_devices)
        sim_matrix = np.full((n_dev, n_dev), np.nan)
        if dt.ndim == 2 and dt.shape[0] != n_total and dt.shape[1] == n_total:
            dt = dt.T
        for i, d1 in enumerate(ordered_devices):
            v1 = float(dt[d1, -1]) if dt.ndim == 2 else float(dt[d1])
            for j, d2 in enumerate(ordered_devices):
                v2 = float(dt[d2, -1]) if dt.ndim == 2 else float(dt[d2])
                sim_matrix[i, j] = 1.0 - abs(v1 - v2)

        # Create figure
        fig = plt.figure(figsize=(14, 12))
        
        # Main heatmap axis - leave space for strips, ticks, labels, and legend
        left_margin = 0.22
        bottom_margin = 0.24
        heatmap_width = 0.60
        heatmap_height = 0.62
        ax = fig.add_axes([left_margin, bottom_margin, heatmap_width, heatmap_height])
        
        masked = np.ma.masked_invalid(sim_matrix)
        im = ax.imshow(masked, cmap='RdBu_r', vmin=0, vmax=1, aspect='auto')
        cbar = plt.colorbar(im, ax=ax,
                            label='Device-to-Device Trust Similarity\n(0=blue/cold, 1=red/warm)',
                            fraction=0.046, pad=0.02)

        # Draw panel divider lines
        for start, end, dev_cls, infra_cls in group_bounds:
            if end < n_dev:
                ax.axhline(end - 0.5, color='black', linewidth=1.0)
                ax.axvline(end - 0.5, color='black', linewidth=1.0)

        # Tick labels
        tick_step = max(1, n_dev // 15)
        ticks = list(range(0, n_dev, tick_step))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(ordered_devices[i]) for i in ticks], rotation=90, fontsize=7)
        ax.set_yticklabels([str(ordered_devices[i]) for i in ticks], fontsize=7)
        ax.tick_params(axis='x', pad=18)
        ax.tick_params(axis='y', pad=18)

        # Use shared strip and legend drawing
        TrustNetworkPlotter._draw_strips_and_legend(
            ax, fig, group_bounds, n_dev,
            left_margin, bottom_margin, heatmap_width, heatmap_height
        )

        ax.set_xlabel('Device Index (grouped by device type + infra type)', fontsize=12)
        ax.set_ylabel('Device Index (grouped by device type + infra type)', fontsize=12)
        ax.xaxis.set_label_coords(0.5, -0.18)
        ax.yaxis.set_label_coords(-0.22, 0.5)
        
        plt.title(f'{scenario_name} - Device-to-Device Trust Similarity by (Device Type, Infra Type)\n'
                  f'Snapshot: final time step, similarity = 1 - |trust_i - trust_j|',
                  fontsize=13, fontweight='bold', pad=25)
        
        plt.savefig(f"{output_dir}/device_to_device_trust_similarity.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved device-to-device trust similarity plot to {output_dir}/device_to_device_trust_similarity.png")

    # ------------------------------------------------------------------
    # Shared strip and legend drawing utility
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_strips_and_legend(
        ax: plt.Axes,
        fig: plt.Figure,
        group_bounds: list,
        n: int,
        left_margin: float = 0.16,
        bottom_margin: float = 0.16,
        heatmap_width: float = 0.70,
        heatmap_height: float = 0.70,
    ) -> None:
        """
        Draw dual strips (device state + infra state) and legend on heatmap axes.
        
        Args:
            ax: Heatmap axes
            fig: Figure
            group_bounds: List of (start, end, dev_cls, infra_cls)
            n: Total number of items (for strip positioning)
            left_margin, bottom_margin, heatmap_width, heatmap_height: Figure layout params
        """
        # ============================================================
        # DRAW STRIPS AS PATCHES ON HEATMAP AXIS USING ax.transAxes
        # ============================================================
        strip_width = 0.012   # width in axes coordinates (0-1)
        strip_gap = 0.005     # gap between strips in axes coordinates
        device_offset = 2 * strip_width + 2 * strip_gap
        infra_offset = strip_width + strip_gap

        # DEVICE STATE colors (outer strips): Green=Normal, Orange=Malfunctioning, Red=Adversary
        DEVICE_COLORS = {
            'normal':       '#2ca02c',
            'malfunctioning': '#ff7f0e',
            'adversary':    '#d62728',
        }

        # INFRASTRUCTURE STATE colors (inner strips): Black=Normal, Gray=Failed
        INFRA_COLORS = {
            'normal':  'black',
            'failed':  'gray',
        }

        for start, end, dev_cls, infra_cls in group_bounds:
            fraction = (end - start) / n
            y_start = 1 - end / n
            x_start = start / n

            dev_color = DEVICE_COLORS.get(dev_cls, '#cccccc')
            infra_color = INFRA_COLORS.get(infra_cls, '#cccccc')

            # Y strips: x fixed in axes coords (left of heatmap), y spans group range
            # DEVICE STATE (outer)
            rect_y_dev = mpatches.Rectangle(
                (-device_offset, y_start), strip_width, fraction,
                transform=ax.transAxes,
                facecolor=dev_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_y_dev)

            # INFRA STATE (inner)
            rect_y_inf = mpatches.Rectangle(
                (-infra_offset, y_start), strip_width, fraction,
                transform=ax.transAxes,
                facecolor=infra_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_y_inf)

            # X strips: x spans group range, y fixed in axes coords (below heatmap)
            # DEVICE STATE (outer)
            rect_x_dev = mpatches.Rectangle(
                (x_start, -device_offset), fraction, strip_width,
                transform=ax.transAxes,
                facecolor=dev_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_x_dev)

            # INFRA STATE (inner)
            rect_x_inf = mpatches.Rectangle(
                (x_start, -infra_offset), fraction, strip_width,
                transform=ax.transAxes,
                facecolor=infra_color, alpha=0.8, edgecolor='none',
                clip_on=False, zorder=5
            )
            ax.add_patch(rect_x_inf)
        
        # Group labels - positioned outside strips and tick labels (figure coordinates)
        # Y labels (left of outer device strip)
        y_label_x_fig = left_margin - device_offset - 0.035
        for start, end, dev_cls, infra_cls in group_bounds:
            if n <= 0:
                continue
            mid = (start + end) / 2 / n
            y_pos_fig = bottom_margin + heatmap_height * (1 - mid)
            label = f'{dev_cls.upper()}\n+ {infra_cls.upper()}_INFRA\n({end-start})'
            fig.text(y_label_x_fig, y_pos_fig, label,
                    ha='right', va='center', color='black', fontweight='bold', fontsize=10,
                    transform=fig.transFigure, clip_on=False)
        
        # X labels (below outer device strip)
        x_label_y_fig = bottom_margin - device_offset - 0.045
        for start, end, dev_cls, infra_cls in group_bounds:
            if n <= 0:
                continue
            mid = (start + end) / 2 / n
            label = f'{dev_cls[:4].upper()}+{infra_cls[:4].upper()}_INF ({end-start})'
            fig.text(left_margin + heatmap_width * mid, x_label_y_fig, label,
                    ha='center', va='top', color='black', fontweight='bold', fontsize=9,
                    transform=fig.transFigure, clip_on=False)
        
        # Legend placed outside heatmap (right side) to avoid overlaying strips/labels.
        # Only device/infrastructure classes that actually occur in this run are listed.
        legend_handles = TrustNetworkPlotter._build_strip_legend_handles(group_bounds)
        if legend_handles:
            fig.legend(handles=legend_handles, title='Strip colors',
                       loc='upper left', bbox_to_anchor=(left_margin + heatmap_width + 0.06, bottom_margin + heatmap_height),
                       frameon=False, fontsize=9, title_fontsize=10,
                       handlelength=1.2, handleheight=1.0, labelspacing=0.8)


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
        ax2.set_xlabel('Trust Drop (t=0 to t=end)', fontsize=10)
        ax2.set_ylabel('Count', fontsize=10)
        ax2.set_title('Trust Drop Distribution', fontsize=11, fontweight='bold', pad=10)
        ax2.legend(fontsize=9, framealpha=0.9)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # Panel 3: Malfunction Likelihood Score
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(malfunction_likelihood[normal_indices], bins=25, alpha=0.7, color='green',
                label='Normal', edgecolor='darkgreen', linewidth=0.8)
        if len(malfunctioning_indices) > 0:
            ax3.hist(malfunction_likelihood[malfunctioning_indices], bins=20, alpha=0.8,
                    color='orange', label='Malfunctioning',
                    edgecolor='darkorange', linewidth=0.8)
        ax3.set_xlabel('Malfunction Likelihood Score', fontsize=10)
        ax3.set_ylabel('Count', fontsize=10)
        ax3.set_title('Composite Malfunction Likelihood', fontsize=11, fontweight='bold', pad=10)
        ax3.legend(fontsize=9, framealpha=0.9)
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # Panel 4: Trust Evolution - Normal Devices
        ax4 = fig.add_subplot(gs[1, 0])
        for i in normal_indices[:min(10, len(normal_indices))]:
            ax4.plot(trust_evolution[:, i], 'g-', alpha=0.4, linewidth=0.8)
        ax4.set_xlabel('Time Step', fontsize=10)
        ax4.set_ylabel('Trust', fontsize=10)
        ax4.set_title('Normal Devices: Trust Evolution', fontsize=11, fontweight='bold', pad=10)
        ax4.grid(True, alpha=0.3, linestyle='--')
        ax4.set_ylim(0, 1)
        
        # Panel 5: Trust Evolution - Malfunctioning Devices
        ax5 = fig.add_subplot(gs[1, 1])
        if len(malfunctioning_indices) > 0:
            for i in malfunctioning_indices[:min(10, len(malfunctioning_indices))]:
                ax5.plot(trust_evolution[:, i], 'orange', alpha=0.7, linewidth=1.0)
            ax5.set_title('Malfunctioning Devices: Trust Evolution', fontsize=11, fontweight='bold', pad=10)
        else:
            ax5.text(0.5, 0.5, 'No malfunctioning devices', ha='center', va='center',
                    fontsize=12, transform=ax5.transAxes)
            ax5.set_title('Malfunctioning Devices: Trust Evolution', fontsize=11, fontweight='bold', pad=10)
        ax5.set_xlabel('Time Step', fontsize=10)
        ax5.set_ylabel('Trust', fontsize=10)
        ax5.grid(True, alpha=0.3, linestyle='--')
        ax5.set_ylim(0, 1)
        
        # Panel 6: Malfunction Likelihood Ranking
        ax6 = fig.add_subplot(gs[1, 2])
        sorted_indices = np.argsort(malfunction_likelihood)[::-1]
        colors = ['orange' if i in malfunctioning_indices else 'green' for i in sorted_indices]
        ax6.barh(range(len(sorted_indices)), malfunction_likelihood[sorted_indices],
                color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax6.set_yticks(range(len(sorted_indices)))
        ax6.set_yticklabels([f'Device {i}' for i in sorted_indices], fontsize=8)
        ax6.set_xlabel('Malfunction Likelihood', fontsize=10)
        ax6.set_title('Device Ranking by Malfunction Likelihood', fontsize=11, fontweight='bold', pad=10)
        ax6.grid(True, alpha=0.3, linestyle='--', axis='x')
        
        plt.tight_layout()
        out_path = os.path.join(output_dir, 'malfunction_triage_panel.png')
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved malfunction triage panel to {out_path}")
