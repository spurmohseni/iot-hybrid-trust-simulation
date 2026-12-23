"""
Common visualization plots shared across scenarios.
Extracted from scenario files to reduce duplication.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Dict, Any
from utils.logging_config import get_logger

logger = get_logger('Visualization')


def create_empty_data_placeholder(ax, message: str = "No data available", 
                                  title: str = None, 
                                  fontsize: int = 12,
                                  style: str = 'italic',
                                  color: str = 'gray') -> None:
    """
    Create a standardized empty data placeholder plot.
    
    Args:
        ax: Matplotlib axis object
        message: Message to display (default: "No data available")
        title: Optional title for the plot
        fontsize: Font size for the message
        style: Text style ('italic', 'normal', 'bold')
        color: Text color
    """
    ax.text(0.5, 0.5, message, 
            ha='center', va='center', 
            transform=ax.transAxes,
            fontsize=fontsize,
            style=style,
            color=color)
    if title:
        ax.set_title(title, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    logger.debug(f"Created empty data placeholder: {message}")


def validate_plotting_data(data: Any, data_name: str, 
                           required_shape: Optional[tuple] = None,
                           allow_empty: bool = False,
                           check_indices: bool = False,
                           max_index: Optional[int] = None) -> bool:
    """
    Validate data before plotting with standardized error handling.
    
    Args:
        data: Data to validate (numpy array, list, dict, etc.)
        data_name: Name of data for logging
        required_shape: Optional required shape (time_steps, devices) or None
        allow_empty: Whether empty data is allowed
        check_indices: Whether to validate indices (for device type indices)
        max_index: Maximum valid index value (for index validation)
        
    Returns:
        True if data is valid, False otherwise
    """
    if data is None:
        logger.warning(f"⚠️ {data_name} is None")
        return False
    
    if isinstance(data, np.ndarray):
        if data.size == 0:
            if not allow_empty:
                logger.warning(f"⚠️ {data_name} is empty array")
                return False
            return True  # Empty is allowed
        
        # Check for NaN/Inf
        nan_count = np.sum(np.isnan(data))
        inf_count = np.sum(np.isinf(data))
        if nan_count > 0:
            logger.warning(f"⚠️ {data_name} contains {nan_count} NaN values ({nan_count/data.size*100:.1f}%)")
        if inf_count > 0:
            logger.warning(f"⚠️ {data_name} contains {inf_count} Inf values ({inf_count/data.size*100:.1f}%)")
        
        # Check shape if required
        if required_shape is not None and data.shape != required_shape:
            logger.warning(f"⚠️ {data_name} shape mismatch: got {data.shape}, expected {required_shape}")
        
        # Validate indices if requested
        if check_indices:
            if data.dtype in (np.int32, np.int64, int):
                if np.any(data < 0):
                    logger.warning(f"⚠️ {data_name} contains negative indices")
                if max_index is not None and np.any(data >= max_index):
                    logger.warning(f"⚠️ {data_name} contains out-of-bounds indices (max: {max_index})")
                if len(data) != len(np.unique(data)):
                    logger.warning(f"⚠️ {data_name} contains duplicate indices")
    
    elif isinstance(data, (list, tuple)):
        if len(data) == 0:
            if not allow_empty:
                logger.warning(f"⚠️ {data_name} is empty list/tuple")
                return False
            return True
        
        # Convert to array for validation if numeric
        try:
            arr = np.array(data)
            if arr.dtype in (np.int32, np.int64, int, np.float32, np.float64, float):
                return validate_plotting_data(arr, data_name, required_shape, allow_empty, check_indices, max_index)
        except (ValueError, TypeError):
            pass  # Not numeric, skip array validation
    
    elif isinstance(data, dict):
        if len(data) == 0:
            if not allow_empty:
                logger.warning(f"⚠️ {data_name} is empty dict")
                return False
            return True
        
        # Validate each value in dict
        for key, value in data.items():
            validate_plotting_data(value, f"{data_name}.{key}", allow_empty=True)
    
    return True


def validate_device_indices(indices: np.ndarray, data_name: str, num_devices: int) -> bool:
    """
    Validate device type indices (normal, malfunctioning, adversary, etc.).
    
    Args:
        indices: Array of device indices
        data_name: Name of indices for logging
        num_devices: Total number of devices
        
    Returns:
        True if valid, False otherwise
    """
    if indices is None or len(indices) == 0:
        return True  # Empty indices are allowed
    
    indices = np.array(indices) if not isinstance(indices, np.ndarray) else indices
    
    # Check for valid range
    if np.any(indices < 0):
        logger.error(f"❌ {data_name} contains negative indices")
        return False
    
    if np.any(indices >= num_devices):
        logger.error(f"❌ {data_name} contains out-of-bounds indices (max: {num_devices-1})")
        return False
    
    # Check for duplicates
    if len(indices) != len(np.unique(indices)):
        logger.warning(f"⚠️ {data_name} contains duplicate indices")
        return False
    
    return True


def plot_trust_evolution_base(trust_evolution: np.ndarray, 
                               normal_indices: np.ndarray,
                               malfunctioning_indices: np.ndarray,
                               adversary_indices: np.ndarray,
                               output_dir: str,
                               scenario_name: str,
                               title_suffix: str = "") -> None:
    """
    Base trust evolution plot shared across scenarios.
    
    Args:
        trust_evolution: Array of shape (time_steps, num_devices)
        normal_indices: Array of normal device indices
        malfunctioning_indices: Array of malfunctioning device indices
        adversary_indices: Array of adversary device indices
        output_dir: Output directory for saving plot
        scenario_name: Scenario name (e.g., "S1", "S4")
        title_suffix: Additional title suffix
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    if trust_evolution is None or trust_evolution.size == 0:
        ax.text(0.5, 0.5, "No trust evolution data available", 
                ha='center', va='center', transform=ax.transAxes)
        logger.warning("plot_trust_evolution_base: No trust evolution data.")
        plt.close(fig)
        return
    
    # Apply smoothing using a rolling average
    smoothing_window = 5
    df_trust = pd.DataFrame(trust_evolution)
    smoothed_trust_data = df_trust.rolling(window=smoothing_window, center=True, min_periods=1).mean().values

    max_n_normals = min(10, len(normal_indices))
    max_n_malfs = min(5, len(malfunctioning_indices))
    max_n_advs = min(5, len(adversary_indices))

    # Plot normal devices (green)
    for idx in normal_indices[:max_n_normals]:
        ax.plot(smoothed_trust_data[:, idx], color='green', alpha=0.7, linewidth=1.1, 
               label='Normal' if idx==normal_indices[0] else None)
    
    # Plot malfunctioning devices (orange)
    for idx in malfunctioning_indices[:max_n_malfs]:
        ax.plot(smoothed_trust_data[:, idx], color='orange', alpha=0.8, linewidth=1.5, 
               linestyle='--', label='Malfunctioning' if idx==malfunctioning_indices[0] else None)
    
    # Plot adversary devices (red)
    for iadv, idx in enumerate(adversary_indices[:max_n_advs]):
        ax.plot(smoothed_trust_data[:, idx], color='red', alpha=0.7, linewidth=1.8, 
               linestyle='-', label='Adversary' if iadv==0 else None)

    # If only one class is present, plot dummy for legend
    class_counts = [max_n_normals, max_n_malfs, max_n_advs]
    if sum(x>0 for x in class_counts) == 1:
        if max_n_normals > 0:
            ax.plot([], [], color='green', alpha=0.7, label='Normal')
        elif max_n_malfs > 0:
            ax.plot([], [], color='orange', alpha=0.8, linestyle='--', label='Malfunctioning')
        elif max_n_advs > 0:
            ax.plot([], [], color='red', alpha=0.7, label='Adversary')

    # Uncertainty band (10–90% quantiles) and mean across devices
    if trust_evolution is not None and trust_evolution.size > 0:
        mean_series = smoothed_trust_data.mean(axis=1)
        q10 = np.percentile(smoothed_trust_data, 10, axis=1)
        q90 = np.percentile(smoothed_trust_data, 90, axis=1)
        ax.plot(mean_series, color='black', linewidth=2, label='Mean Trust')
        ax.fill_between(range(len(mean_series)), q10, q90, color='gray', alpha=0.2, label='10–90% band')

    ax.set_xlabel('Time Steps')
    ax.set_ylabel('Trust Value')
    ax.set_title(f'{scenario_name} - Smoothed Trust Evolution{title_suffix}')
    ax.grid(True, alpha=0.3)
    
    # Improve legend
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.25, 1.02), title="Legend")
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(f"{output_dir}/trust_evolution.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Saved trust evolution plot to {output_dir}/trust_evolution.png")


def plot_trust_correlation_base(trust_evolution: np.ndarray,
                                 normal_indices: np.ndarray,
                                 malfunctioning_indices: np.ndarray,
                                 adversary_indices: np.ndarray,
                                 num_devices: int,
                                 output_dir: str,
                                 scenario_name: str) -> None:
    """
    Base trust correlation heatmap shared across scenarios.
    """
    plt.figure(figsize=(10, 8))
    
    if trust_evolution is None or trust_evolution.size == 0:
        logger.warning("plot_trust_correlation_base: No trust evolution data")
        plt.close()
        return
    
    # Calculate correlation matrix for device trust
    trust_corr = np.corrcoef(trust_evolution.T)
    
    # Build shown_indices to include representatives from each type
    max_per_type = 7
    adv_set = set(adversary_indices)
    malf_set = set(malfunctioning_indices)
    
    # Select devices from each type
    adv_selected = sorted(list(adversary_indices[:min(max_per_type, len(adversary_indices))])) if len(adversary_indices) > 0 else []
    malf_selected = sorted(list(malfunctioning_indices[:min(max_per_type, len(malfunctioning_indices))])) if len(malfunctioning_indices) > 0 else []
    normal_selected = sorted(list(normal_indices[:min(max_per_type, len(normal_indices))])) if len(normal_indices) > 0 else []
    
    # If we have space, add more devices up to 20 total
    all_indices = list(range(num_devices))
    selected_set = set(adv_selected + malf_selected + normal_selected)
    remaining_indices = [i for i in all_indices if i not in selected_set]
    remaining_slots = max(0, 20 - len(selected_set))
    
    # Distribute remaining slots proportionally
    if remaining_slots > 0:
        adv_remaining = sorted([i for i in remaining_indices if i in adv_set])
        malf_remaining = sorted([i for i in remaining_indices if i in malf_set])
        normal_remaining = sorted([i for i in remaining_indices if i not in (adv_set | malf_set)])
        
        adv_selected.extend(adv_remaining[:min(remaining_slots // 3, len(adv_remaining))])
        remaining_slots -= len(adv_selected) - min(max_per_type, len(adversary_indices))
        malf_selected.extend(malf_remaining[:min(remaining_slots // 2, len(malf_remaining))])
        remaining_slots -= len(malf_selected) - min(max_per_type, len(malfunctioning_indices))
        normal_selected.extend(normal_remaining[:min(remaining_slots, len(normal_remaining))])
    
    # GROUP BY TYPE: Concatenate (adversaries first, then malfunctioning, then normal)
    shown_indices = adv_selected + malf_selected + normal_selected
    shown_indices = shown_indices[:20]  # Limit to 20 devices
    
    # Create heatmap with selected indices
    trust_corr_subset = trust_corr[np.ix_(shown_indices, shown_indices)]
    ax = sns.heatmap(trust_corr_subset,
                     annot=False, cmap='coolwarm', center=0,
                     square=True, cbar_kws={'label': 'Trust Correlation'})
    
    # Build class-aware tick labels for the shown subset
    adv_set = set(adversary_indices)
    malf_set = set(malfunctioning_indices)
    tick_labels = []
    tick_colors = []
    for i in shown_indices:
        if i in adv_set:
            tick_labels.append(f'A{i}')
            tick_colors.append('red')
        elif i in malf_set:
            tick_labels.append(f'M{i}')
            tick_colors.append('orange')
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
    
    # Add a small legend proxy for classes
    from matplotlib.lines import Line2D
    legend_elems = []
    if len(normal_indices) > 0:
        legend_elems.append(Line2D([0], [0], color='green', lw=0, marker='s', markersize=10, label='Normal (N)'))
    if len(malfunctioning_indices) > 0:
        legend_elems.append(Line2D([0], [0], color='orange', lw=0, marker='s', markersize=10, label='Malfunctioning (M)'))
    if len(adversary_indices) > 0:
        legend_elems.append(Line2D([0], [0], color='red', lw=0, marker='s', markersize=10, label='Adversary (A)'))
    if legend_elems:
        ax.legend(handles=legend_elems, loc='upper right', bbox_to_anchor=(1.35, 1.02), title='Class')
    
    plt.title(f'{scenario_name} - Trust Correlation Matrix\nClass-annotated (A=Adversary, M=Malfunctioning, N=Normal)')
    plt.xlabel('Device (class+id)')
    plt.ylabel('Device (class+id)')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/trust_correlation.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved trust correlation plot to {output_dir}/trust_correlation.png")

