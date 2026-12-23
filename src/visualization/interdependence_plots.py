"""
Trust interdependence visualization plots.
Classes for plotting trust correlation and interdependence analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from typing import Dict, Any
from utils.logging_config import get_logger

logger = get_logger('InterdependenceVisualization')


class TrustInterdependencePlotter:
    """Plot trust interdependence analysis."""
    
    @staticmethod
    def plot_trust_interdependence(trust_interdependence: Dict[str, Any],
                                   num_time_steps: int,
                                   output_dir: str) -> None:
        """
        Plot trust interdependence analysis with enhanced visualizations.
        
        Args:
            trust_interdependence: Dictionary with interdependence metrics
            num_time_steps: Number of time steps
            output_dir: Output directory
        """
        ti = trust_interdependence
        if ti is None:
            logger.info("plot_trust_interdependence: No trust_interdependence data; skipping.")
            return
        
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3, height_ratios=[2, 1])
        
        correlations = ti.get('time_correlations', np.array([]))
        if correlations is None or len(correlations) == 0:
            logger.info("plot_trust_interdependence: Empty correlations; skipping.")
            plt.close()
            return
        
        overall_corr = ti.get('mean_correlation', float(np.mean(correlations)))
        corr_stability = ti.get('correlation_stability', 0.0)
        
        # Main plot: Smoothed correlation with confidence bands
        ax1 = fig.add_subplot(gs[0, :])
        
        # Apply smoothing (sigma=1.0 for correlation - correlation values are noisier than trust values,
        # but reduced from 2.0 for consistency with other diagrams while still providing noise reduction)
        smoothed_corr = gaussian_filter1d(correlations, sigma=1.0)
        
        # Calculate rolling statistics for confidence bands
        window_size = 10
        rolling_mean = np.convolve(correlations, np.ones(window_size)/window_size, mode='same')
        rolling_std = np.array([np.std(correlations[max(0,i-window_size//2):min(len(correlations),i+window_size//2)]) 
                               for i in range(len(correlations))])
        
        time_steps = np.arange(len(correlations))
        
        # Plot raw correlation (light, semi-transparent)
        ax1.plot(time_steps, correlations, 'purple', alpha=0.2, linewidth=0.5,
                label='Raw H-V Correlation')
        
        # Plot smoothed correlation
        ax1.plot(time_steps, smoothed_corr, 'purple', linewidth=2.5,
                label='Smoothed H-V Correlation')
        
        # Add confidence bands
        ax1.fill_between(time_steps, rolling_mean - rolling_std, rolling_mean + rolling_std,
                        alpha=0.2, color='purple', label='±1 Std Dev')
        
        # Horizontal reference lines
        ax1.axhline(y=overall_corr, color='red', linestyle='--', linewidth=2,
                   label=f'Mean Correlation ({overall_corr:.3f})')
        ax1.axhline(y=0, color='gray', linestyle=':', linewidth=1, alpha=0.5,
                   label='Zero Correlation')
        
        # Identify correlation phases
        positive_mask = smoothed_corr > 0
        negative_mask = smoothed_corr < 0
        
        # Highlight positive correlation periods
        for i in range(len(time_steps) - 1):
            if positive_mask[i] and positive_mask[i+1]:
                ax1.axvspan(i, i+1, alpha=0.05, color='green')
        
        # Highlight negative correlation periods
        for i in range(len(time_steps) - 1):
            if negative_mask[i] and negative_mask[i+1]:
                ax1.axvspan(i, i+1, alpha=0.05, color='red')
        
        # Add infrastructure failure pulses (vertical lines)
        pulse_times = {
            'Pulse 1': [25, 27, 30],
            'Pulse 2': [50, 52, 55],
            'Pulse 3': [70, 73, 75]
        }
        
        # Device stress periods (shaded regions)
        stress_periods = [
            (28, 32, '1.5x'),
            (52, 57, '1.5x'),
            (72, 77, '2.0x')
        ]
        
        # Plot infrastructure failures as vertical lines
        colors_pulse = {'Pulse 1': '#FF6B6B', 'Pulse 2': '#4ECDC4', 'Pulse 3': '#95E1D3'}
        for pulse_name, times in pulse_times.items():
            for idx, t in enumerate(times):
                if t < len(correlations):
                    label = pulse_name if idx == 0 else None
                    ax1.axvline(t, color=colors_pulse[pulse_name], linestyle='--', 
                               linewidth=1.5, alpha=0.7, label=label)
        
        # Plot device stress periods as shaded regions
        for start, end, severity in stress_periods:
            if start < len(correlations):
                ax1.axvspan(start, min(end, len(correlations)-1), 
                           alpha=0.15, color='orange', zorder=0)
        
        ax1.set_title('Trust Interdependence Analysis: Horizontal-Vertical Correlation Over Time',
                     fontsize=12, fontweight='bold')
        ax1.set_xlabel('Time Steps', fontsize=11)
        ax1.set_ylabel('Correlation Coefficient', fontsize=11)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='lower right', fontsize=9, ncol=2)
        
        # Adjust vertical range to cover full data with some padding
        y_min = correlations.min()
        y_max = correlations.max()
        y_padding = (y_max - y_min) * 0.1
        ax1.set_ylim([y_min - y_padding, y_max + y_padding])
        
        # Set x-axis to show full expected range (0 to num_time_steps)
        # This ensures the plot always shows the complete time range even if data is truncated
        expected_steps = num_time_steps
        actual_steps = len(correlations)
        if actual_steps < expected_steps:
            logger.warning(f"Trust interdependence data only has {actual_steps} steps, expected {expected_steps}. "
                          f"Plotting available data but x-axis will show full range.")
            # Extend x-axis to show full expected range
            ax1.set_xlim([0, expected_steps])
        else:
            # Use actual data range
            ax1.set_xlim([0, actual_steps])
        
        # Subplot 1: Correlation Distribution Histogram
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.hist(correlations, bins=30, alpha=0.7, color='purple', edgecolor='black')
        ax2.axvline(overall_corr, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {overall_corr:.3f}')
        ax2.axvline(np.median(correlations), color='blue', linestyle='--', linewidth=2,
                   label=f'Median: {np.median(correlations):.3f}')
        ax2.set_xlabel('Correlation Value', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Correlation Distribution', fontsize=10, fontweight='bold')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Subplot 2: Statistical Summary
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axis('off')
        
        # Calculate additional statistics
        corr_std = np.std(correlations)
        corr_min = correlations.min()
        corr_max = correlations.max()
        positive_ratio = np.sum(correlations > 0) / len(correlations)
        strong_pos_ratio = np.sum(correlations > 0.1) / len(correlations)
        strong_neg_ratio = np.sum(correlations < -0.1) / len(correlations)
        
        stats_text = [
            "Statistical Summary",
            "=" * 35,
            f"Mean Correlation: {overall_corr:.3f}",
            f"Median Correlation: {np.median(correlations):.3f}",
            f"Std Deviation: {corr_std:.3f}",
            f"Range: [{corr_min:.3f}, {corr_max:.3f}]",
            "",
            "Correlation Phases:",
            f"Positive Periods: {positive_ratio*100:.1f}%",
            f"Strong Positive (>0.1): {strong_pos_ratio*100:.1f}%",
            f"Strong Negative (<-0.1): {strong_neg_ratio*100:.1f}%",
            "",
            f"Stability: {corr_stability:.3f}"
        ]
        
        ax3.text(0.1, 0.95, '\n'.join(stats_text), transform=ax3.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/trust_interdependence.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved trust interdependence plot to {output_dir}/trust_interdependence.png")

