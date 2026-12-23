import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from typing import Dict, List, Optional, Any
import logging

# Add project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.logging_config import get_visualization_logger

# Set up logging
logger = get_visualization_logger()

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Define expanded color palettes for better visual distinction
EXPANDED_COLOR_PALETTE = [
    '#1f77b4',  # Blue
    '#ff7f0e',  # Orange  
    '#2ca02c',  # Green
    '#d62728',  # Red
    '#9467bd',  # Purple
    '#8c564b',  # Brown
    '#e377c2',  # Pink
    '#7f7f7f',  # Gray
    '#bcbd22',  # Olive
    '#17becf',  # Cyan
    '#aec7e8',  # Light Blue
    '#ffbb78',  # Light Orange
    '#98df8a',  # Light Green
    '#ff9896',  # Light Red
    '#c5b0d5',  # Light Purple
    '#c49c94',  # Light Brown
    '#f7b6d3',  # Light Pink
    '#c7c7c7',  # Light Gray
    '#dbdb8d',  # Light Olive
    '#9edae5'   # Light Cyan
]

# Infrastructure-specific color schemes with better distinction
INFRASTRUCTURE_COLORS = {
    'MEC': '#FF6B6B',      # Bright Red
    'Cloud': '#4ECDC4',    # Teal
    'WAN': '#45B7D1',      # Sky Blue
    'Radio': '#96CEB4',    # Mint Green
    'Gateway': '#FECA57',  # Golden Yellow
    'Sensor': '#FF9FF3',   # Pink
    'Actuator': '#54A0FF', # Royal Blue
    'Controller': '#5F27CD' # Deep Purple
}

def plot_infrastructure_behavior_impact(
    scenario_history_path: str = "results/infrastructure_scenario_history.csv",
    infrastructure_performance_path: str = "results/infrastructure_performance_history.csv",
    trust_evolution_path: str = "results/trust_evolution.csv",
    output_dir: str = "docs/images"
) -> None:
    """
    Create comprehensive infrastructure behavior impact analysis visualization.
    
    Args:
        scenario_history_path: Path to scenario history CSV
        infrastructure_performance_path: Path to infrastructure performance CSV
        trust_evolution_path: Path to trust evolution CSV
        output_dir: Directory to save output plots
    """
    logger.info("Starting infrastructure behavior impact analysis visualization generation...")
    
    # Load data with error handling
    scenario_df = None
    infra_df = None
    trust_df = None
    
    try:
        if os.path.exists(scenario_history_path):
            scenario_df = pd.read_csv(scenario_history_path)
            logger.info(f"Loaded scenario history: {scenario_df.shape}")
        else:
            logger.warning(f"Scenario history file not found: {scenario_history_path}")
    except Exception as e:
        logger.error(f"Error loading scenario history: {e}")
    
    try:
        if os.path.exists(infrastructure_performance_path):
            # Try to read with error handling for inconsistent columns
            try:
                infra_df = pd.read_csv(infrastructure_performance_path)
                logger.info(f"Loaded infrastructure performance: {infra_df.shape}")
                logger.debug(f"Infrastructure columns: {infra_df.columns.tolist()}")
            except pd.errors.ParserError as e:
                logger.warning(f"CSV parsing error in infrastructure file: {e}")
                # Try to read with error handling
                try:
                    infra_df = pd.read_csv(infrastructure_performance_path, on_bad_lines='skip')
                    logger.info(f"Loaded infrastructure performance with error handling: {infra_df.shape}")
                except Exception as e2:
                    logger.error(f"Failed to load infrastructure performance even with error handling: {e2}")
                    # Try to read line by line and fix the format
                    try:
                        infra_df = _fix_infrastructure_csv(infrastructure_performance_path)
                        if infra_df is not None:
                            logger.info(f"Fixed and loaded infrastructure performance: {infra_df.shape}")
                    except Exception as e3:
                        logger.error(f"Failed to fix infrastructure CSV: {e3}")
        else:
            logger.warning(f"Infrastructure performance file not found: {infrastructure_performance_path}")
    except Exception as e:
        logger.error(f"Error loading infrastructure performance: {e}")
    
    try:
        if os.path.exists(trust_evolution_path):
            trust_df = pd.read_csv(trust_evolution_path)
            logger.info(f"Loaded trust evolution: {trust_df.shape}")
        else:
            logger.warning(f"Trust evolution file not found: {trust_evolution_path}")
    except Exception as e:
        logger.error(f"Error loading trust evolution: {e}")
    
    # Create the main analysis plot
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # Plot 1: Scenario Timeline
    plot_scenario_timeline(axes[0, 0], scenario_df)
    
    # Plot 2-4: Infrastructure Metrics Over Time
    plot_infrastructure_metrics_over_time([axes[0, 1], axes[0, 2], axes[1, 0]], infra_df, scenario_df)
    
    # Plot 5-6: Trust Impact Analysis
    plot_trust_impact_analysis(axes[1, 1:], trust_df, infra_df, scenario_df)
    
    plt.tight_layout()
    
    # Save the main plot
    os.makedirs(output_dir, exist_ok=True)
    main_plot_path = os.path.join(output_dir, "infrastructure_behavior_impact_analysis.png")
    plt.savefig(main_plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Main infrastructure behavior impact analysis saved to: {main_plot_path}")
    
    # Create detailed individual scenario plots
    create_detailed_scenario_plots(scenario_df, infra_df, trust_df, output_dir)
    
    logger.info("Infrastructure behavior impact analysis visualization completed successfully!")

def _fix_infrastructure_csv(file_path: str) -> Optional[pd.DataFrame]:
    """
    Attempt to fix malformed infrastructure CSV file.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        Fixed DataFrame or None if unable to fix
    """
    logger.info(f"Attempting to fix malformed CSV: {file_path}")
    
    try:
        # Read the file line by line
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            logger.error("CSV file is empty")
            return None
        
        # Get the header
        header = lines[0].strip().split(',')
        expected_columns = len(header)
        logger.debug(f"Expected columns: {expected_columns}, Header: {header}")
        
        # Process each line and fix inconsistencies
        fixed_lines = [lines[0]]  # Keep the header
        
        for i, line in enumerate(lines[1:], 1):
            parts = line.strip().split(',')
            
            if len(parts) == expected_columns:
                # Line is correct
                fixed_lines.append(line)
            elif len(parts) > expected_columns:
                # Too many columns - truncate to expected number
                fixed_parts = parts[:expected_columns]
                fixed_line = ','.join(fixed_parts) + '\n'
                fixed_lines.append(fixed_line)
                logger.debug(f"Fixed line {i}: truncated from {len(parts)} to {expected_columns} columns")
            elif len(parts) < expected_columns:
                # Too few columns - pad with empty values
                while len(parts) < expected_columns:
                    parts.append('')
                fixed_line = ','.join(parts) + '\n'
                fixed_lines.append(fixed_line)
                logger.debug(f"Fixed line {i}: padded from {len(parts)} to {expected_columns} columns")
        
        # Write the fixed CSV to a temporary location
        fixed_file_path = file_path.replace('.csv', '_fixed.csv')
        with open(fixed_file_path, 'w') as f:
            f.writelines(fixed_lines)
        
        # Read the fixed CSV
        df = pd.read_csv(fixed_file_path)
        
        # Clean up the temporary file
        os.remove(fixed_file_path)
        
        logger.info(f"Successfully fixed CSV with {len(df)} rows and {len(df.columns)} columns")
        return df
        
    except Exception as e:
        logger.error(f"Failed to fix CSV file: {e}")
        return None

def plot_scenario_timeline(ax, scenario_df: Optional[pd.DataFrame]) -> None:
    """Plot scenario activation timeline"""
    ax.set_title("Infrastructure Behavior Scenario Timeline", fontweight='bold', fontsize=14)
    
    if scenario_df is None or scenario_df.empty:
        ax.text(0.5, 0.5, "No scenario data available", ha='center', va='center', 
               fontsize=12, style='italic')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        return
    
    # Create timeline visualization with expanded color palette
    scenario_types = scenario_df['scenario_id'].unique()
    colors = EXPANDED_COLOR_PALETTE[:len(scenario_types)]  # Use expanded palette
    
    y_positions = {}
    for i, scenario_type in enumerate(scenario_types):
        y_positions[scenario_type] = i
    
    for _, row in scenario_df.iterrows():
        scenario_id = row['scenario_id']
        time = row['time']
        action = row['action']
        
        y_pos = y_positions[scenario_id]
        color = colors[y_pos % len(colors)]
        
        if action == 'activated':
            ax.scatter(time, y_pos, color=color, s=120, marker='o', alpha=0.9, 
                      edgecolors='black', linewidth=1)
            ax.annotate(scenario_id, (time, y_pos), xytext=(8, 8), 
                       textcoords='offset points', fontsize=9, fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        elif action == 'completed':
            ax.scatter(time, y_pos, color=color, s=120, marker='x', alpha=0.9,
                      linewidth=3)
    
    ax.set_xlabel("Time Step", fontweight='bold')
    ax.set_ylabel("Scenario", fontweight='bold')
    ax.set_yticks(range(len(scenario_types)))
    ax.set_yticklabels(scenario_types, fontsize=10)
    ax.grid(True, alpha=0.3)

def plot_infrastructure_metrics_over_time(axes: List, infra_df: Optional[pd.DataFrame], 
                                        scenario_df: Optional[pd.DataFrame]) -> None:
    """Plot infrastructure metrics over time with scenario annotations"""
    ax_trust, ax_latency, ax_cpu = axes
    
    if infra_df is None or infra_df.empty:
        for ax, title in zip(axes, ["Trust Evolution", "Latency Changes", "CPU Utilization"]):
            ax.text(0.5, 0.5, "No infrastructure data available", 
                   ha='center', va='center', fontsize=12, style='italic')
            ax.set_title(f"Infrastructure {title}", fontweight='bold', fontsize=12)
        return
    
    # CRITICAL FIX: Sort data by time to prevent backward lines
    infra_df = infra_df.sort_values('time').reset_index(drop=True)
    
    # Group by entity type and plot metrics with expanded color palette
    entity_types = infra_df['entity_type'].unique()
    colors = INFRASTRUCTURE_COLORS  # Use the expanded color scheme
    
    # Trust evolution
    ax_trust.set_title("Infrastructure Trust Evolution", fontweight='bold', fontsize=12)
    for i, entity_type in enumerate(entity_types):
        type_data = infra_df[infra_df['entity_type'] == entity_type]
        if not type_data.empty:
            # Sort by time and group to ensure proper time series
            avg_trust = type_data.groupby('time')['trust'].mean().sort_index()
            color = colors.get(entity_type, EXPANDED_COLOR_PALETTE[i % len(EXPANDED_COLOR_PALETTE)])
            ax_trust.plot(avg_trust.index, avg_trust.values, 
                         label=f"{entity_type} Trust", 
                         color=color,
                         linewidth=2.5, marker='o', markersize=5, alpha=0.8)
    
    ax_trust.set_xlabel("Time Step", fontweight='bold')
    ax_trust.set_ylabel("Average Trust", fontweight='bold')
    ax_trust.legend(fontsize=10)
    ax_trust.grid(True, alpha=0.3)
    ax_trust.set_ylim(0, 1)
    
    # Latency changes
    ax_latency.set_title("Infrastructure Latency Changes", fontweight='bold', fontsize=12)
    for i, entity_type in enumerate(entity_types):
        type_data = infra_df[infra_df['entity_type'] == entity_type]
        if not type_data.empty and 'latency' in type_data.columns:
            # Sort by time and group to ensure proper time series
            avg_latency = type_data.groupby('time')['latency'].mean().sort_index()
            color = colors.get(entity_type, EXPANDED_COLOR_PALETTE[i % len(EXPANDED_COLOR_PALETTE)])
            ax_latency.plot(avg_latency.index, avg_latency.values,
                           label=f"{entity_type} Latency",
                           color=color,
                           linewidth=2.5, marker='s', markersize=5, alpha=0.8)
    
    ax_latency.set_xlabel("Time Step", fontweight='bold')
    ax_latency.set_ylabel("Average Latency (ms)", fontweight='bold')
    ax_latency.legend(fontsize=10)
    ax_latency.grid(True, alpha=0.3)
    
    # CPU utilization
    ax_cpu.set_title("Infrastructure CPU Utilization", fontweight='bold', fontsize=12)
    for i, entity_type in enumerate(entity_types):
        type_data = infra_df[infra_df['entity_type'] == entity_type]
        if not type_data.empty:
            # Sort by time and group to ensure proper time series
            avg_cpu = type_data.groupby('time')['cpu_utilization'].mean().sort_index()
            color = colors.get(entity_type, EXPANDED_COLOR_PALETTE[i % len(EXPANDED_COLOR_PALETTE)])
            ax_cpu.plot(avg_cpu.index, avg_cpu.values,
                       label=f"{entity_type} CPU",
                       color=color,
                       linewidth=2.5, marker='^', markersize=5, alpha=0.8)
    
    ax_cpu.set_xlabel("Time Step", fontweight='bold')
    ax_cpu.set_ylabel("Average CPU Utilization", fontweight='bold')
    ax_cpu.legend(fontsize=10)
    ax_cpu.grid(True, alpha=0.3)
    ax_cpu.set_ylim(0, 1)
    
    # Add scenario annotations
    if scenario_df is not None and not scenario_df.empty:
        for ax in axes:
            for _, row in scenario_df[scenario_df['action'] == 'activated'].iterrows():
                ax.axvline(x=row['time'], color='red', linestyle='--', alpha=0.7)

def plot_trust_impact_analysis(axes, trust_df: Optional[pd.DataFrame], 
                              infra_df: Optional[pd.DataFrame], 
                              scenario_df: Optional[pd.DataFrame]) -> None:
    """
    Plot trust impact analysis from infrastructure behavior changes.
    
    Args:
        axes: List of matplotlib axes (expecting 2 axes)
        trust_df: Trust evolution data
        infra_df: Infrastructure performance data
        scenario_df: Scenario history data
    """
    if len(axes) != 2:
        logger.warning(f"Expected 2 axes for trust impact analysis, got {len(axes)}")
        return
        
    ax_evolution, ax_correlation = axes
    
    # Plot 1: Trust Evolution Over Time
    if trust_df is not None and not trust_df.empty:
        # CRITICAL FIX: Sort trust data by time to prevent backward lines
        trust_df = trust_df.sort_values('time').reset_index(drop=True)
        
        if 'avg_normal_trust' in trust_df.columns:
            ax_evolution.plot(trust_df['time'], trust_df['avg_normal_trust'], 'g-', linewidth=2, label='Normal Devices')
        if 'avg_adversary_trust' in trust_df.columns:
            ax_evolution.plot(trust_df['time'], trust_df['avg_adversary_trust'], 'r-', linewidth=2, label='Adversary Devices')
        if 'avg_trust' in trust_df.columns:
            ax_evolution.plot(trust_df['time'], trust_df['avg_trust'], 'b-', linewidth=2, label='Average Trust')
            
        ax_evolution.set_title('Trust Evolution During Infrastructure Changes')
        ax_evolution.set_xlabel('Time Step')
        ax_evolution.set_ylabel('Trust Value')
        ax_evolution.grid(True, alpha=0.3)
        ax_evolution.legend()
        
        # Add scenario markers if available
        if scenario_df is not None and not scenario_df.empty:
            for _, scenario in scenario_df.iterrows():
                if scenario['action'] == 'activated':
                    ax_evolution.axvline(x=scenario['time'], color='orange', linestyle='--', alpha=0.7)
                    ax_evolution.text(scenario['time'], ax_evolution.get_ylim()[1] * 0.9, 
                                    scenario['scenario_id'], rotation=90, fontsize=8)
    else:
        ax_evolution.text(0.5, 0.5, 'No trust evolution data available', 
                         ha='center', va='center', transform=ax_evolution.transAxes)
        ax_evolution.set_title('Trust Evolution (No Data)')
    
    # Plot 2: Infrastructure-Trust Correlation
    if infra_df is not None and not infra_df.empty and trust_df is not None and not trust_df.empty:
        # CRITICAL FIX: Sort infrastructure data by time before merging
        infra_df = infra_df.sort_values('time').reset_index(drop=True)
        
        # Merge infrastructure and trust data by time
        merged_df = pd.merge(infra_df, trust_df, on='time', how='inner')
        
        if not merged_df.empty and 'cpu_utilization' in merged_df.columns:
            # Use normal trust if available, otherwise use any available trust column
            trust_col = 'avg_normal_trust' if 'avg_normal_trust' in merged_df.columns else 'avg_trust'
            if trust_col in merged_df.columns:
                ax_correlation.scatter(merged_df['cpu_utilization'], merged_df[trust_col], 
                                     alpha=0.6, c='blue')
                ax_correlation.set_title('Trust vs Infrastructure Performance')
                ax_correlation.set_xlabel('CPU Utilization')
                ax_correlation.set_ylabel('Trust Value')
                ax_correlation.grid(True, alpha=0.3)
            else:
                ax_correlation.text(0.5, 0.5, 'No compatible trust column found', 
                                  ha='center', va='center', transform=ax_correlation.transAxes)
                ax_correlation.set_title('Trust-Infrastructure Correlation (No Compatible Data)')
        else:
            ax_correlation.text(0.5, 0.5, 'Insufficient data for correlation analysis', 
                              ha='center', va='center', transform=ax_correlation.transAxes)
            ax_correlation.set_title('Trust-Infrastructure Correlation (No Data)')
    else:
        ax_correlation.text(0.5, 0.5, 'No infrastructure or trust data available', 
                           ha='center', va='center', transform=ax_correlation.transAxes)
        ax_correlation.set_title('Trust-Infrastructure Correlation (No Data)')

def plot_impact_summary(ax, scenario_df: Optional[pd.DataFrame], 
                       infra_df: Optional[pd.DataFrame], 
                       trust_df: Optional[pd.DataFrame]) -> None:
    """Plot summary statistics of infrastructure behavior impact"""
    ax.set_title("Infrastructure Behavior Impact Summary", fontweight='bold', fontsize=14)
    ax.axis('off')
    
    summary_text = "Infrastructure Behavior Change Analysis Summary\n"
    summary_text += "=" * 60 + "\n\n"
    
    if scenario_df is not None and not scenario_df.empty:
        total_scenarios = len(scenario_df[scenario_df['action'] == 'activated'])
        completed_scenarios = len(scenario_df[scenario_df['action'] == 'completed'])
        summary_text += f"Total Scenarios Executed: {total_scenarios}\n"
        summary_text += f"Completed Scenarios: {completed_scenarios}\n"
        
        # Scenario types
        scenario_types = scenario_df['scenario_id'].str.split('-').str[0].value_counts()
        summary_text += f"\nScenario Types:\n"
        for stype, count in scenario_types.items():
            summary_text += f"  {stype}: {count} scenarios\n"
    else:
        summary_text += "No scenario data available\n"
    
    if infra_df is not None and not infra_df.empty:
        # Infrastructure impact statistics
        trust_change = infra_df.groupby('entity_type')['trust'].agg(['min', 'max', 'std'])
        summary_text += f"\nInfrastructure Trust Impact:\n"
        for entity_type, stats in trust_change.iterrows():
            summary_text += f"  {entity_type}: Range [{stats['min']:.3f}, {stats['max']:.3f}], Std: {stats['std']:.3f}\n"
    else:
        summary_text += "\nNo infrastructure performance data available\n"
    
    if trust_df is not None and not trust_df.empty:
        # System trust impact
        initial_trust = trust_df['avg_normal_trust'].iloc[0]
        final_trust = trust_df['avg_normal_trust'].iloc[-1]
        trust_change = final_trust - initial_trust
        summary_text += f"\nSystem Trust Impact:\n"
        summary_text += f"  Initial Normal Trust: {initial_trust:.3f}\n"
        summary_text += f"  Final Normal Trust: {final_trust:.3f}\n"
        summary_text += f"  Net Change: {trust_change:+.3f}\n"
    else:
        summary_text += "\nNo trust evolution data available\n"
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
           verticalalignment='top', fontfamily='monospace',
           bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

def create_detailed_scenario_plots(scenario_df: Optional[pd.DataFrame],
                                 infra_df: Optional[pd.DataFrame],
                                 trust_df: Optional[pd.DataFrame],
                                 output_dir: str) -> None:
    """Create detailed plots for individual scenarios"""
    if scenario_df is None or scenario_df.empty:
        logger.warning("No scenario data available for detailed plots")
        return
    
    logger.info("Creating detailed scenario plots")
    
    # Get unique scenarios
    scenarios = scenario_df[scenario_df['action'] == 'activated']['scenario_id'].unique()
    
    for scenario_id in scenarios:
        try:
            create_individual_scenario_plot(scenario_id, scenario_df, infra_df, trust_df, output_dir)
        except Exception as e:
            logger.error(f"Error creating plot for scenario {scenario_id}: {str(e)}")

def create_individual_scenario_plot(scenario_id: str, scenario_df: pd.DataFrame,
                                  infra_df: Optional[pd.DataFrame],
                                  trust_df: Optional[pd.DataFrame],
                                  output_dir: str) -> None:
    """Create detailed plot for individual scenario"""
    scenario_info = scenario_df[scenario_df['scenario_id'] == scenario_id]
    if scenario_info.empty:
        logger.warning(f"No scenario info found for {scenario_id}")
        return
    
    activation_times = scenario_info[scenario_info['action'] == 'activated']['time']
    if activation_times.empty:
        logger.warning(f"No activation time found for {scenario_id}")
        return
        
    activation_time = activation_times.iloc[0]
    logger.debug(f"Creating plot for {scenario_id} activated at time {activation_time}")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Infrastructure metrics around scenario time
    ax1 = axes[0, 0]
    ax1.set_title("Infrastructure Metrics", fontweight='bold')
    
    if infra_df is not None and not infra_df.empty:
        # Sort infrastructure data by time
        infra_df = infra_df.sort_values('time').reset_index(drop=True)
        
        # Focus on time window around scenario
        time_window = infra_df[
            (infra_df['time'] >= max(1, activation_time - 5)) & 
            (infra_df['time'] <= activation_time + 10)
        ]
        
        if not time_window.empty:
            entity_types = time_window['entity_type'].unique()
            colors = [INFRASTRUCTURE_COLORS.get(et, EXPANDED_COLOR_PALETTE[i % len(EXPANDED_COLOR_PALETTE)]) 
                     for i, et in enumerate(entity_types)]
            
            for i, entity_type in enumerate(entity_types):
                type_data = time_window[time_window['entity_type'] == entity_type]
                # Sort by time to ensure proper line plotting
                type_data = type_data.sort_values('time')
                if not type_data.empty:
                ax1.plot(type_data['time'], type_data['trust'], 
                            label=f"{entity_type} Trust", marker='o', 
                            color=colors[i], linewidth=2, markersize=6)
            
            ax1.axvline(x=activation_time, color='red', linestyle='--', 
                       label=f'{scenario_id} Activation', linewidth=2)
            ax1.set_xlabel("Time Step", fontweight='bold')
            ax1.set_ylabel("Trust Value", fontweight='bold')
            ax1.legend(fontsize=10)
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, 1)
        else:
            ax1.text(0.5, 0.5, f"No infrastructure data in time window\n[{max(1, activation_time - 5)}, {activation_time + 10}]", 
                    ha='center', va='center', fontsize=11, style='italic')
    else:
        ax1.text(0.5, 0.5, "Infrastructure data not available", 
                ha='center', va='center', fontsize=12, style='italic')
    
    # Plot 2: System trust impact
    ax2 = axes[0, 1]
    ax2.set_title("System Trust Impact", fontweight='bold')
    
    if trust_df is not None and not trust_df.empty:
        # Sort trust data by time
        trust_df = trust_df.sort_values('time').reset_index(drop=True)
        
        # Focus on time window around scenario
        trust_window = trust_df[
            (trust_df['time'] >= max(1, activation_time - 5)) & 
            (trust_df['time'] <= activation_time + 10)
        ]
        
        if not trust_window.empty:
            if 'avg_normal_trust' in trust_window.columns:
                ax2.plot(trust_window['time'], trust_window['avg_normal_trust'], 
                        'g-', label='Normal Devices', linewidth=2, marker='o')
            if 'avg_adversary_trust' in trust_window.columns:
                ax2.plot(trust_window['time'], trust_window['avg_adversary_trust'], 
                        'r-', label='Adversary Devices', linewidth=2, marker='s')
            
            ax2.axvline(x=activation_time, color='red', linestyle='--', 
                       label=f'{scenario_id} Activation', linewidth=2)
            ax2.set_xlabel("Time Step", fontweight='bold')
            ax2.set_ylabel("Trust Value", fontweight='bold')
            ax2.legend(fontsize=10)
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim(0, 1)
        else:
            ax2.text(0.5, 0.5, f"No trust data in time window\n[{max(1, activation_time - 5)}, {activation_time + 10}]", 
                    ha='center', va='center', fontsize=11, style='italic')
    else:
        ax2.text(0.5, 0.5, "Trust data not available", 
                ha='center', va='center', fontsize=12, style='italic')
    
    # Plot 3: Metric changes before/after scenario
    ax3 = axes[1, 0]
    ax3.set_title("Metric Changes", fontweight='bold')
    
    if infra_df is not None and not infra_df.empty:
        # Calculate metric changes before and after scenario
        before_data = infra_df[infra_df['time'] < activation_time]
        after_data = infra_df[infra_df['time'] >= activation_time]
        
        if not before_data.empty and not after_data.empty:
            # Focus on available metrics
            available_metrics = []
            if 'trust' in infra_df.columns:
                available_metrics.append('trust')
            if 'cpu_utilization' in infra_df.columns:
                available_metrics.append('cpu_utilization')
            if 'latency' in infra_df.columns:
                available_metrics.append('latency')
            
            if available_metrics:
                before_means = before_data[available_metrics].mean()
                after_means = after_data[available_metrics].mean()
                changes = after_means - before_means

                colors = ['green' if x >= 0 else 'red' for x in changes.values]
                bars = ax3.bar(range(len(available_metrics)), changes.values, color=colors, alpha=0.7)
                ax3.set_xticks(range(len(available_metrics)))
                ax3.set_xticklabels(available_metrics, rotation=45)
                ax3.set_ylabel("Change in Metric", fontweight='bold')
                ax3.grid(True, alpha=0.3, axis='y')

                # Add value labels on bars
                for bar, value in zip(bars, changes.values):
                    height = bar.get_height()
                    label_y = height + 0.01 if height >= 0 else height - 0.01
                    valign = 'bottom' if height >= 0 else 'top'
                    ax3.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        label_y,
                        f'{value:.3f}',
                        ha='center',
                        va=valign,
                        fontweight='bold'
                    )
            else:
                ax3.text(
                    0.5,
                    0.5,
                    "No numeric metrics available for comparison",
                    ha='center',
                    va='center',
                    fontsize=11,
                    style='italic'
                )
        else:
            ax3.text(0.5, 0.5, "Insufficient data for before/after comparison", 
                    ha='center', va='center', fontsize=11, style='italic')
    else:
        ax3.text(0.5, 0.5, "Infrastructure data not available", 
                ha='center', va='center', fontsize=12, style='italic')
    
    # Plot 4: Scenario-specific analysis
    ax4 = axes[1, 1]
    ax4.set_title("Scenario Analysis", fontweight='bold')
    
    # Provide scenario-specific analysis based on scenario type
    if 'MEC' in scenario_id:
        ax4.set_title("MEC Performance Analysis", fontweight='bold')
        if infra_df is not None and not infra_df.empty:
            mec_data = infra_df[infra_df['entity_type'] == 'MEC']
            if not mec_data.empty and 'cpu_utilization' in mec_data.columns:
                mec_data = mec_data.sort_values('time')
                ax4.plot(mec_data['time'], mec_data['cpu_utilization'], 
                        'b-', linewidth=2, marker='o', label='CPU Utilization')
                ax4.axvline(x=activation_time, color='red', linestyle='--', alpha=0.7, 
                           label='Scenario Start')
                ax4.set_xlabel("Time Step", fontweight='bold')
                ax4.set_ylabel("CPU Utilization", fontweight='bold')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, "No MEC CPU data available", ha='center', va='center', 
                        fontsize=12, style='italic')
        else:
            ax4.text(0.5, 0.5, "No MEC data available", ha='center', va='center', 
                    fontsize=12, style='italic')
    
    elif 'CLD' in scenario_id:
        ax4.set_title("Cloud Latency Analysis", fontweight='bold')
        if infra_df is not None and not infra_df.empty:
            cloud_data = infra_df[infra_df['entity_type'] == 'Cloud']
            if not cloud_data.empty and 'latency' in cloud_data.columns:
                cloud_data = cloud_data.sort_values('time')
                ax4.plot(cloud_data['time'], cloud_data['latency'], 
                        'g-', linewidth=2, marker='s', label='Latency')
                # Add baseline: mean latency before activation
                baseline = cloud_data[cloud_data['time'] < activation_time]['latency'].mean()
                if pd.notnull(baseline):
                    ax4.axhline(baseline, color='gray', linestyle='--', alpha=0.6, label=f'Baseline: {baseline:.1f}ms')
                ax4.axvline(x=activation_time, color='red', linestyle='--', alpha=0.7, 
                           label='Scenario Start')
                ax4.set_xlabel("Time Step", fontweight='bold')
                ax4.set_ylabel("Latency (ms)", fontweight='bold')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, "No Cloud latency data available", ha='center', va='center', 
                        fontsize=12, style='italic')
        else:
            ax4.text(0.5, 0.5, "No Cloud data available", ha='center', va='center', 
                    fontsize=12, style='italic')
    
    elif 'WAN' in scenario_id:
        ax4.set_title("WAN Packet Loss Analysis", fontweight='bold')
        if infra_df is not None and not infra_df.empty:
            wan_data = infra_df[infra_df['entity_type'] == 'WAN']
            if not wan_data.empty and 'packet_loss' in wan_data.columns:
                wan_data = wan_data.sort_values('time')
                ax4.plot(wan_data['time'], wan_data['packet_loss'], 
                        'orange', linewidth=2, marker='^', label='Packet Loss')
                ax4.axvline(x=activation_time, color='red', linestyle='--', alpha=0.7, 
                           label='Scenario Start')
                ax4.set_xlabel("Time Step", fontweight='bold')
                ax4.set_ylabel("Packet Loss (%)", fontweight='bold')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, "No WAN packet loss data available", ha='center', va='center', 
                        fontsize=12, style='italic')
        else:
            ax4.text(0.5, 0.5, "No WAN data available", ha='center', va='center', 
                    fontsize=12, style='italic')
    
    else:
        # Generic recovery analysis
        ax4.set_title("Recovery Analysis", fontweight='bold')
        if infra_df is not None and not infra_df.empty:
            # Plot average trust recovery pattern
            recovery_window = infra_df[infra_df['time'] >= activation_time]
            
            if not recovery_window.empty:
                recovery_window = recovery_window.sort_values('time')
                avg_trust = recovery_window.groupby('time')['trust'].mean()
                ax4.plot(avg_trust.index, avg_trust.values, 'b-', linewidth=2, marker='o')
                # Baseline trust before activation
                base_series = infra_df[infra_df['time'] < activation_time].groupby('time')['trust'].mean()
                if not base_series.empty:
                    baseline = base_series.mean()
                    ax4.axhline(baseline, color='gray', linestyle='--', alpha=0.6, label=f'Baseline: {baseline:.2f}')
                ax4.axvline(x=activation_time, color='red', linestyle='--', alpha=0.7, 
                           label='Scenario Start')
                ax4.set_xlabel("Time Step", fontweight='bold')
                ax4.set_ylabel("Average Trust", fontweight='bold')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(
                    0.5,
                    0.5,
                    "No recovery data available",
                    ha='center',
                    va='center',
                    fontsize=12,
                    style='italic'
                )
        else:
            ax4.text(0.5, 0.5, "No infrastructure data for recovery analysis", 
                ha='center', va='center', fontsize=12, style='italic')
    
    plt.tight_layout()
    
    # Save individual scenario plot
    scenario_plot_path = os.path.join(output_dir, f"scenario_detail_{scenario_id}.png")
    plt.savefig(scenario_plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Individual scenario plot saved: {scenario_plot_path}")
    
    plt.close()

def main():
    """Main function to generate infrastructure behavior analysis visualizations"""
    logger.info("Starting infrastructure behavior analysis visualization generation...")
    
    try:
        # Create main comprehensive plot
        plot_infrastructure_behavior_impact()
        
        logger.info("Infrastructure behavior analysis visualization completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in infrastructure behavior analysis visualization: {str(e)}", exc_info=True)

if __name__ == "__main__":
    main() 