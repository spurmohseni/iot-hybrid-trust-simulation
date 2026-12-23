"""
Generate aggregated images from existing seed JSON files without running new simulations.
This module provides functions to load all seed JSON files, aggregate the data, and generate images.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import SimulationConfig
from visualization.result_aggregation import (
    aggregate_s1_detection_data,
    aggregate_s3_detection_data,
    aggregate_s4_detection_data
)
from visualization.trust_plots import TrustCorrelationPlotter
from utils.logging_config import get_logger

logger = get_logger('GenerateAggregatedImages')


def load_device_type_indices_from_seed(version_tag: str, scenario_name: str, seed_start: int) -> Dict[str, np.ndarray]:
    """
    Load device type indices from a seed JSON file with validation.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenario_name: Scenario name (e.g., "S1_HorizontalOnly")
        seed_start: Starting seed number (use first seed for device type indices)
        
    Returns:
        Dictionary with device type indices (normal_indices, malfunctioning_indices, adversary_indices, etc.)
    """
    indices = {}
    version_dir = Path(f"results/{scenario_name}/{version_tag}")
    seed_file = version_dir / f"seed-{seed_start}.json"
    
    if not seed_file.exists():
        logger.warning(f"Seed JSON file not found: {seed_file}")
        return indices
    
    try:
        with open(seed_file, 'r') as f:
            seed_data = json.load(f)
        
        # Load all device type indices with validation
        for key in ['normal_indices', 'malfunctioning_indices', 'adversary_indices',
                   'pure_adversary_indices', 'pure_malfunctioning_indices', 'malicious_malfunctioning_indices']:
            if key in seed_data:
                try:
                    # Convert to numpy array
                    arr = np.array(seed_data[key], dtype=int)
                    
                    # Validation: Check for NaN/Inf
                    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
                        logger.warning(f"⚠️ {key} contains NaN/Inf values, skipping")
                        continue
                    
                    # Validation: Check for valid indices (non-negative, reasonable range)
                    if len(arr) > 0:
                        if np.any(arr < 0):
                            logger.warning(f"⚠️ {key} contains negative indices, skipping")
                            continue
                        if np.any(arr >= 10000):  # Reasonable upper bound
                            logger.warning(f"⚠️ {key} contains indices >= 10000, may be invalid")
                    
                    # Validation: Check for duplicates
                    if len(arr) != len(np.unique(arr)):
                        logger.warning(f"⚠️ {key} contains duplicate indices, removing duplicates")
                        arr = np.unique(arr)
                    
                    indices[key] = arr
                    if len(arr) > 0:
                        logger.info(
                            f"✅ Loaded {key}: {len(arr)} devices "
                            f"(valid range: {arr.min()}-{arr.max()})"
                        )
                    else:
                        logger.info(f"✅ Loaded {key}: no devices")
                except (ValueError, TypeError) as e:
                    logger.warning(f"⚠️ Failed to convert {key} to valid array: {e}")
                    continue
    except Exception as e:
        logger.error(f"❌ Failed to load device type indices from seed JSON {seed_file}: {e}")
    
    return indices


def load_criteria_scores_from_seed(version_tag: str, scenario_name: str, seed_start: int) -> Optional[Dict[str, np.ndarray]]:
    """
    Load criteria_scores from a seed JSON file with validation.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenario_name: Scenario name (e.g., "S3_JointTrust", "S4_Adversarial")
        seed_start: Starting seed number (use first seed for criteria_scores)
        
    Returns:
        Dictionary with criteria_scores, or None if not found
    """
    version_dir = Path(f"results/{scenario_name}/{version_tag}")
    seed_file = version_dir / f"seed-{seed_start}.json"
    
    if not seed_file.exists():
        logger.warning(f"Seed JSON file not found: {seed_file}")
        return None
    
    try:
        with open(seed_file, 'r') as f:
            seed_data = json.load(f)
        
        if 'criteria_scores' not in seed_data:
            logger.debug(f"No criteria_scores found in {seed_file}")
            return None
        
        criteria_scores = {}
        for criterion, scores in seed_data['criteria_scores'].items():
            try:
                if isinstance(scores, list):
                    arr = np.array(scores)
                elif isinstance(scores, (int, float)):
                    arr = np.array([scores])  # Single value
                else:
                    arr = np.array(scores)
                
                # Validation: Check for NaN/Inf
                if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
                    logger.warning(f"⚠️ criteria_scores['{criterion}'] contains NaN/Inf values")
                    # Replace with zeros for safety
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Validation: Check shape (should be 1D array with num_devices elements)
                if arr.ndim > 1:
                    logger.warning(f"⚠️ criteria_scores['{criterion}'] has unexpected shape {arr.shape}, flattening")
                    arr = arr.flatten()
                
                criteria_scores[criterion] = arr
                logger.debug(f"✅ Loaded criteria '{criterion}': shape={arr.shape}, range=[{arr.min():.3f}, {arr.max():.3f}]")
            except (ValueError, TypeError) as e:
                logger.warning(f"⚠️ Failed to convert criteria '{criterion}' to valid array: {e}")
                continue
        
        if criteria_scores:
            logger.info(f"✅ Loaded criteria_scores with {len(criteria_scores)} criteria from {seed_file}")
            return criteria_scores
        else:
            logger.warning(f"⚠️ No valid criteria_scores found in {seed_file}")
            return None
    except Exception as e:
        logger.error(f"❌ Failed to load criteria_scores from seed JSON {seed_file}: {e}")
        return None


def load_real_time_flags_from_seed(version_tag: str, scenario_name: str, seed_start: int) -> Optional[list]:
    """
    Load real_time_flags from a seed JSON file with validation.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenario_name: Scenario name (e.g., "S4_Adversarial")
        seed_start: Starting seed number (use first seed for real_time_flags)
        
    Returns:
        List of real_time_flags per time step, or None if not found
    """
    version_dir = Path(f"results/{scenario_name}/{version_tag}")
    seed_file = version_dir / f"seed-{seed_start}.json"
    
    if not seed_file.exists():
        logger.warning(f"Seed JSON file not found: {seed_file}")
        return None
    
    try:
        with open(seed_file, 'r') as f:
            seed_data = json.load(f)
        
        if 'real_time_flags' not in seed_data:
            logger.debug(f"No real_time_flags found in {seed_file}")
            return None
        
        real_time_flags = seed_data['real_time_flags']
        
        # Validation: Check if it's a list
        if not isinstance(real_time_flags, list):
            logger.warning(f"⚠️ real_time_flags is not a list (type: {type(real_time_flags)}), skipping")
            return None
        
        if len(real_time_flags) == 0:
            logger.warning(f"⚠️ real_time_flags is empty list")
            return []
        
        # Validation: Check structure and convert lists to numpy arrays
        valid_steps = 0
        for step_idx, step_flags in enumerate(real_time_flags):
            if not isinstance(step_flags, dict):
                logger.warning(f"⚠️ real_time_flags[{step_idx}] is not a dict (type: {type(step_flags)}), skipping step")
                continue
            
            # Check for required keys
            has_spike = 'spike_indices' in step_flags
            has_collusion = 'collusion_indices' in step_flags
            
            # Convert lists to numpy arrays
            for key in ['spike_indices', 'collusion_indices']:
                if key in step_flags:
                    value = step_flags[key]
                    if isinstance(value, list) and len(value) > 0:
                        if isinstance(value[0], (int, float)):
                            arr = np.array(value, dtype=int)
                            # Validation: Check for valid indices
                            if np.any(arr < 0):
                                logger.warning(f"⚠️ real_time_flags[{step_idx}]['{key}'] contains negative indices")
                            step_flags[key] = arr
            
            valid_steps += 1
        
        if valid_steps > 0:
            logger.info(f"✅ Loaded real_time_flags with {valid_steps}/{len(real_time_flags)} valid time steps from {seed_file}")
            return real_time_flags
        else:
            logger.warning(f"⚠️ No valid real_time_flags found in {seed_file}")
            return None
    except Exception as e:
        logger.error(f"❌ Failed to load real_time_flags from seed JSON {seed_file}: {e}")
        return None


def load_trust_evolution_from_csv(csv_path: Path, expected_shape: tuple = None) -> Optional[np.ndarray]:
    """
    Load trust evolution data from CSV file with validation.
    
    Args:
        csv_path: Path to CSV file
        expected_shape: Expected shape (num_time_steps, num_devices) or None to infer
        
    Returns:
        Trust evolution array with shape (num_time_steps, num_devices), or None if failed
    """
    if not csv_path.exists():
        logger.warning(f"⚠️ Trust evolution CSV not found: {csv_path}")
        return None
    
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        # CSV format: First row is header with device IDs (0, 1, 2, ..., 999)
        # Each subsequent row is a time step with trust values for all devices
        # So df.shape should be (num_time_steps, num_devices) = (100, 1000)
        
        # Get all numeric columns (device IDs)
        device_cols = [c for c in df.columns if c.isdigit() and int(c) < 10000]
        if not device_cols:
            # Try all columns except first (if first is index)
            device_cols = [c for c in df.columns[1:] if not c.startswith('Unnamed')]
        
        if device_cols:
            # CSV format: rows are time steps, columns are devices
            trust_evolution = df[device_cols].values  # Shape: (num_time_steps, num_devices)
        else:
            # Fallback: use all columns except first
            trust_evolution = df.values[:, 1:]  # Skip first column if it's index
        
        # CSV format: rows are time steps, columns are devices
        # For full mode: (100, 1000) = (num_time_steps, num_devices) - correct
        # For quick mode: (20, 50) = (num_time_steps, num_devices) - correct
        # If we have more rows than columns and columns < 200, it's likely transposed
        # But typically CSV has fewer rows (time steps) than columns (devices)
        # So if rows > columns and columns < 200, we need to transpose
        if trust_evolution.shape[0] > trust_evolution.shape[1] and trust_evolution.shape[1] < 200:
            # Shape is (num_devices, num_time_steps) - need to transpose
            logger.info(f"Transposing trust evolution from {trust_evolution.shape} to {(trust_evolution.shape[1], trust_evolution.shape[0])}")
            trust_evolution = trust_evolution.T
        
        # Validation: Check shape
        if expected_shape is not None:
            if trust_evolution.shape != expected_shape:
                logger.warning(f"⚠️ Trust evolution shape mismatch: got {trust_evolution.shape}, expected {expected_shape}")
        
        # Validation: Check for NaN/Inf
        nan_count = np.sum(np.isnan(trust_evolution))
        inf_count = np.sum(np.isinf(trust_evolution))
        if nan_count > 0:
            logger.warning(f"⚠️ Trust evolution contains {nan_count} NaN values ({nan_count/trust_evolution.size*100:.1f}%)")
        if inf_count > 0:
            logger.warning(f"⚠️ Trust evolution contains {inf_count} Inf values ({inf_count/trust_evolution.size*100:.1f}%)")
        
        # Validation: Check value range (should be [0, 1] for trust)
        min_val = np.nanmin(trust_evolution)
        max_val = np.nanmax(trust_evolution)
        if min_val < -0.1 or max_val > 1.1:
            logger.warning(f"⚠️ Trust evolution values out of expected range [0, 1]: min={min_val:.3f}, max={max_val:.3f}")
        
        logger.info(f"✅ Loaded trust evolution: shape={trust_evolution.shape}, range=[{min_val:.3f}, {max_val:.3f}], NaN={nan_count}, Inf={inf_count}")
        return trust_evolution
    
    except Exception as e:
        logger.error(f"❌ Failed to load trust evolution CSV {csv_path}: {e}")
        return None


def generate_s1_aggregated_images(version_tag: str, seed_start: int, total_seeds: int, manuscript_filter: Optional[str] = None) -> bool:
    """Generate S1 images with aggregated detection data from existing seed JSON files"""
    logger.info(f"Generating S1 aggregated images (version: {version_tag})")
    
    version_dir = Path(f"results/S1_HorizontalOnly/{version_tag}")
    main_dir = Path(f"results/S1_HorizontalOnly")
    
    if not version_dir.exists():
        logger.error(f"Version directory not found: {version_dir}")
        return False
    
    # Prefer the run-specific representative seed; use legacy root data only
    # when processing a historical version without a version-scoped CSV.
    trust_csv = version_dir / "trust_evolution.csv"
    if not trust_csv.exists():
        trust_csv = main_dir / "trust_evolution.csv"
        logger.warning("S1 version-scoped trust CSV missing; using legacy root CSV")
    trust_evolution = load_trust_evolution_from_csv(trust_csv)
    
    if trust_evolution is None:
        logger.error("S1 trust-evolution data is unavailable")
        return False

    device_indices = load_device_type_indices_from_seed(
        version_tag, "S1_HorizontalOnly", seed_start
    )
    adversary_indices = device_indices.get(
        'adversary_indices', np.array([], dtype=int)
    )
    aggregated_data = None
    if len(adversary_indices) > 0:
        aggregated_data = aggregate_s1_detection_data(
            version_tag, "S1_HorizontalOnly", seed_start, total_seeds,
            trust_evolution.shape[1]
        )
        if aggregated_data is None:
            logger.error("Failed to aggregate S1 detection data for adversarial run")
            return False
    else:
        logger.info(
            "S1 has no adversaries; generating malfunction-only visualizations "
            "without adversarial detection metrics"
        )
    
    # Create simulation object and set aggregated data
    config = SimulationConfig(quick_mode=False)
    from simulation_scenarios.horizontal_only import HorizontalOnlySimulation
    sim = HorizontalOnlySimulation(config=config)
    
    # Set up environment (only for version tag, not for seed parameters)
    os.environ['FIG_VERSION'] = version_tag
    os.environ['SIM_VERSION'] = version_tag
    
    sim.results = {}
    if aggregated_data is not None:
        # Compute ROC and PR curves from aggregated detection scores.
        from sklearn.metrics import roc_curve, precision_recall_curve, auc
        y_true = aggregated_data['ground_truth'].astype(int)
        y_score = aggregated_data['detection_scores']
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        pr_auc = auc(rec, prec)
        sim.results['adversary_detection'] = {
            'detection_scores': y_score,
            'thresholds': {
                'detection_threshold': aggregated_data['detection_threshold']
            },
            '_aggregated_ground_truth': aggregated_data['ground_truth'],
            'roc_curves': {
                'roc_curve': {
                    'fpr': fpr.tolist(),
                    'tpr': tpr.tolist(),
                    'auc': roc_auc
                },
                'pr_curve': {
                    'precision': prec.tolist(),
                    'recall': rec.tolist(),
                    'auc': pr_auc
                }
            }
        }
        sim.adversary_indices = np.where(aggregated_data['ground_truth'])[0]
    else:
        sim.adversary_indices = adversary_indices

    sim.results['trust_evolution'] = trust_evolution
    sim.results['average_trust'] = np.mean(trust_evolution, axis=1)
    sim.results['_is_aggregated'] = True
    sim.num_devices = trust_evolution.shape[1]
    sim.num_time_steps = trust_evolution.shape[0]
    if 'normal_indices' in device_indices:
        sim.normal_indices = device_indices['normal_indices']
    if 'malfunctioning_indices' in device_indices:
        sim.malfunctioning_indices = device_indices['malfunctioning_indices']
    
    # Fallback: Set normal and malfunctioning indices if not loaded
    if not hasattr(sim, 'normal_indices') or len(sim.normal_indices) == 0:
        sim.normal_indices = np.setdiff1d(np.arange(sim.num_devices), sim.adversary_indices)
    if not hasattr(sim, 'malfunctioning_indices'):
        sim.malfunctioning_indices = np.array([], dtype=int)

    # Plotters read class indices from results; retain the indices loaded above.
    sim.results['normal_indices'] = np.asarray(sim.normal_indices, dtype=int)
    sim.results['malfunctioning_indices'] = np.asarray(
        sim.malfunctioning_indices, dtype=int
    )
    sim.results['adversary_indices'] = np.asarray(
        sim.adversary_indices, dtype=int
    )
    
    # Generate visualizations (this will use aggregated data)
    try:
        sim.generate_visualizations(manuscript_filter=manuscript_filter)
        logger.info("✅ S1 aggregated images generated")
        
        # Also generate all-device trust correlation heatmap (no sampling)
        try:
            normal_idx = sim.results.get('normal_indices', sim.normal_indices)
            malf_idx = sim.results.get('malfunctioning_indices', sim.malfunctioning_indices)
            
            # Determine output directory (same as sim.generate_visualizations)
            fig_version = os.environ.get('FIG_VERSION') or version_tag
            version_output_dir = f"docs/images/{fig_version}/{sim.scenario_name}"
            os.makedirs(version_output_dir, exist_ok=True)
            main_output_dir = f"docs/images/{sim.scenario_name}"
            os.makedirs(main_output_dir, exist_ok=True)
            
            TrustCorrelationPlotter.plot_trust_correlation_all_devices(
                trust_evolution=trust_evolution,
                normal_indices=normal_idx,
                malfunctioning_indices=malf_idx,
                output_dir=version_output_dir,
                scenario_name=sim.scenario_name,
                filename="trust_correlation_m1.png"
            )
            # Also copy to main output dir
            import shutil
            src = f"{version_output_dir}/trust_correlation_m1.png"
            dst = f"{main_output_dir}/trust_correlation_m1.png"
            if os.path.exists(src):
                shutil.copy2(src, dst)
            logger.info("✅ S1 all-device correlation heatmap generated")
        except Exception as e:
            logger.warning(f"Failed to generate all-device correlation heatmap: {e}")
        
        return True
    except Exception as e:
        logger.error(f"Failed to generate S1 images: {e}")
        import traceback
        traceback.print_exc()
        return False


def generate_s2_visualizations_from_saved_outputs(version_tag: str, seed_start: int) -> bool:
    """Regenerate S2 diagrams from saved traces without rerunning the simulation."""
    scenario_name = "S2_VerticalOnly"
    version_dir = Path(f"results/{scenario_name}/{version_tag}")
    if not version_dir.exists():
        logger.error("S2 version directory not found: %s", version_dir)
        return False

    seed_file = version_dir / f"seed-{seed_start}.json"
    required_csvs = {
        "device_trust": "device_trust_evolution.csv",
        "mec_trust": "mec_trust_evolution.csv",
        "cloud_trust": "cloud_trust_evolution.csv",
        "radio_trust": "radio_trust_evolution.csv",
        "wan_trust": "wan_trust_evolution.csv",
    }
    if not seed_file.exists():
        logger.error("S2 representative seed summary not found: %s", seed_file)
        return False

    try:
        import pandas as pd
        from simulation_scenarios.vertical_only import VerticalOnlySimulation
        with seed_file.open(encoding="utf-8") as file:
            seed_data = json.load(file)
        metrics = seed_data["metrics"]

        config = SimulationConfig(quick_mode=False)
        sim = VerticalOnlySimulation(config=config, seed=seed_start)
        sim.num_devices = int(metrics["num_devices"])
        sim.num_time_steps = int(metrics["num_time_steps"])
        sim.num_mec_servers = int(metrics["num_mec_servers"])
        sim.num_cloud_servers = int(metrics["num_cloud_servers"])
        sim.num_radio_nodes = int(metrics["num_radio_nodes"])
        sim.num_wan_nodes = int(metrics["num_wan_nodes"])

        loaded_traces = {}
        expected_shapes = {
            "device_trust": (sim.num_time_steps, sim.num_devices),
            "mec_trust": (sim.num_time_steps, sim.num_mec_servers),
            "cloud_trust": (sim.num_time_steps, sim.num_cloud_servers),
            "radio_trust": (sim.num_time_steps, sim.num_radio_nodes),
            "wan_trust": (sim.num_time_steps, sim.num_wan_nodes),
        }
        for key, filename in required_csvs.items():
            path = version_dir / filename
            expected = expected_shapes.get(key)
            if not path.exists():
                logger.warning("S2 trace missing (using default normal trust): %s", path)
                if expected:
                    loaded_traces[key] = np.ones(expected, dtype=float)
                continue
            # S2 component traces can have fewer columns than time rows (for
            # example, 100 steps × 3 cloud servers); preserve their saved axes.
            loaded_traces[key] = pd.read_csv(path).to_numpy(dtype=float)
        for key, expected in expected_shapes.items():
            if key not in loaded_traces:
                continue
            if loaded_traces[key].shape != expected:
                raise ValueError(f"{key} trace has shape {loaded_traces[key].shape}; expected {expected}")

        matrix_path = version_dir / "infrastructure_trust_matrix.csv"
        service_path = version_dir / "service_quality_metrics.csv"
        events_path = version_dir / "events_failures.json"
        for path in (service_path, events_path):
            if not path.exists():
                raise FileNotFoundError(f"Required S2 visualization input not found: {path}")

        sim.results.update(loaded_traces)
        if matrix_path.exists():
            sim.results["infrastructure_trust_matrix"] = pd.read_csv(matrix_path).to_numpy(dtype=float)
        else:
            logger.warning("S2 infrastructure_trust_matrix.csv missing; skipping")
            sim.results.setdefault("infrastructure_trust_matrix", None)
        sim.results["service_quality_metrics"] = None
        service_quality = pd.read_csv(service_path).drop(
            columns=["device_class"], errors="ignore"
        )
        sim.service_quality_data = {
            column: service_quality[column].to_numpy(dtype=float)
            for column in service_quality.columns
        }
        with events_path.open(encoding="utf-8") as file:
            sim.failure_events = json.load(file)["failures"]
        sim.failure_schedule = [
            {
                "layer": event["layer"],
                "index": int(event["id"].split("-")[1]) - 1,
                "step": int(event["step"]),
            }
            for event in sim.failure_events
        ]
        sim.normal_indices = np.asarray(seed_data.get("normal_indices", []), dtype=int)
        sim.malfunctioning_indices = np.asarray(
            seed_data.get("malfunctioning_indices", []), dtype=int
        )
        sim.adversary_indices = np.asarray(seed_data.get("adversary_indices", []), dtype=int)

        os.environ["FIG_VERSION"] = version_tag
        os.environ["SIM_VERSION"] = version_tag
        sim.generate_visualizations()
        logger.info("Generated all S2 diagrams from saved outputs for %s", version_tag)
        return True
    except Exception:
        logger.exception("Failed to regenerate S2 diagrams from saved outputs for %s", version_tag)
        return False


def generate_s3_aggregated_images(version_tag: str, seed_start: int, total_seeds: int, manuscript_filter: Optional[str] = None) -> bool:
    """Generate S3 images with aggregated detection data from existing seed JSON files"""
    logger.info(f"Generating S3 aggregated images (version: {version_tag})")
    
    version_dir = Path(f"results/S3_JointTrust/{version_tag}")
    main_dir = Path(f"results/S3_JointTrust")
    
    if not version_dir.exists():
        logger.error(f"Version directory not found: {version_dir}")
        return False
    
    # Prefer the version-scoped representative seed so stale or concurrently
    # written root CSVs cannot be mixed into this run's visualization.
    trust_arrays = {}
    for name in ("horizontal", "vertical", "joint"):
        filename = f"{name}_trust_evolution.csv"
        csv_path = version_dir / filename
        if not csv_path.exists():
            csv_path = main_dir / filename
            logger.warning(
                "S3 version-scoped %s missing; using legacy root CSV", filename
            )
        trust_arrays[name] = load_trust_evolution_from_csv(csv_path)
    if any(values is None for values in trust_arrays.values()):
        raise FileNotFoundError(
            f"Missing one or more S3 trust-evolution CSVs for version {version_tag}."
        )
    shapes = {name: values.shape for name, values in trust_arrays.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(
            f"S3 trust-evolution CSV dimensions do not match for version "
            f"{version_tag}: {shapes}"
        )
    horizontal_trust = trust_arrays["horizontal"]
    vertical_trust = trust_arrays["vertical"]
    joint_trust = trust_arrays["joint"]
    
    # Create simulation object
    config = SimulationConfig(quick_mode=False)
    from simulation_scenarios.joint_trust import JointTrustSimulation
    sim = JointTrustSimulation(config=config)
    
    # Set up environment (only for version tag, not for seed parameters)
    os.environ['FIG_VERSION'] = version_tag
    os.environ['SIM_VERSION'] = version_tag
    
    # Set up simulation with trust data (should already be num_time_steps x num_devices from load function)
    sim.results = {}
    if horizontal_trust is not None:
        sim.results['horizontal_trust'] = horizontal_trust
    if vertical_trust is not None:
        sim.results['vertical_trust'] = vertical_trust
    if joint_trust is not None:
        sim.results['joint_trust'] = joint_trust
    
    # Ensure num_time_steps is set for downstream analysis
    if joint_trust is not None:
        sim.num_time_steps = joint_trust.shape[0]
        sim.num_devices = joint_trust.shape[1]
    elif horizontal_trust is not None:
        sim.num_time_steps = horizontal_trust.shape[0]
        sim.num_devices = horizontal_trust.shape[1]
    elif vertical_trust is not None:
        sim.num_time_steps = vertical_trust.shape[0]
        sim.num_devices = vertical_trust.shape[1]
    
    # S3's manuscript configuration has malfunctioning devices but no adversaries.
    # Detection aggregation applies only when an adversary cohort is present.
    device_indices = load_device_type_indices_from_seed(
        version_tag, "S3_JointTrust", seed_start
    )
    adversary_indices = device_indices.get(
        'adversary_indices', np.array([], dtype=int)
    )
    if len(adversary_indices) > 0:
        aggregated_data = aggregate_s3_detection_data(
            version_tag, "S3_JointTrust", seed_start, total_seeds, 1000
        )
    else:
        aggregated_data = None
        logger.info(
            "S3 has no adversaries; skipping adversarial detection aggregation"
        )
    
    if aggregated_data is not None:
        sim.results['adversary_detection'] = aggregated_data['adversary_detection']
        sim.results['_is_aggregated'] = True  # Mark as aggregated
        logger.info("✅ Using aggregated detection data from all seeds")
    else:
        if len(adversary_indices) > 0:
            logger.error(
                "S3 adversarial detection data could not be aggregated."
            )
        else:
            logger.info(
                "S3 has no adversary cohort; adversarial detection plots are not applicable."
            )
        sim.results['adversary_detection'] = None
        sim.results['_is_aggregated'] = False
    
    if 'normal_indices' in device_indices:
        sim.normal_indices = device_indices['normal_indices']
    if 'malfunctioning_indices' in device_indices:
        sim.malfunctioning_indices = device_indices['malfunctioning_indices']
    if 'adversary_indices' in device_indices:
        sim.adversary_indices = device_indices['adversary_indices']
    sim.results['normal_indices'] = np.asarray(
        getattr(sim, 'normal_indices', np.arange(sim.num_devices)), dtype=int
    )
    sim.results['malfunctioning_indices'] = np.asarray(
        getattr(sim, 'malfunctioning_indices', np.array([], dtype=int)), dtype=int
    )
    sim.results['adversary_indices'] = np.asarray(
        getattr(sim, 'adversary_indices', np.array([], dtype=int)), dtype=int
    )

    failure_config = config.joint_trust_scenario_config.get("infrastructure", {})
    sim.failure_schedule = failure_config.get("failure_schedule", {}).get("failures", [])
    sim.failure_events = [
        {
            "layer": event["layer"],
            "id": f"{event['layer']}-{int(event['index']) + 1}",
            "step": int(event["step"]),
        }
        for event in sim.failure_schedule
    ]

    seed_snapshot = version_dir / f"infrastructure_data_seed-{seed_start}.json"
    shared_snapshot = main_dir / "infrastructure_data.json"
    if seed_snapshot.exists():
        snapshot_path = seed_snapshot
        snapshot_label = f"representative seed {seed_start}"
    elif shared_snapshot.exists():
        snapshot_path = shared_snapshot
        snapshot_label = "shared output; seed not recorded"
        logger.warning(
            "S3 version %s has no per-seed infrastructure snapshot; using unversioned %s",
            version_tag,
            shared_snapshot,
        )
    else:
        snapshot_path = None
        snapshot_label = ""
        logger.warning("No saved S3 infrastructure snapshot found; skipping component heatmap")
    if snapshot_path is not None:
        with snapshot_path.open(encoding="utf-8") as file:
            sim.infrastructure_data = json.load(file)
        sim.infrastructure_snapshot_label = snapshot_label

    # Load/reconstruct per-layer component trust for device-infrastructure heatmaps
    for layer in ("radio", "mec", "cloud", "wan"):
        fname = f"{layer}_trust_evolution.csv"
        arr = load_trust_evolution_from_csv(version_dir / fname)
        if arr is None or getattr(arr, "size", 0) == 0:
            arr = load_trust_evolution_from_csv(main_dir / fname)
        if arr is not None and getattr(arr, "size", 0) > 0:
            sim.results[f"{layer}_trust"] = arr
        else:
            sim.results.setdefault(f"{layer}_trust", np.array([]))

    # Derive from snapshot if still missing/empty (e.g. 05.08.18 has trust_level only)
    try:
        from visualization.trust_plots import TrustNetworkPlotter
        if hasattr(sim, "infrastructure_data") and isinstance(sim.infrastructure_data, dict):
            derived = TrustNetworkPlotter._normalize_infrastructure_trust({}, sim.infrastructure_data)
            for layer, arr in derived.items():
                cur = sim.results.get(f"{layer}_trust")
                if cur is None or getattr(cur, "size", 0) == 0:
                    sim.results[f"{layer}_trust"] = arr
    except Exception as e:
        logger.warning(f"S3: failed to derive component trust from snapshot: {e}")
    
    # Load criteria_scores from seed JSON files (if available) for cross-layer features
    criteria_scores = load_criteria_scores_from_seed(version_tag, "S3_JointTrust", seed_start)
    
    # Validate that criteria_scores have actual data (not empty arrays)
    has_valid_criteria = False
    if criteria_scores:
        for key in ['hv_divergence_level', 'hv_divergence_level_raw', 
                   'hv_divergence_trend', 'hv_divergence_trend_raw',
                   'hv_slope_mismatch', 'hv_slope_mismatch_raw']:
            if key in criteria_scores:
                arr = np.asarray(criteria_scores[key])
                if len(arr) > 0 and not np.all(np.isnan(arr)):
                    has_valid_criteria = True
                    break
    
    if has_valid_criteria and aggregated_data and 'adversary_detection' in aggregated_data:
        # Add criteria_scores to aggregated detection data
        if 'adversary_detection' not in sim.results:
            sim.results['adversary_detection'] = {}
        sim.results['adversary_detection']['criteria_scores'] = criteria_scores
        logger.info(f"Loaded criteria_scores from seed JSON for cross-layer features ({len(criteria_scores)} criteria)")
    elif criteria_scores and not has_valid_criteria:
        logger.warning("criteria_scores loaded but contain empty arrays - fallback computation will be used")
    
    # Fallback: Set indices if not loaded
    if not hasattr(sim, 'adversary_indices') or len(sim.adversary_indices) == 0:
        # Try to get from aggregated detection data
        if aggregated_data and 'adversary_detection' in aggregated_data:
            if 'ground_truth' in aggregated_data['adversary_detection']:
                sim.adversary_indices = np.where(aggregated_data['adversary_detection']['ground_truth'])[0]
    if not hasattr(sim, 'normal_indices') or len(sim.normal_indices) == 0:
        if hasattr(sim, 'adversary_indices') and len(sim.adversary_indices) > 0:
            sim.normal_indices = np.setdiff1d(np.arange(sim.num_devices), sim.adversary_indices)
        else:
            sim.normal_indices = np.arange(sim.num_devices)
    if not hasattr(sim, 'malfunctioning_indices'):
        sim.malfunctioning_indices = np.array([], dtype=int)
    
    # Compute trust interdependence if components are available
    try:
        if 'horizontal_trust' in sim.results and 'vertical_trust' in sim.results:
            sim.analyze_trust_interdependence()
    except Exception as e:
        logger.warning(f"S3 trust interdependence analysis failed: {e}")
    
    # Generate visualizations
    try:
        sim.generate_visualizations(manuscript_filter=manuscript_filter)
        logger.info("✅ S3 aggregated images generated")
        return True
    except Exception as e:
        logger.error(f"Failed to generate S3 images: {e}")
        import traceback
        traceback.print_exc()
        return False


def generate_s4_aggregated_images(version_tag: str, seed_start: int, total_seeds: int) -> bool:
    """Generate S4 images with aggregated detection data from existing seed JSON files"""
    logger.info(f"Generating S4 aggregated images (version: {version_tag})")
    
    version_dir = Path(f"results/S4_Adversarial/{version_tag}")
    main_dir = Path(f"results/S4_Adversarial")
    
    if not version_dir.exists():
        logger.error(f"Version directory not found: {version_dir}")
        return False
    
    # Load trust evolution data from CSV (try version directory first, then main directory)
    trust_evolution = load_trust_evolution_from_csv(version_dir / "trust_evolution.csv")
    if trust_evolution is None:
        trust_evolution = load_trust_evolution_from_csv(main_dir / "trust_evolution.csv")
    # Attempt to load horizontal/vertical trust for interdependence analysis
    horizontal_trust = load_trust_evolution_from_csv(version_dir / "horizontal_trust_evolution.csv")
    if horizontal_trust is None:
        horizontal_trust = load_trust_evolution_from_csv(main_dir / "horizontal_trust_evolution.csv")
    vertical_trust = load_trust_evolution_from_csv(version_dir / "vertical_trust_evolution.csv")
    if vertical_trust is None:
        vertical_trust = load_trust_evolution_from_csv(main_dir / "vertical_trust_evolution.csv")
    
    # Create simulation object
    config = SimulationConfig(quick_mode=False)
    from simulation_scenarios.adversarial import AdversarialSimulation
    sim = AdversarialSimulation(config=config)
    
    # Set up environment (only for version tag, not for seed parameters)
    os.environ['FIG_VERSION'] = version_tag
    os.environ['SIM_VERSION'] = version_tag
    
    # Aggregate detection data
    aggregated_data = aggregate_s4_detection_data(version_tag, "S4_Adversarial", seed_start, total_seeds, 1000)
    
    if aggregated_data is None:
        logger.warning("Failed to aggregate S4 detection data")
        logger.warning("Note: Existing seed JSON files may not have anomaly_scores saved.")
        logger.warning("      Attempting to use CSV file data (last seed only)...")
        
        # Try to load from CSV
        csv_file = version_dir / "adversary_detection.csv"
        if csv_file.exists():
            try:
                import pandas as pd
                df = pd.read_csv(csv_file)
                if 'anomaly_scores' in df.columns:
                    sim.results = {
                        'adversary_detection': {
                            'anomaly_scores': df['anomaly_scores'].values,
                            'detected_adversaries': df[df['is_detected_adversary']].index.tolist(),
                            'precision': 0.0,
                            'recall': 0.0,
                            'f1_score': 0.0,
                            'auc_roc': 0.0,
                            'auc_pr': 0.0
                        },
                        'defense_performance': {
                            'precision': 0.0,
                            'recall': 0.0,
                            'f1_score': 0.0,
                            'true_positives': 0,
                            'false_positives': 0,
                            'true_negatives': 0,
                            'false_negatives': 0
                        }
                    }
                    sim.adversary_indices = df[df['is_true_adversary']].index.values
                    sim.num_devices = len(df)
                    logger.info("Using CSV data (single seed, not aggregated)")
                else:
                    logger.error("CSV file doesn't have anomaly_scores column")
                    return False
            except Exception as e:
                logger.error(f"Failed to load CSV: {e}")
                return False
        else:
            logger.error("No CSV file found either")
            return False
    else:
        # Set up simulation with aggregated data
        sim.results = {
            'adversary_detection': aggregated_data['adversary_detection'],
            'defense_performance': aggregated_data.get('defense_performance', {}),
            'network_resilience': aggregated_data.get('network_resilience', {})
        }
        
        # Set adversary indices from aggregated ground truth
        if 'ground_truth' in aggregated_data['adversary_detection']:
            ground_truth = aggregated_data['adversary_detection']['ground_truth']
            if isinstance(ground_truth, np.ndarray):
                sim.adversary_indices = np.where(ground_truth)[0]
            else:
                # Convert list to array if needed
                ground_truth = np.array(ground_truth, dtype=bool)
                sim.adversary_indices = np.where(ground_truth)[0]
                aggregated_data['adversary_detection']['ground_truth'] = ground_truth
        elif 'adversary_indices' in aggregated_data['adversary_detection']:
            # Get from adversary_indices in aggregated data
            sim.adversary_indices = np.array(aggregated_data['adversary_detection']['adversary_indices'])
            # Create ground_truth from adversary_indices
            ground_truth = np.zeros(sim.num_devices, dtype=bool)
            if len(sim.adversary_indices) > 0:
                ground_truth[sim.adversary_indices] = True
            aggregated_data['adversary_detection']['ground_truth'] = ground_truth
        else:
            detected = aggregated_data['adversary_detection'].get('detected_adversaries', [])
            sim.adversary_indices = np.array(detected) if detected else np.array([])
            # Create ground_truth from detected (fallback)
            ground_truth = np.zeros(sim.num_devices, dtype=bool)
            if len(sim.adversary_indices) > 0:
                ground_truth[sim.adversary_indices] = True
            aggregated_data['adversary_detection']['ground_truth'] = ground_truth
        
        # Ensure ground_truth is in adversary_detection for plotting
        sim.results['adversary_detection']['ground_truth'] = aggregated_data['adversary_detection']['ground_truth']
        
        # Also ensure performance_metrics has the confusion matrix values
        if 'performance_metrics' in aggregated_data['adversary_detection']:
            perf_metrics = aggregated_data['adversary_detection']['performance_metrics']
            # Ensure these are in the top level for easy access
            sim.results['adversary_detection'].update({
                'true_positives': perf_metrics.get('true_positives', 0),
                'false_positives': perf_metrics.get('false_positives', 0),
                'true_negatives': perf_metrics.get('true_negatives', 0),
                'false_negatives': perf_metrics.get('false_negatives', 0)
            })
        
        sim.num_devices = len(aggregated_data['adversary_detection']['anomaly_scores'])
        sim.results['_is_aggregated'] = True  # Mark as aggregated
        logger.info("✅ Using aggregated data from all seeds")
        
        # Create DetectionResult object for visualization (trust evolution plots need this)
        try:
            from adversary_detection.adversary_detection import DetectionResult
            anomaly_scores = aggregated_data['adversary_detection']['anomaly_scores']
            detected_indices = np.where(anomaly_scores > 0.5)[0]  # Default threshold
            
            # Get performance metrics
            perf_metrics = aggregated_data['adversary_detection'].get('performance_metrics', {})
            
            detection_result = DetectionResult(
                detected_indices=np.array(detected_indices),
                anomaly_scores=np.array(anomaly_scores),
                criteria_scores={},  # Will be loaded separately
                detection_threshold=0.5,
                detection_rate=len(detected_indices) / len(anomaly_scores) if len(anomaly_scores) > 0 else 0,
                performance_metrics=perf_metrics
            )
            sim.results['detection_result'] = detection_result
            logger.info("✅ Created DetectionResult from aggregated data for visualization")
        except Exception as e:
            logger.warning(f"Could not create DetectionResult: {e}")
    
    # Add trust evolution if available (should already be num_time_steps x num_devices from load function)
    if trust_evolution is not None:
        sim.results['trust_evolution'] = trust_evolution
        sim.num_time_steps = trust_evolution.shape[0]
        if not hasattr(sim, 'num_devices') or sim.num_devices is None:
            sim.num_devices = trust_evolution.shape[1]
    
    # If we have H/V trust components, attach them and compute interdependence
    if horizontal_trust is not None and vertical_trust is not None:
        sim.results['horizontal_trust'] = horizontal_trust
        sim.results['vertical_trust'] = vertical_trust
        if not hasattr(sim, 'num_time_steps') or sim.num_time_steps is None:
            sim.num_time_steps = horizontal_trust.shape[0]
        if not hasattr(sim, 'num_devices') or sim.num_devices is None:
            sim.num_devices = horizontal_trust.shape[1]
        try:
            sim.analyze_trust_interdependence()
        except Exception as e:
            logger.warning(f"S4 trust interdependence analysis failed: {e}")
    
    # Load device type indices from seed JSON files (if available)
    device_indices = load_device_type_indices_from_seed(version_tag, "S4_Adversarial", seed_start)
    if 'normal_indices' in device_indices:
        sim.normal_indices = device_indices['normal_indices']
    if 'malfunctioning_indices' in device_indices:
        sim.malfunctioning_indices = device_indices['malfunctioning_indices']
    if 'adversary_indices' in device_indices:
        sim.adversary_indices = device_indices['adversary_indices']
    if 'pure_adversary_indices' in device_indices:
        sim.pure_adversary_indices = device_indices['pure_adversary_indices']
    if 'pure_malfunctioning_indices' in device_indices:
        sim.pure_malfunctioning_indices = device_indices['pure_malfunctioning_indices']
    if 'malicious_malfunctioning_indices' in device_indices:
        sim.malicious_malfunctioning_indices = device_indices['malicious_malfunctioning_indices']
    
    # Load criteria_scores from seed JSON files (if available) for cross-layer features
    criteria_scores = load_criteria_scores_from_seed(version_tag, "S4_Adversarial", seed_start)
    if criteria_scores:
        if 'adversary_detection' not in sim.results:
            sim.results['adversary_detection'] = {}
        sim.results['adversary_detection']['criteria_scores'] = criteria_scores
        logger.info("Loaded criteria_scores from seed JSON for cross-layer features")
    
    # Load real_time_flags from seed JSON files (if available) for deltaT spike overlays and collusion heatmaps
    real_time_flags = load_real_time_flags_from_seed(version_tag, "S4_Adversarial", seed_start)
    if real_time_flags:
        sim.results['real_time_flags'] = real_time_flags
        sim.real_time_flags = real_time_flags  # Also set as attribute for plotting functions
        logger.info(f"Loaded real_time_flags from seed JSON with {len(real_time_flags)} time steps")
    
    # Fallback: Ensure class index sets exist for plotting (avoid empty/flat panels)
    if hasattr(sim, 'adversary_indices') and sim.adversary_indices is not None:
        try:
            if not hasattr(sim, 'normal_indices') or len(sim.normal_indices) == 0:
                sim.normal_indices = np.setdiff1d(np.arange(sim.num_devices), sim.adversary_indices)
            # Provide pure class aliases expected by plotters
            if not hasattr(sim, 'pure_adversary_indices') or len(sim.pure_adversary_indices) == 0:
                sim.pure_adversary_indices = np.array(sim.adversary_indices, dtype=int)
            if not hasattr(sim, 'pure_malfunctioning_indices'):
                sim.pure_malfunctioning_indices = np.array([], dtype=int)
            if not hasattr(sim, 'malicious_malfunctioning_indices'):
                sim.malicious_malfunctioning_indices = np.array([], dtype=int)
        except Exception as e:
            logger.warning(f"Failed to create class index sets: {e}")
    
    # Add attack timeline if available (needed for some S4 plots)
    # Try to load from CSV file (saved by save_results) - FIXED: use version_dir, not main_dir
    attack_timeline_csv = version_dir / "attack_timeline.csv"
    if attack_timeline_csv.exists():
        try:
            import pandas as pd
            attack_df = pd.read_csv(attack_timeline_csv)
            # Convert to list of lists format expected by visualization
            attack_timeline = []
            for t in range(sim.num_time_steps):
                events_at_t = attack_df[attack_df['time_step'] == t].to_dict('records')
                attack_timeline.append(events_at_t)
            sim.results['attack_timeline'] = attack_timeline
            logger.info(f"Loaded attack timeline: {len(attack_timeline)} time steps")
        except Exception as e:
            logger.warning(f"Failed to load attack timeline CSV: {e}")
            # Create empty timeline as fallback
            sim.results['attack_timeline'] = [[] for _ in range(sim.num_time_steps)]
    else:
        # Create empty timeline as fallback
        # Get num_time_steps from trust_evolution or use default
        if trust_evolution is not None:
            sim.num_time_steps = trust_evolution.shape[0]
        else:
            sim.num_time_steps = 100  # Default
        sim.results['attack_timeline'] = [[] for _ in range(sim.num_time_steps)]
    
    # Ensure num_time_steps is set correctly
    if not hasattr(sim, 'num_time_steps') or sim.num_time_steps is None:
        if trust_evolution is not None:
            sim.num_time_steps = trust_evolution.shape[0]
        else:
            sim.num_time_steps = 100  # Default
    
    # Generate visualizations
    try:
        # S4 doesn't use filtering (shows all types for detection/defense evaluation)
        sim.generate_visualizations()
        logger.info("✅ S4 aggregated images generated")
        return True
    except Exception as e:
        logger.error(f"Failed to generate S4 images: {e}")
        import traceback
        traceback.print_exc()
        return False


def _load_s56_seeds(version_tag: str, scenario_dir: str):
    """Load all seed JSONs for S5/S6, returning list of metric dicts."""
    version_dir = Path(f"results/{scenario_dir}/{version_tag}")
    if not version_dir.exists():
        return []
    seeds = []
    for sf in sorted(version_dir.glob("seed-*.json")):
        try:
            with open(sf, "r") as f:
                seeds.append(json.load(f))
        except Exception:
            continue
    return seeds


def _save_agg_fig(fig, version_tag: str, scenario_dir: str, name: str):
    out_dir = Path(f"docs/images/{version_tag}/{scenario_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_s5_aggregated_images(version_tag: str, seed_start: int, total_seeds: int) -> bool:
    """Aggregate S5 (dependency-locality) seeds and produce images."""
    logger.info(f"Generating S5 aggregated images (version: {version_tag})")
    seeds = _load_s56_seeds(version_tag, "S5_Locality")
    if not seeds:
        logger.warning("No S5 seed files found")
        return False

    import matplotlib.pyplot as plt

    n = len(seeds)
    baseline = [s["metrics"]["t_v_baseline"] for s in seeds]
    degraded = [s["metrics"]["t_v_degraded"] for s in seeds]
    drops = [s["metrics"]["exposed_drop"] for s in seeds]
    mec0_drops = [s["metrics"].get("mec0_drop") for s in seeds if s["metrics"].get("mec0_drop") is not None]
    mec1_drops = [s["metrics"].get("mec1_drop") for s in seeds if s["metrics"].get("mec1_drop") is not None]

    # Figure 1: baseline vs degraded service trust (mean +/- std)
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = [0, 1]
    means = [np.mean(baseline), np.mean(degraded)]
    stds = [np.std(baseline), np.std(degraded)]
    ax.bar(xs, means, yerr=stds, capsize=6, color=["#4c72b0", "#dd8452"], alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Baseline (healthy)", "Degraded (MEC-0 failed)"])
    ax.set_ylabel("Service vertical trust T_V(s,t)")
    ax.set_ylim(0, 1)
    ax.set_title("S5 Locality: service trust before/after shared-MEC failure")
    ax.grid(True, alpha=0.3, axis="y")
    _save_agg_fig(fig, version_tag, "S5_Locality", "baseline_vs_degraded_trust")

    # Figure 2: component drop comparison (exposed MEC-0 vs unexposed MEC-1)
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Exposed MEC-0", "Unexposed MEC-1"]
    vals = [float(np.mean(mec0_drops)) if mec0_drops else 0.0,
            float(np.mean(mec1_drops)) if mec1_drops else 0.0]
    errs = [float(np.std(mec0_drops)) if mec0_drops else 0.0,
            float(np.std(mec1_drops)) if mec1_drops else 0.0]
    ax.bar(labels, vals, yerr=errs, capsize=6, color=["#c44e52", "#55a868"], alpha=0.85)
    ax.set_ylabel("Drop in component marginal trust")
    ax.set_title("S5 Locality: path-aware attribution (failed vs unaffected MEC)")
    ax.grid(True, alpha=0.3, axis="y")
    _save_agg_fig(fig, version_tag, "S5_Locality", "component_drop_comparison")

    # Figure 3: exposed drop distribution across seeds
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(drops, bins=max(5, n // 2), color="#8172b3", alpha=0.75, edgecolor="black")
    ax.set_xlabel("Exposed trust drop (baseline - degraded)")
    ax.set_ylabel("Number of seeds")
    ax.set_title("S5 Locality: distribution of exposed-path trust drop across seeds")
    ax.grid(True, alpha=0.3, axis="y")
    _save_agg_fig(fig, version_tag, "S5_Locality", "exposed_drop_distribution")

    logger.info("S5 aggregated: %d seeds, mean drop=%.4f", n, float(np.mean(drops)))
    return True


def generate_s6_aggregated_images(version_tag: str, seed_start: int, total_seeds: int) -> bool:
    """Aggregate S6 (recovery) seeds and produce images."""
    logger.info(f"Generating S6 aggregated images (version: {version_tag})")
    seeds = _load_s56_seeds(version_tag, "S6_Recovery")
    if not seeds:
        logger.warning("No S6 seed files found")
        return False

    import matplotlib.pyplot as plt

    n = len(seeds)
    normal = [s["metrics"]["t_v_normal"] for s in seeds]
    degraded = [s["metrics"]["t_v_degraded"] for s in seeds]
    recovered = [s["metrics"]["t_v_recovered"] for s in seeds]
    drops = [s["metrics"]["drop"] for s in seeds]
    recovs = [s["metrics"]["recovery_gain"] for s in seeds]

    # Figure 1: three-phase trust evolution (mean +/- std)
    fig, ax = plt.subplots(figsize=(7, 5))
    phases = ["Normal", "Degraded", "Recovered"]
    means = [np.mean(normal), np.mean(degraded), np.mean(recovered)]
    stds = [np.std(normal), np.std(degraded), np.std(recovered)]
    ax.bar(range(3), means, yerr=stds, capsize=6, color=["#55a868", "#c44e52", "#4c72b0"], alpha=0.85)
    ax.set_xticks(range(3))
    ax.set_xticklabels(phases)
    ax.set_ylabel("Service vertical trust T_V(s,t)")
    ax.set_ylim(0, 1)
    ax.set_title("S6 Recovery: trust across normal/degraded/recovered phases")
    ax.grid(True, alpha=0.3, axis="y")
    _save_agg_fig(fig, version_tag, "S6_Recovery", "three_phase_trust")

    # Figure 2: drop and recovery
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Drop (normal->degraded)", "Recovery (degraded->recovered)"]
    vals = [float(np.mean(drops)), float(np.mean(recovs))]
    errs = [float(np.std(drops)), float(np.std(recovs))]
    ax.bar(labels, vals, yerr=errs, capsize=6, color=["#c44e52", "#55a868"], alpha=0.85)
    ax.set_ylabel("Change in service trust")
    ax.set_title("S6 Recovery: degradation drop and recovery gain")
    ax.grid(True, alpha=0.3, axis="y")
    _save_agg_fig(fig, version_tag, "S6_Recovery", "drop_and_recovery")

    # Figure 3: recovered vs normal (scatter of seed pairs)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(normal, recovered, color="#4c72b0", alpha=0.7, s=60)
    lim = [min(min(normal), min(recovered)) - 0.02, max(max(normal), max(recovered)) + 0.02]
    ax.plot(lim, lim, "k--", alpha=0.5, label="recovered = normal")
    ax.set_xlabel("Normal trust")
    ax.set_ylabel("Recovered trust")
    ax.set_title("S6 Recovery: recovered vs normal trust (per seed)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save_agg_fig(fig, version_tag, "S6_Recovery", "recovered_vs_normal")

    logger.info("S6 aggregated: %d seeds, mean drop=%.4f, mean recovery=%.4f", n,
                float(np.mean(drops)), float(np.mean(recovs)))
    return True


def generate_all_aggregated_images(version_tag: str, scenarios: list = None, manuscript_filter: Optional[str] = None) -> Dict[str, bool]:
    """
    Generate aggregated images for all specified scenarios.
    
    Args:
        version_tag: Version tag to locate seed JSON files
        scenarios: List of scenario names (e.g., ["S1", "S3", "S4"]). If None, generates for all.
        
    Returns:
        Dictionary mapping scenario names to success status
    """
    if scenarios is None:
        scenarios = ["S1", "S2", "S3", "S4"]
    
    def get_seed_range(scenario_name: str):
        """Detect seed range for a specific scenario"""
        scenario_dir_map = {
            "S1": "S1_HorizontalOnly",
            "S2": "S2_VerticalOnly",
            "S3": "S3_JointTrust",
            "S4": "S4_Adversarial",
            "S5": "S5_Locality",
            "S6": "S6_Recovery",
        }
        
        scenario_dir = scenario_dir_map.get(scenario_name)
        if not scenario_dir:
            return 1001, 20  # Default
        
        version_dir = Path(f"results/{scenario_dir}/{version_tag}")
        if version_dir.exists():
            seed_files = sorted(
                version_dir.glob("seed-*.json"),
                key=lambda path: int(path.stem.split("-")[1]),
            )
            if seed_files:
                actual_seeds = len(seed_files)
                first_seed = int(seed_files[0].stem.split('-')[1])
                last_seed = int(seed_files[-1].stem.split('-')[1])
                logger.info(f"Found {actual_seeds} seeds for {scenario_name} ({first_seed} to {last_seed})")
                return first_seed, actual_seeds
        
        return 1001, 20  # Default if not found
    
    results = {}
    
    if "S1" in scenarios:
        seed_start, total_seeds = get_seed_range("S1")
        results['S1'] = generate_s1_aggregated_images(version_tag, seed_start, total_seeds, manuscript_filter=manuscript_filter)
    
    if "S3" in scenarios:
        seed_start, total_seeds = get_seed_range("S3")
        results['S3'] = generate_s3_aggregated_images(version_tag, seed_start, total_seeds, manuscript_filter=manuscript_filter)
    
    if "S4" in scenarios:
        seed_start, total_seeds = get_seed_range("S4")
        results['S4'] = generate_s4_aggregated_images(version_tag, seed_start, total_seeds)

    if "S5" in scenarios:
        seed_start, total_seeds = get_seed_range("S5")
        results['S5'] = generate_s5_aggregated_images(version_tag, seed_start, total_seeds)

    if "S6" in scenarios:
        seed_start, total_seeds = get_seed_range("S6")
        results['S6'] = generate_s6_aggregated_images(version_tag, seed_start, total_seeds)

    # S2 doesn't need aggregation (no detection diagrams)
    if "S2" in scenarios:
        seed_start, _ = get_seed_range("S2")
        results['S2'] = generate_s2_visualizations_from_saved_outputs(
            version_tag, seed_start
        )
    
    return results


if __name__ == "__main__":
    """Main entry point when called directly"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate aggregated images from existing results")
    parser.add_argument("--version", type=str, default="13.09.04", help="Version tag")
    parser.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3", "S4"], help="Scenarios to generate")
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"GENERATING AGGREGATED IMAGES FROM EXISTING RESULTS")
    print(f"Version: {args.version}")
    print(f"{'='*80}")
    print("This script will generate images using aggregated data from all seeds")
    print("without running new simulations or overwriting existing results.\n")
    
    results = generate_all_aggregated_images(args.version, args.scenarios)
    
    print(f"\n{'='*80}")
    print("IMAGE GENERATION COMPLETE")
    print(f"{'='*80}")
    print("Results:")
    for scenario, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  {scenario}: {status}")
    print(f"{'='*80}\n")
    
    # Print location of generated images
    print("Generated images are saved to:")
    for scenario in args.scenarios:
        img_dir = f"docs/images/{args.version}/{scenario}"
        if os.path.exists(img_dir):
            print(f"  {img_dir}/")
