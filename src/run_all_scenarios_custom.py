#!/usr/bin/env python3
"""
Run the configured trust scenarios with configurable seeds.
Exports results to LaTeX tables and generates PNG images, then compiles PDF.

USAGE:
    Edit the CONFIGURATION SECTION below, then run:
    python run_all_scenarios_custom.py
    
    To regenerate tables and aggregate images from existing data only:
    Set GENERATE_IMAGES_ONLY = True in the configuration section, then run normally.
    
    NO COMMAND-LINE ARGUMENTS - all settings are in the configuration section.

IMPORTANT:
    - Each VERSION_TAG creates its own folder to prevent overwriting
    - Set PRESERVE_PREVIOUS_RESULTS = True to use version-specific folders
    - Previous versions are kept in their own folders (results/{SCENARIO}/{VERSION}/)
    - Warnings are shown before overwriting any files
"""

import sys
import os
import argparse
from pathlib import Path
import subprocess
import time
from datetime import datetime
import random
import numpy as np
from typing import Optional
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import SimulationConfig

# ============================================================================
# CONFIGURATION SECTION - MODIFY THESE VALUES AS NEEDED
# ============================================================================
# ALL SETTINGS ARE IN THIS SECTION. NO COMMAND-LINE ARGUMENTS NEEDED.
# Each version creates its own folder to prevent overwriting previous results.

# ===== PRIORITY 1: VERSION AND DATA PRESERVATION =====

# Image-only mode (skip simulations and regenerate tables/aggregate figures from existing results)
GENERATE_IMAGES_ONLY = False  # Regenerate tables and aggregated images without simulations

# Version tag for results (CRITICAL: Each version gets its own folder)
# Format: "X.Y.Z" where X=major, Y=minor, Z=patch
# IMPORTANT: Different versions are stored in separate folders:
#   - Results: results/{SCENARIO}/{VERSION_TAG}/
#   - Images: docs/images/{SCENARIO}/{VERSION_TAG}/
#   - Tables: results/tables/{VERSION_TAG}/
# Change this when you want to preserve previous runs!
VERSION_TAG = "05.09.11"  # New version: reconciled hybrid trust model (full mode)

# Complete manuscript-specific YAML snapshots live in conf/<profile>/.
# Select manuscript3, manuscript4, or manuscript5 for the intended experiment.
CONFIG_PROFILE = "manuscript3"

# Preserve previous results (CRITICAL for data safety)
# True:  Results are saved to version-specific folders, previous data is NEVER deleted
# False: Results may overwrite files in main folders (NOT RECOMMENDED)
# WARNING: Even with True, CSV files in main results/{SCENARIO}/ may be overwritten
#          Individual seed JSON files are always saved to version folders
PRESERVE_PREVIOUS_RESULTS = True

# ===== PRIORITY 2: SIMULATION PARAMETERS =====

# Number of seeds per scenario (more seeds = more statistical confidence, but slower)
# - Trust computation (S1, S2, S3): 20 seeds sufficient (trust metrics are more stable)
# - Adversary detection/defense (S4): 30 seeds needed (detection metrics have higher variance)
# Per-scenario seed configuration:
# CROSS-LAYER EXPERIMENT: Testing HV divergence features for S4 detection
SEEDS_S1 = 30  # Not running S1 in this experiment
SEEDS_S2 = 30  # Not running S2 in this experiment
SEEDS_S3 = 30  # Quick test for Scenario A (early concentrated failures)
SEEDS_S4 = 30  # 30 seeds for statistical significance in detection evaluation
SEEDS_S5 = 30  # 30 seeds for dependency-locality experiment
SEEDS_S6 = 30  # 30 seeds for recovery experiment

# Run seeds in parallel (True) or sequentially (False)
RUN_SEEDS_IN_PARALLEL = True

MAX_WORKERS = 20

# Starting seed number (use different ranges to avoid overwriting previous runs)
# - 1-100: Development/testing
# - 101-200: Publication runs
# - 201+: Additional runs
# WARNING: If using same VERSION_TAG, different SEED_START ranges help avoid conflicts
SEED_START = 1  # New version seed range

# Scenarios to run (comma-separated list)
# - S1: HorizontalTrust (Horizontal Only Trust)
# - S2: VerticalTrust (Vertical Only Trust with infrastructure failures)
# - S3: JointTrust (Horizontal + Vertical fusion; alpha learning)
# - S4: HybridResilience (Joint Trust + adversary attacks + infra failures)
# - S5: Locality (path-aware locality of infrastructure trust)
# - S6: Recovery (trust recovery after infrastructure restoration)
#
# S4 IS DELIBERATELY EXCLUDED from the results set: it applies a
# scenario-specific adversary-detection and defence logic that is not part of
# the trust model, and it is reserved for Manuscripts #4/#5. Running it here
# would mix two different models in one results table. Adversary devices are
# also out of scope for Manuscript #3.
SCENARIOS = "S1,S2,S3,S5,S6"  # Main manuscript scenarios (S4 excluded by design)

# Use quick mode (faster, less accurate) - NOT recommended for publication
# Set to True for faster testing, False for publication-ready results
# It just uses 100 devices instead of 1000 devices
QUICK_MODE = False  # Full mode (1000 devices) for publication-ready results

# S4 Lightweight Detection (enabled by default for performance)
# Set to True to use lightweight real-time detection (faster, ~10x speedup)
# Set to False to use full detection with all criteria (slower, more accurate)
# Default: True (recommended for most use cases)
# Note: Post-simulation detection always uses full criteria for evaluation
S4_LIGHTWEIGHT_DETECTION = False

# ===== PRIORITY 3: POST-PROCESSING OPTIONS =====

# Export results to LaTeX tables
# Set to True to export aggregated statistics to results/tables/{VERSION_TAG}/
# WARNING: This will create/update files in results/tables/{VERSION_TAG}/
EXPORT_TO_LATEX = True  # Required for manuscript compilation

# Compile LaTeX PDF
# Set to True to compile PDF after export
# WARNING: This will overwrite docs/main.pdf
COMPILE_PDF = False

# Auto-answer prompts (set to True to skip all prompts)
AUTO_YES = True

# Clean folders before running (set to True to delete results/ and docs/images/ before test)
CLEAN_BEFORE_RUN = False  # Don't clean for quick test - preserve existing results

# Manuscript filter for figure generation (for cross-manuscript diagram strategy)
# Options: None (default, show all types), 'm1' (Manuscript #1: normal+malfunctioning only),
#          'm2' (Manuscript #2: all types), 'm3' (Manuscript #3: all types)
# See Project-Chronicle/separation/diagram_issues/ for strategy details
MANUSCRIPT_FILTER = None  # Standard figures (S4 doesn't use filtering, but malfunctioning devices are excluded from correlation diagram)
# NOTE: For validation, we'll test both filtered and unfiltered figures

# ===== PRIORITY 4: FIGURE GENERATION NOTES =====
#
# FIGURE ORGANIZATION:
# - Primary figures (included in manuscript): Generated automatically for each scenario
# - Supplementary figures: Generated but not included in main manuscript
#
# S3 FIGURES:
# - joint_trust_evolution_smoothed.png: Primary figure showing H/V/Joint trust evolution
# - s3_realistic_joint_trust_evolution.png: Supplementary (4-panel breakdown, normal vs malfunctioning)
# - malfunction_triage_panel.png: Primary figure for malfunction analysis
# - cross_layer_features.png: Primary figure for cross-layer feature analysis
#
# INFRASTRUCTURE FIGURES:
# - combined_trust_qos_attack.png: Primary (3-panel vertical, unified temporal view)
# - infrastructure_behavior_impact_analysis.png: Primary (1x3 grid, infrastructure layer trust correlations)
# - combined_scenario_analysis.png: Primary (2x2 grid, device-level trust correlations)
#
# S4 FIGURES:
# - trust_evolution_attacks.png: Primary (1x3 horizontal layout: trust evolution, attack timeline, resilience metrics)
# - adversary_detection_performance.png: Primary (ROC/PR curves and detection metrics)
# - network_resilience.png: Primary (network resilience analysis)
#
# NOTE: All figures are generated automatically. The manuscript includes primary figures only.
# Supplementary figures are available in results folders for detailed analysis.

# ============================================================================
# WARNINGS AND NOTES
# ============================================================================
# 
# FILE OVERWRITE WARNINGS:
# 1. CSV files in results/{SCENARIO}/ (trust_evolution.csv, simulation_summary.csv, etc.)
#    may be overwritten by the last seed run. Individual seed JSON files are safe in
#    version folders: results/{SCENARIO}/{VERSION_TAG}/seed-{N}.json
#
# 2. Images in docs/images/{SCENARIO}/ may be overwritten. To preserve images,
#    use different VERSION_TAG or manually copy them before running.
#
# 3. LaTeX export creates/updates files in results/tables/{VERSION_TAG}/
#    Previous versions in other folders are NOT affected.
#
# 4. PDF compilation overwrites docs/main.pdf. Previous PDFs are NOT backed up.
#
# RECOMMENDED WORKFLOW:
# - For new experiments: Change VERSION_TAG to a new version (e.g., "5.8.05")
# - For image updates only: Keep same VERSION_TAG, set PRESERVE_PREVIOUS_RESULTS = True
# - For full runs: Use VERSION_TAG matching your publication version
#
# FIGURE GENERATION:
# - All primary figures are generated automatically for each scenario
# - Supplementary figures (e.g., s3_realistic_joint_trust_evolution.png) are generated
#   but not included in the main manuscript to avoid redundancy
# - See PRIORITY 4 section above for detailed figure organization notes
#
# ============================================================================
# END OF CONFIGURATION SECTION
# ============================================================================

def run_seed_worker(args_tuple):
    """
    Worker function for parallel seed execution.
    Handles logging and config in multiprocessing context.
    
    Args:
        args_tuple: Tuple of (scenario_name, seed, seed_index, total_seeds, quick_mode, version_tag, seed_start, s4_lightweight, config_profile)
    
    Returns:
        Tuple of (scenario_name, seed, success, error_message)
    """
    scenario_name, seed, seed_index, total_seeds, quick_mode, version_tag, seed_start, s4_lightweight, config_profile, frozen_input_dir = args_tuple
    
    try:
        # Initialize logging in worker process (needed for multiprocessing)
        from utils.logging_config import configure_logging, get_logger
        configure_logging(verbose=False)
        worker_logger = get_logger(f'Worker_{scenario_name}_seed{seed}')
        worker_logger.info(f"Worker starting: {scenario_name} seed {seed} ({seed_index}/{total_seeds})")
        
        # Set random seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        
        # Set version in environment for simulation classes to use
        if version_tag:
            os.environ['SIM_VERSION'] = version_tag
            os.environ['FIG_VERSION'] = version_tag
        
        # Set seed position info for image generation control
        # During parallel execution, skip individual image generation (only aggregate at end)
        # Set SEED_INDEX to a middle value to skip individual images
        if total_seeds > 1:
            # Skip individual image generation during parallel runs
            # Only first and last seeds generate images, but in parallel we skip all
            # and generate aggregated images after all seeds complete
            # S2 has no aggregate-image generator, so let its first seed produce
            # representative full-run figures.
            image_seed_index = (
                '1' if scenario_name == "S2" and seed_index == 1 else '2'
            )
            os.environ['SEED_INDEX'] = image_seed_index
        else:
            os.environ['SEED_INDEX'] = '1'
        os.environ['TOTAL_SEEDS'] = str(total_seeds)
        os.environ['SEED_START'] = str(seed_start)
        os.environ['SAVE_SHARED_OUTPUTS'] = (
            '1' if seed == seed_start else '0'
        )
        
        # Each worker needs its own config instance
        config = SimulationConfig(
            quick_mode=quick_mode, config_profile=config_profile
        )
        
        # Run the appropriate simulation
        if scenario_name == "S1":
            from simulation_scenarios.horizontal_only import HorizontalOnlySimulation
            sim = HorizontalOnlySimulation(config=config, seed=seed, frozen_input_dir=frozen_input_dir)
            success = sim.run_simulation()
            
        elif scenario_name == "S2":
            from simulation_scenarios.vertical_only import VerticalOnlySimulation
            sim = VerticalOnlySimulation(config=config, seed=seed, frozen_input_dir=frozen_input_dir)
            success = sim.run_simulation()
            
        elif scenario_name == "S3":
            from simulation_scenarios.joint_trust import JointTrustSimulation
            sim = JointTrustSimulation(config=config, seed=seed, frozen_input_dir=frozen_input_dir)
            success = sim.run_simulation()
            
        elif scenario_name == "S4":
            # Set lightweight detection option via environment variable
            if s4_lightweight:
                os.environ['S4_USE_LIGHTWEIGHT_DETECTION'] = '1'
            else:
                os.environ['S4_USE_LIGHTWEIGHT_DETECTION'] = '0'
            from simulation_scenarios.adversarial import AdversarialSimulation
            sim = AdversarialSimulation(config=config, seed=seed)
            success = sim.run_simulation()
            
        elif scenario_name == "S5":
            from simulation_scenarios.locality_recovery import LocalitySimulation
            sim = LocalitySimulation(config=config, seed=seed)
            success = sim.run_simulation()
            
        elif scenario_name == "S6":
            from simulation_scenarios.locality_recovery import RecoverySimulation
            sim = RecoverySimulation(config=config, seed=seed)
            success = sim.run_simulation()
            
        else:
            return (scenario_name, seed, False, f"Unknown scenario: {scenario_name}")
        
        if success:
            worker_logger.info(f"Worker completed: {scenario_name} seed {seed}")
            return (scenario_name, seed, True, None)
        else:
            return (scenario_name, seed, False, "Simulation failed")
            
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        return (scenario_name, seed, False, error_msg)


def run_scenario(
    scenario_name: str,
    seeds: list,
    quick_mode: bool = False,
    version_tag: str = None,
    manuscript_filter: Optional[str] = None,
    config_profile: str = CONFIG_PROFILE,
    max_workers: int = MAX_WORKERS,
    frozen_input_dir: Optional[str] = None,
):
    """
    Run a single scenario with multiple seeds.
    Supports both sequential and parallel execution based on RUN_SEEDS_IN_PARALLEL setting.
    
    Args:
        scenario_name: Scenario identifier (S1, S2, S3, or S4)
        seeds: List of seed values to run
        quick_mode: If True, use quick mode (faster, less accurate)
        version_tag: Version tag for organizing results in version-specific folders
        manuscript_filter: Optional filter for manuscript-specific figure variants
        config_profile: Manuscript-specific YAML snapshot used by every seed worker
        max_workers: Maximum number of concurrent seed processes
    """
    print(f"\n{'='*80}")
    print(f"Running {scenario_name} with {len(seeds)} seeds")
    if RUN_SEEDS_IN_PARALLEL and len(seeds) > 1:
        print(
            f"Mode: PARALLEL (using "
            f"{min(max_workers, len(seeds), multiprocessing.cpu_count())} workers)"
        )
    else:
        print(f"Mode: SEQUENTIAL")
    if version_tag:
        print(f"Version: {version_tag} (results saved to version-specific folders)")
    print(f"{'='*80}\n")
    
    # Set version in environment for simulation classes to use
    if version_tag:
        os.environ['SIM_VERSION'] = version_tag
        os.environ['FIG_VERSION'] = version_tag
    print(f"Configuration profile: {config_profile}")
    
    # Set manuscript filter in environment for visualization functions
    if manuscript_filter:
        os.environ['MANUSCRIPT_FILTER'] = manuscript_filter
    elif 'MANUSCRIPT_FILTER' in os.environ:
        # Clear if not provided
        del os.environ['MANUSCRIPT_FILTER']
    
    seed_start = seeds[0]
    total_seeds = len(seeds)
    
    # Parallel execution path
    if RUN_SEEDS_IN_PARALLEL and len(seeds) > 1:
        # Use spawn method on Windows for better compatibility
        if sys.platform == 'win32':
            multiprocessing.set_start_method('spawn', force=True)
        
        # Prepare arguments for each seed
        all_args = []
        for i, seed in enumerate(seeds, 1):
            all_args.append((
                scenario_name, seed, i, total_seeds, quick_mode, version_tag,
                seed_start, S4_LIGHTWEIGHT_DETECTION, config_profile, frozen_input_dir
            ))
        
        # Determine number of workers (limit to number of seeds or CPU cores)
        worker_count = min(max_workers, len(seeds), multiprocessing.cpu_count())
        print(f"Executing {len(seeds)} seeds with {worker_count} parallel workers...")
        
        results = {}
        aggregation_success = True
        start_time = time.time()
        
        # Execute seeds in parallel
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            # Submit all tasks
            future_to_seed = {executor.submit(run_seed_worker, args): args[1] for args in all_args}
            
            # Collect results as they complete
            completed = 0
            for future in as_completed(future_to_seed):
                completed += 1
                seed_val = future_to_seed[future]
                try:
                    result = future.result()
                    scenario, seed, success, error = result
                    if success:
                        print(f"✅ [{completed}/{len(seeds)}] {scenario_name} seed {seed} completed")
                        results[seed] = True
                    else:
                        print(f"❌ [{completed}/{len(seeds)}] {scenario_name} seed {seed} failed: {error}")
                        results[seed] = False
                except Exception as e:
                    print(f"❌ [{completed}/{len(seeds)}] {scenario_name} seed {seed_val} raised exception: {e}")
                    results[seed_val] = False
        
        duration = time.time() - start_time
        successful = sum(1 for v in results.values() if v)
        failed = len(results) - successful
        
        print(f"\n{scenario_name} parallel execution completed:")
        print(f"  Duration: {duration:.1f} seconds")
        print(f"  Successful: {successful}/{len(seeds)}")
        if failed > 0:
            print(f"  Failed: {failed}/{len(seeds)}")
        
        # After all seeds complete, generate aggregated images
        # Wait a moment to ensure all file handles are closed and files are synced to disk
        if successful > 0 and version_tag:
            time.sleep(0.5)  # Brief delay to ensure file system sync
            
            print(f"\nGenerating aggregated images for {scenario_name}...")
            print(f"  Aggregating data from {successful} successful seed runs...")
            try:
                from visualization.generate_aggregated_images import generate_all_aggregated_images
                # Generate aggregated images for this scenario only
                # This function automatically detects all seed JSON files and aggregates them
                agg_results = generate_all_aggregated_images(version_tag, scenarios=[scenario_name], manuscript_filter=manuscript_filter)
                if agg_results.get(scenario_name, False):
                    print(f"✅ Aggregated images generated for {scenario_name}")
                else:
                    aggregation_success = False
                    print(f"⚠️  Failed to generate aggregated images for {scenario_name}")
            except Exception as e:
                aggregation_success = False
                print(f"⚠️  Warning: Failed to generate aggregated images: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"\n{scenario_name} completed with {len(seeds)} seeds\n")
        return successful == len(seeds) and aggregation_success
    
    # Sequential execution path (original code)
    else:
        seed_results = []
        for i, seed in enumerate(seeds, 1):
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {scenario_name} - Seed {i}/{len(seeds)}: {seed}")
            
            # Set random seeds for reproducibility
            random.seed(seed)
            np.random.seed(seed)
            
            # Set seed position info for image generation control
            os.environ['SEED_INDEX'] = str(i)  # 1-based index
            os.environ['TOTAL_SEEDS'] = str(len(seeds))
            os.environ['SEED_START'] = str(seed_start)  # Store seed start for aggregation
            os.environ['SAVE_SHARED_OUTPUTS'] = '1' if i == 1 else '0'
            
            config = SimulationConfig(
                quick_mode=quick_mode, config_profile=config_profile
            )
            
            if scenario_name == "S1":
                from simulation_scenarios.horizontal_only import HorizontalOnlySimulation
                sim = HorizontalOnlySimulation(config=config, seed=seed, frozen_input_dir=frozen_input_dir)
                success = sim.run_simulation()
                
            elif scenario_name == "S2":
                from simulation_scenarios.vertical_only import VerticalOnlySimulation
                sim = VerticalOnlySimulation(config=config, seed=seed, frozen_input_dir=frozen_input_dir)
                success = sim.run_simulation()
                
            elif scenario_name == "S3":
                from simulation_scenarios.joint_trust import JointTrustSimulation
                sim = JointTrustSimulation(config=config, seed=seed, frozen_input_dir=frozen_input_dir)
                success = sim.run_simulation()
                
            elif scenario_name == "S4":
                # Set lightweight detection option via environment variable
                if S4_LIGHTWEIGHT_DETECTION:
                    os.environ['S4_USE_LIGHTWEIGHT_DETECTION'] = '1'
                else:
                    os.environ['S4_USE_LIGHTWEIGHT_DETECTION'] = '0'
                from simulation_scenarios.adversarial import AdversarialSimulation
                sim = AdversarialSimulation(config=config, seed=seed)
                success = sim.run_simulation()
            elif scenario_name == "S5":
                from simulation_scenarios.locality_recovery import LocalitySimulation
                sim = LocalitySimulation(config=config, seed=seed)
                success = sim.run_simulation()
            elif scenario_name == "S6":
                from simulation_scenarios.locality_recovery import RecoverySimulation
                sim = RecoverySimulation(config=config, seed=seed)
                success = sim.run_simulation()
            else:
                print(f"ERROR: Unknown scenario {scenario_name}")
                continue
            
            if not success:
                print(f"WARNING: {scenario_name} seed {seed} may have failed")
            seed_results.append(bool(success))
        
        successful = len(seed_results) == len(seeds) and all(seed_results)
        print(f"\n{scenario_name} completed with {len(seeds)} seeds\n")
        return successful

def export_to_latex(version: str = "5.8.26", scenarios: Optional[list] = None):
    """Export results to LaTeX tables"""
    print(f"\n{'='*80}")
    print(f"Exporting results to LaTeX tables (version {version})")
    print(f"{'='*80}\n")
    
    export_script = ROOT_DIR / "analysis" / "utils" / "export_latex_tables.py"
    if not export_script.exists():
        print(f"ERROR: Export script not found at {export_script}")
        return False
    
    try:
        command = [sys.executable, str(export_script), "--version", version]
        if scenarios:
            command.extend(["--scenarios", ",".join(scenarios)])
        result = subprocess.run(
            command,
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
        if result.stderr:
            print("Warnings:", result.stderr)
        if result.returncode != 0:
            print(f"ERROR: LaTeX table export failed with exit code {result.returncode}.")
            return False
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Export failed with return code {e.returncode}")
        print(e.stdout)
        print(e.stderr)
        return False

def compile_latex():
    """Compile LaTeX PDF"""
    print(f"\n{'='*80}")
    print("Compiling LaTeX PDF")
    print(f"{'='*80}\n")
    
    compile_script = ROOT_DIR / "docs" / "compile_latex.bat"
    if not compile_script.exists():
        print(f"ERROR: Compile script not found at {compile_script}")
        return False
    
    try:
        result = subprocess.run(
            [str(compile_script)],
            cwd=ROOT_DIR / "docs",
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
        if result.stderr:
            print("Warnings:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: LaTeX compilation failed with return code {e.returncode}")
        print(e.stdout)
        print(e.stderr)
        return False

def check_existing_files(version_tag: str, scenarios: list):
    """Check for existing files that might be overwritten and warn user"""
    warnings = []
    
    # Only check if folders exist (skip if CLEAN_BEFORE_RUN was used)
    for scenario in scenarios:
        # Check main CSV files (only if folder exists)
        scenario_dir = f"results/{scenario}"
        if os.path.exists(scenario_dir):
            csv_files = [
                f"results/{scenario}/simulation_summary.csv",
                f"results/{scenario}/trust_evolution.csv",
            ]
            for csv_file in csv_files:
                if os.path.exists(csv_file):
                    warnings.append(f"  - {csv_file} (may be overwritten by last seed)")
        
        # Check images (only if folder exists)
        image_dir = f"docs/images/{scenario}"
        if os.path.exists(image_dir):
            image_count = len([f for f in os.listdir(image_dir) if f.endswith('.png')])
            if image_count > 0:
                warnings.append(f"  - {image_dir}/ (contains {image_count} images, may be overwritten)")
    
    # Check LaTeX tables (only if folder exists)
    if os.path.exists(f"results/tables/{version_tag}"):
        warnings.append(f"  - results/tables/{version_tag}/ (will be updated if EXPORT_TO_LATEX=True)")
    
    # Check PDF (only if file exists)
    if os.path.exists("docs/main.pdf"):
        warnings.append(f"  - docs/main.pdf (will be overwritten if COMPILE_PDF=True)")
    
    return warnings

def generate_images_only(
    version_tag: str,
    manuscript_filter: Optional[str] = None,
    scenarios: Optional[str] = None,
):
    """
    Generate aggregated images from existing results with the specified version tag.
    This function loads all seed JSON files, aggregates the data, and generates images.
    
    Args:
        version_tag: Version tag for results
        manuscript_filter: Optional filter for manuscript-specific variants
            - 'm1': Show only normal and malfunctioning devices (Manuscript #1)
            - 'm2': Show all types (Manuscript #2, no filtering)
            - 'm3': Show all types (Manuscript #3, no filtering)
            - None: Show all types (default, backward compatible)
    """
    print(f"\n{'='*80}")
    print(f"Generating aggregated images from existing data (version: {version_tag})")
    print(f"{'='*80}\n")
    scenario_codes = [
        scenario.strip().upper()
        for scenario in (scenarios or SCENARIOS).split(",")
        if scenario.strip()
    ]
    if not scenario_codes:
        raise ValueError("No scenarios were configured for image-only generation.")
    unknown_scenarios = set(scenario_codes) - {"S1", "S2", "S3", "S4", "S5", "S6"}
    if unknown_scenarios:
        raise ValueError(
            "Unknown image-only scenarios: " + ", ".join(sorted(unknown_scenarios))
        )
    
    # First, export LaTeX tables
    export_script = ROOT_DIR / "analysis" / "utils" / "export_latex_tables.py"
    table_scenarios = [
        scenario for scenario in scenario_codes if scenario in {"S1", "S2", "S3", "S4"}
    ]
    if export_script.exists() and table_scenarios:
        print(
            f"Exporting LaTeX tables for version {version_tag} "
            f"(scenarios: {', '.join(table_scenarios)})..."
        )
        result = subprocess.run(
            [sys.executable, str(export_script), 
             "--version", version_tag,
             "--scenarios", ",".join(table_scenarios)],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False
        )
        print(result.stdout)
        if result.stderr:
            print("Warnings:", result.stderr)
    
    # Then, generate aggregated images
    try:
        from visualization.generate_aggregated_images import generate_all_aggregated_images
        
        print(f"\nGenerating aggregated images for version {version_tag}...")
        results = generate_all_aggregated_images(
            version_tag,
            scenarios=scenario_codes,
            manuscript_filter=manuscript_filter,
        )
        if "S2" in scenario_codes and results.get("S2"):
            from visualization.generate_actual_s2_trust_correlation import (
                generate_actual_s2_trust_correlation,
            )

            actual_figure = generate_actual_s2_trust_correlation(
                version_tag, ROOT_DIR
            )
            print(f"Generated actual S2 trust-correlation figure: {actual_figure}")
        
        success = all(results.values())
        if success:
            try:
                from utils.results_utils import mirror_version_to_flat
                mirror_version_to_flat(version_tag)
            except Exception as exc:
                print(f"⚠️  Warning: Failed to mirror images to flat folders: {exc}")
            print(f"\n{'='*80}")
            print(f"SUCCESS: Aggregated images generated for version {version_tag}")
            print(f"{'='*80}")
            return True
        else:
            print(f"\n{'='*80}")
            print(f"WARNING: Some image generation failed")
            print(f"{'='*80}")
            return False
    except Exception as e:
        print(f"ERROR: Failed to generate aggregated images: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """
    Main execution function. Defaults come from the configuration section;
    command-line options can override the scenario run settings.
    
    To export results only from existing data, set GENERATE_IMAGES_ONLY = True
    in the configuration section.
    """
    parser = argparse.ArgumentParser(description="Run manuscript trust scenarios.")
    parser.add_argument("--profile", choices=("manuscript3", "manuscript4", "manuscript5"))
    parser.add_argument("--scenarios", help="Comma-separated scenarios, e.g. S1,S2,S3")
    parser.add_argument("--seeds-per-scenario", type=int)
    parser.add_argument("--workers", type=int, help="Maximum concurrent seed processes")
    parser.add_argument("--frozen-input-dir", default=None,
                        help="Directory containing per-seed frozen input snapshots "
                             "{SCENARIO}_seed-{N}_inputs.json; replay them instead of "
                             "regenerating from the seed (fails loudly if a seed's file is missing)")
    parser.add_argument("--mode", choices=("full", "quick"))
    parser.add_argument("--version-tag", help="Unique tag used to preserve this run's outputs")
    parser.add_argument(
        "--manuscript-filter", choices=("m1", "m2", "m3"),
        help="Generate manuscript-specific figure variants",
    )
    args = parser.parse_args()

    if args.seeds_per_scenario is not None and args.seeds_per_scenario < 1:
        parser.error("--seeds-per-scenario must be at least 1")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")

    config_profile = args.profile or CONFIG_PROFILE
    manuscript_filter = args.manuscript_filter or MANUSCRIPT_FILTER
    # Check for export only mode (configuration setting only)
    if GENERATE_IMAGES_ONLY:
        version_tag = args.version_tag or VERSION_TAG
        print(f"\n{'='*80}")
        print(f"EXPORT MODE (version: {version_tag})")
        print(f"{'='*80}")
        print("This mode will regenerate tables and aggregate images from existing results.")
        print("It will not run simulations.")
        print(f"{'='*80}\n")
        
        success = generate_images_only(
            version_tag,
            manuscript_filter=manuscript_filter,
            scenarios=args.scenarios or SCENARIOS,
        )
        sys.exit(0 if success else 1)
    
    # Use defaults from the configuration section unless overridden by CLI.
    seed_start = SEED_START
    scenarios_str = args.scenarios or SCENARIOS
    quick_mode = (args.mode == "quick") if args.mode else QUICK_MODE
    max_workers = args.workers or MAX_WORKERS
    preserve_results = PRESERVE_PREVIOUS_RESULTS
    version_tag = args.version_tag or VERSION_TAG
    should_export_latex = EXPORT_TO_LATEX
    should_compile_pdf = COMPILE_PDF
    
    # Per-scenario seed configuration
    scenario_seeds = {
        "S1": SEEDS_S1,
        "S2": SEEDS_S2,
        "S3": SEEDS_S3,
        "S4": SEEDS_S4,
        "S5": SEEDS_S5,
        "S6": SEEDS_S6,
    }
    if args.seeds_per_scenario is not None:
        for scenario in scenarios_str.split(","):
            scenario = scenario.strip().upper()
            if scenario in scenario_seeds:
                scenario_seeds[scenario] = args.seeds_per_scenario
    
    # Validate scenarios
    valid_scenarios = {"S1", "S2", "S3", "S4", "S5", "S6"}
    scenarios = [s.strip().upper() for s in scenarios_str.split(",")]
    invalid = [s for s in scenarios if s not in valid_scenarios]
    if invalid:
        print(f"ERROR: Invalid scenarios: {invalid}")
        print(f"Valid options: {', '.join(sorted(valid_scenarios))}")
        return

    effective_config = SimulationConfig(
        quick_mode=quick_mode, config_profile=config_profile
    )
    
    # Clean folders before running if requested
    if CLEAN_BEFORE_RUN:
        import shutil
        print("\n" + "="*80)
        print("🧹 CLEANING FOLDERS BEFORE RUN")
        print("="*80)
        folders_to_clean = []
        
        # Clean results folders for each scenario
        for scenario in scenarios:
            scenario_results = f"results/{scenario}"
            if os.path.exists(scenario_results):
                folders_to_clean.append(scenario_results)
        
        # Clean docs/images folders
        for scenario in scenarios:
            scenario_images = f"docs/images/{scenario}"
            if os.path.exists(scenario_images):
                folders_to_clean.append(scenario_images)
        
        # Clean LaTeX tables
        tables_dir = f"results/tables/{version_tag}"
        if os.path.exists(tables_dir):
            folders_to_clean.append(tables_dir)
        
        if folders_to_clean:
            for folder in folders_to_clean:
                print(f"  Deleting: {folder}")
                shutil.rmtree(folder, ignore_errors=True)
            print("✅ Cleanup complete")
        else:
            print("  No folders to clean")
        print("="*80)
    
    # Warn about quick mode
    if quick_mode:
        print("\n" + "="*80)
        print("⚠️  WARNING: Running in QUICK MODE - results may not be publication-ready!")
        print("Quick mode reduces accuracy for faster testing.")
        print("="*80)
        if AUTO_YES:
            print("Auto-answering: yes (AUTO_YES=True)")
            response = "yes"
        else:
            response = input("Continue? (yes/no): ")
        if response.lower() != "yes":
            print("Aborted.")
            return
    
    # Check for existing files and warn (only if folders exist)
    warnings = check_existing_files(version_tag, scenarios)
    if warnings:
        print("\n" + "="*80)
        print("⚠️  WARNING: The following files may be overwritten or updated:")
        print("="*80)
        for warning in warnings:
            print(warning)
        print("="*80)
        if preserve_results:
            print("NOTE: PRESERVE_PREVIOUS_RESULTS=True - version-specific folders will be used")
            print("      but main CSV files may still be overwritten by the last seed run.")
        else:
            print("WARNING: PRESERVE_PREVIOUS_RESULTS=False - files may be overwritten!")
        print("="*80)
        if AUTO_YES:
            print("Auto-answering: yes (AUTO_YES=True)")
            response = "yes"
        else:
            response = input("Continue anyway? (yes/no): ")
        if response.lower() != "yes":
            print("Aborted.")
            return
    elif AUTO_YES:
        # If no warnings and AUTO_YES, just continue silently
        pass
    
    # Display run configuration
    start_time = time.time()
    print(f"\n{'='*80}")
    print(f"SIMULATION RUN CONFIGURATION")
    print(f"{'='*80}")
    print(f"Scenarios: {', '.join(scenarios)}")
    print(f"Seeds per scenario:")
    current_seed = seed_start
    for scenario in scenarios:
        num_seeds = scenario_seeds[scenario]
        print(f"  {scenario}: {num_seeds} seeds (from {current_seed} to {current_seed + num_seeds - 1})")
        current_seed += num_seeds
    print(f"Mode: {'QUICK (testing)' if quick_mode else 'FULL (publication-ready)'}")
    print(
        f"Configuration profile: {config_profile} "
        f"({effective_config.num_devices} devices, "
        f"{effective_config.num_time_steps} time steps)"
    )
    print(f"Maximum concurrent seed processes: {max_workers}")
    print(f"Version: {version_tag}")
    print(f"Version-specific folders: {'Enabled' if preserve_results else 'Disabled'}")
    print(f"LaTeX export: {'Enabled' if should_export_latex else 'Disabled'}")
    print(f"PDF compilation: {'Enabled' if should_compile_pdf else 'Disabled'}")
    print(f"{'='*80}\n")
    
    # Run scenarios with per-scenario seed counts
    current_seed = seed_start
    scenario_success = {}
    for scenario in scenarios:
        num_seeds = scenario_seeds[scenario]
        seeds = list(range(current_seed, current_seed + num_seeds))
        scenario_success[scenario] = run_scenario(
            scenario,
            seeds,
            quick_mode=quick_mode,
            version_tag=version_tag if preserve_results else None,
            manuscript_filter=manuscript_filter,
            config_profile=config_profile,
            max_workers=max_workers,
            frozen_input_dir=args.frozen_input_dir,
        )
        current_seed += num_seeds

    failed_scenarios = [
        scenario for scenario, success in scenario_success.items() if not success
    ]
    if failed_scenarios:
        print(
            "ERROR: Simulation or required aggregation failed for: "
            + ", ".join(failed_scenarios)
        )
        raise SystemExit(1)
    
    elapsed = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"All scenarios completed in {elapsed/3600:.2f} hours ({elapsed/60:.1f} minutes)")
    print(f"{'='*80}\n")
    
    # Generate infrastructure analysis images (once after all scenarios)
    print(f"\n{'='*80}")
    print(f"Generating infrastructure analysis images...")
    print(f"{'='*80}\n")
    try:
        from infrastructure_analysis.behavior_scenarios import run_infrastructure_scenarios
        run_infrastructure_scenarios()
        print("✅ Infrastructure analysis images generated")
    except Exception as e:
        print(f"⚠️  Warning: Failed to generate infrastructure images: {e}")
        import traceback
        traceback.print_exc()
    
    if "S4" in scenarios:
        try:
            from analysis.analysis_scripts.attack_duration_impact import AttackDurationAnalyzer
            analyzer = AttackDurationAnalyzer(version_tag=version_tag if preserve_results else None)
            analyzer.run_comprehensive_analysis()
            analyzer.create_visualizations("docs/images")
            print("✅ Attack duration impact analysis generated")
        except Exception as e:
            print(f"⚠️  Warning: Failed to generate attack duration analysis: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Skipping S4 attack-duration analysis; S4 was not selected.")
    
    # Generate trust factor pairplot binary (for appendix)
    try:
        from analysis.image_fixes.synthetic_image_generator import generate_trust_factor_pairplot_binary
        generate_trust_factor_pairplot_binary()
        print("✅ Trust factor pairplot binary generated")
    except Exception as e:
        print(f"⚠️  Warning: Failed to generate trust factor pairplot: {e}")
        import traceback
        traceback.print_exc()

    # Copy only after every requested figure has been produced.
    if preserve_results and version_tag:
        print(f"\n📁 Copying images to version-specific folder (version {version_tag})...")
        try:
            from utils.results_utils import copy_images_to_version, mirror_version_to_flat
            copy_images_to_version(version_tag)
            mirror_version_to_flat(version_tag)
            print(f"✅ Images copied to docs/images/{version_tag}/")
            print("   Previous version images are preserved in their respective folders")
        except Exception as e:
            print(f"⚠️  Warning: Failed to copy images to version folder: {e}")
            print("   Images may have been saved directly to docs/images/{}/".format(version_tag))
    
    # Export to LaTeX
    if should_export_latex:
        print(f"\n⚠️  Exporting to LaTeX tables (version {version_tag})...")
        export_to_latex(version_tag, scenarios=scenarios)
    
    # Compile PDF
    if should_compile_pdf:
        print(f"\n⚠️  Compiling LaTeX PDF (will overwrite docs/main.pdf)...")
        compile_latex()
    
    print(f"\n{'='*80}")
    print("ALL TASKS COMPLETED")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()
