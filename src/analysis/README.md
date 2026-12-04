# Analysis Scripts Organization

This directory contains all analysis, optimization, and utility scripts for the simulation project. The scripts are organized into logical subdirectories for easier navigation and maintenance.

## Directory Structure

```
analysis/
├── optimization/          # Scenario-specific optimization scripts (S3/S4)
├── utils/                 # Utility scripts (export, monitoring, validation)
├── analysis_scripts/      # General analysis and evaluation scripts
├── tests/                 # Test scripts
├── docs/                  # Documentation for analysis tools
├── detection_analysis/    # Detection-specific analysis (existing)
├── image_fixes/           # Image generation and fixes (existing)
├── synthetic_data_generation/  # Synthetic data generation (existing)
└── temporary_investigations/   # Temporary investigation scripts (existing)
```

## Quick Reference

### Optimization Scripts (`optimization/`)

**S4 (Adversarial Scenario) Optimization:**
- `s4_detection_weight_optimizer.py` - Optimize detection weights for S4
- `s4_threshold_sweep.py` - Find optimal detection threshold
- `s4_validate_optimized_weights.py` - Validate optimized weights with 20 seeds

**S3 (Joint Trust Scenario) Optimization:**
- `s3_detection_weight_optimizer.py` - Optimize detection weights for S3
- `s3_threshold_sweep.py` - Find optimal detection threshold
- `s3_feature_evaluation.py` - Evaluate cross-layer features with ablations

**Helper:**
- `print_optimized_weights.py` - Print optimized weights for manual copy-paste to config.py

**Example Usage:**
```bash
# S4 optimization workflow
py -3 analysis/optimization/s4_detection_weight_optimizer.py --trials 30 --seeds 101,202,303
py -3 analysis/optimization/print_optimized_weights.py --summary results/analysis/S4_weight_optimization/summary.json
py -3 analysis/optimization/s4_validate_optimized_weights.py --seeds 20
```

### Utility Scripts (`utils/`)

**Export and Validation:**
- `export_latex_tables.py` - Export results to LaTeX tables and macros
- `validate_results.py` - Validate JSON results against schema
- `check_latex_drift.py` - Check for drift between CSV summaries and LaTeX macros

**Monitoring and Automation:**
- `monitor_and_complete_tasks.py` - Monitor optimization processes and complete follow-up tasks
- `check_task_status.py` - Quick status check without waiting
- `run_task_monitor.bat` - Windows batch launcher for task monitor

**Schema:**
- `results_schema.json` - JSON schema for validation

**Example Usage:**
```bash
# Export results to LaTeX
py -3 analysis/utils/export_latex_tables.py --version 5.8.02

# Validate results
py -3 analysis/utils/validate_results.py results/S3_JointTrust

# Monitor tasks (Windows)
analysis\utils\run_task_monitor.bat
```

### Analysis Scripts (`analysis_scripts/`)

- `attack_duration_impact.py` - Analyze impact of attack duration
- `baselines_and_ablations.py` - Baseline comparisons and ablation studies
- `scalability_bench.py` - Scalability benchmarking
- `debug_s3_features.py` - Debug and inspect S3 detection features

### Test Scripts (`tests/`)

- `tests_smoke.py` - Smoke tests for validation and export functionality

### Documentation (`docs/`)

- `OPTIMIZATION_SCRIPTS_INVENTORY.md` - Complete inventory of optimization scripts
- `TASK_MONITOR_README.md` - Documentation for task monitoring and automation

## Migration Notes

**Path Updates:**
All scripts have been moved from the root `analysis/` directory to subdirectories. If you have scripts or documentation that reference the old paths, update them as follows:

- `analysis/s4_*.py` → `analysis/optimization/s4_*.py`
- `analysis/s3_*.py` → `analysis/optimization/s3_*.py`
- `analysis/export_latex_tables.py` → `analysis/utils/export_latex_tables.py`
- `analysis/validate_results.py` → `analysis/utils/validate_results.py`
- `analysis/monitor_and_complete_tasks.py` → `analysis/utils/monitor_and_complete_tasks.py`
- `analysis/check_task_status.py` → `analysis/utils/check_task_status.py`
- `analysis/print_optimized_weights.py` → `analysis/optimization/print_optimized_weights.py`

**Import Updates:**
Scripts that import from other analysis scripts may need path updates. The scripts have been updated to use relative imports where appropriate.

## Workflow Examples

### Complete S4 Optimization Workflow

```bash
# 1. Optimize weights
py -3 analysis/optimization/s4_detection_weight_optimizer.py --trials 30 --seeds 101,202,303,404,505

# 2. Print weights for config.py
py -3 analysis/optimization/print_optimized_weights.py --summary results/analysis/S4_weight_optimization/summary.json

# 3. Manually update config.py with printed weights

# 4. Validate with 20 seeds
py -3 analysis/optimization/s4_validate_optimized_weights.py --seeds 20

# 5. Export to LaTeX
py -3 analysis/utils/export_latex_tables.py --version 5.8.02
```

### Automated Task Monitoring

```bash
# Start monitor (runs for up to 10 hours, completes all follow-up tasks)
analysis\utils\run_task_monitor.bat

# Or check status anytime
py -3 analysis/utils/check_task_status.py
```

## Notes

- All output directories remain the same (`results/analysis/...`)
- Script functionality is unchanged, only organization has improved
- Existing subdirectories (`detection_analysis/`, `image_fixes/`, etc.) remain in place
- Documentation in `Project-Chronicle/` may reference old paths and should be updated as needed

