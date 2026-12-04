# Optimization Utility Scripts

This folder contains utility scripts for analyzing and checking optimization results. These are **helper scripts** and not core optimization modules.

## Scripts Overview

### Analysis & Progress
- **`analyze_results.py`** - Unified script to analyze optimization results from summary.json and history.csv
  - Supports both comprehensive and weight optimization results
  - Provides recommendations based on targets
  - Usage: `python analysis/optimization/utils/analyze_results.py`
  
- **`check_progress.py`** - Quick status check for running optimizations
  - Shows best result and recent trials
  - Usage: `python analysis/optimization/utils/check_progress.py`

## Core Optimization Scripts

The main optimization scripts remain in the parent directory:
- `comprehensive_s4_optimizer.py` - Main comprehensive optimizer
- `s4_detection_weight_optimizer.py` - S4 weight optimization
- `s3_detection_weight_optimizer.py` - S3 weight optimization
- `s4_validate_optimized_weights.py` - Validation scripts
- `s3_validate_optimized_weights.py` - Validation scripts
- `s4_threshold_sweep.py` - Threshold parameter sweeps
- `s3_threshold_sweep.py` - Threshold parameter sweeps
- `s3_feature_evaluation.py` - Feature evaluation
- `alpha_tuning.py` - Alpha parameter tuning

## Configuration

Optimization parameters are now loaded from:
- **`optimization_config.yaml`** - Main optimization configuration (in parent directory)

