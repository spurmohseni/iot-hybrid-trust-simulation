# S4 Optimization Module

This directory contains the core optimization scripts for the S4 Adversarial Trust Simulation.

## Core Optimization Scripts

### Main Optimizers
- **`comprehensive_s4_optimizer.py`** - Comprehensive multi-strategy optimizer (Bayesian, Grid, Random Search)
  - Loads configuration from `optimization_config.yaml`
  - Supports three phases: exploration, fine_tuning, validation
  - Main entry point for optimization runs

- **`s4_detection_weight_optimizer.py`** - S4 detection weight optimization using random search
- **`s3_detection_weight_optimizer.py`** - S3 detection weight optimization

### Validation Scripts
- **`s4_validate_optimized_weights.py`** - Validate optimized weights with multiple seeds
- **`s3_validate_optimized_weights.py`** - Validate optimized weights for S3

### Parameter Sweeps
- **`s4_threshold_sweep.py`** - Sweep threshold parameters for S4
- **`s3_threshold_sweep.py`** - Sweep threshold parameters for S3

### Feature Analysis
- **`s3_feature_evaluation.py`** - Evaluate detection features for S3
- **`alpha_tuning.py`** - Tune alpha parameters for trust computation

## Configuration

- **`optimization_config.yaml`** - All optimization parameters (targets, search spaces, scoring, etc.)

## Utility Scripts

Temporal/helper scripts are in the `utils/` subdirectory:
- Analysis scripts
- Log parsing scripts
- Progress monitoring scripts
- See `utils/README.md` for details

## Usage

### Phase 1: Exploration
```bash
python comprehensive_s4_optimizer.py --phase exploration --seeds 1 --max-hours 5
```

### Phase 2: Fine-Tuning
```bash
python comprehensive_s4_optimizer.py --phase fine_tuning --seeds 3 --max-hours 4
```

### Phase 3: Validation
```bash
python comprehensive_s4_optimizer.py --phase validation --seeds 10 --max-hours 60
```

## Configuration File

All optimization parameters can be customized in `optimization_config.yaml`:
- Target metrics
- Phase-specific settings
- Search spaces
- Scoring functions
- Early stopping criteria

