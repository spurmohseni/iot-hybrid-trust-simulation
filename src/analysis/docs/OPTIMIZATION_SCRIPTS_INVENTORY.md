# Optimization Scripts Inventory

**Date:** 2025-11-12  
**Purpose:** Categorize all optimization-related scripts and identify which are active, temporary, or legacy

---

## ✅ Core/Active Scripts (Regularly Used)

### Detection Weight Optimizers
1. **`optimization/s4_detection_weight_optimizer.py`** ✅ **ACTIVE**
   - **Purpose:** Optimize S4 detection weights (Tier 2)
   - **Status:** Currently used, produces `summary.json` with best weights
   - **Output:** `results/analysis/S4_weight_optimization/`

2. **`optimization/s3_detection_weight_optimizer.py`** ✅ **ACTIVE**
   - **Purpose:** Optimize S3 detection weights (Tier 2, includes cross-layer features)
   - **Status:** Available for S3 optimization
   - **Output:** `results/analysis/S3_weight_optimization/`

### Threshold Sweeps
3. **`optimization/s4_threshold_sweep.py`** ✅ **ACTIVE**
   - **Purpose:** Find optimal detection threshold for S4 (given fixed weights)
   - **Status:** Used to find precision/recall operating points
   - **Output:** `results/analysis/S4_threshold_sweep/`

4. **`optimization/s3_threshold_sweep.py`** ✅ **ACTIVE**
   - **Purpose:** Find optimal detection threshold for S3 (given fixed weights)
   - **Status:** Used to find precision/recall operating points
   - **Output:** `results/analysis/S3_threshold_sweep/`

### Validation Scripts
5. **`optimization/s4_validate_optimized_weights.py`** ✅ **ACTIVE**
   - **Purpose:** Validate optimized weights with 20-seed full-mode run
   - **Status:** Currently in use for S4 validation
   - **Output:** `results/analysis/S4_validation/`

### Feature Evaluation
6. **`optimization/s3_feature_evaluation.py`** ✅ **ACTIVE**
   - **Purpose:** Evaluate S3 cross-layer features with ablations
   - **Status:** Used for S3 feature analysis
   - **Output:** `results/analysis/S3_feature_eval/`

### Helper Scripts
7. **`optimization/print_optimized_weights.py`** ✅ **ACTIVE** (NEW - Simplified)
   - **Purpose:** Print optimized weights from `summary.json` for manual copy-paste
   - **Status:** Simple helper to avoid manual errors
   - **Usage:** `py -3 analysis/optimization/print_optimized_weights.py --summary results/analysis/S4_weight_optimization/summary.json`

---

## ⚠️ Legacy/Alternative Scripts (May Be Deprecated)

8. **`parameter_optimizer.py`** ⚠️ **LEGACY** (Root directory)
   - **Purpose:** Optimize Tier 1 deployment parameters (attack_intensity, detection_sensitivity, etc.)
   - **Status:** Alternative approach, but weight optimizers are preferred
   - **Note:** May still be useful for Tier 1 parameter tuning, but not currently used

9. **`optimization/bayesian_optimization.py`** ⚠️ **LEGACY**
   - **Purpose:** Alternative Bayesian optimization implementation
   - **Status:** Legacy/alternative optimizer, not currently used
   - **Note:** Weight optimizers use random search, not this Bayesian implementation

---

## 🗑️ Removed Scripts

10. **`update_config_from_optimization.py`** ❌ **REMOVED**
    - **Reason:** Overly complicated (regex-based Python code modification)
    - **Replacement:** `print_optimized_weights.py` (simple print for manual copy-paste)
    - **Rationale:** Manual editing of `config.py` is safer and simpler

---

## 📋 Recommended Workflow

### For S4 Optimization:
```bash
# 1. Optimize weights
py -3 analysis/optimization/s4_detection_weight_optimizer.py --trials 30 --seeds 101,202,303,404,505

# 2. Print weights for copy-paste
py -3 analysis/optimization/print_optimized_weights.py --summary results/analysis/S4_weight_optimization/summary.json

# 3. Manually update config.py with printed weights

# 4. Validate with 20 seeds
py -3 analysis/optimization/s4_validate_optimized_weights.py --seeds 20
```

### For S3 Optimization:
```bash
# 1. Optimize weights
py -3 analysis/optimization/s3_detection_weight_optimizer.py --trials 20 --seeds 101,202,303

# 2. Print weights for copy-paste
py -3 analysis/optimization/print_optimized_weights.py --summary results/analysis/S3_weight_optimization/summary.json --scenario S3

# 3. Manually update config.py with printed weights

# 4. Optional: Threshold sweep
py -3 analysis/optimization/s3_threshold_sweep.py --seed 101 --min-precision 0.45 --min-recall 0.70
```

---

## Summary

**Active Scripts (7):**
- 2 weight optimizers (S3, S4)
- 2 threshold sweeps (S3, S4)
- 1 validation script (S4)
- 1 feature evaluator (S3)
- 1 helper (print weights)

**Legacy Scripts (2):**
- `parameter_optimizer.py` (Tier 1 optimization - alternative approach)
- `optimization/bayesian_optimization.py` (legacy Bayesian implementation)

**Recommendation:**
- Keep all active scripts
- Consider marking legacy scripts with `_legacy.py` suffix or moving to `analysis/legacy/` folder
- Manual editing of `config.py` is the preferred approach (safer than automated code modification)

