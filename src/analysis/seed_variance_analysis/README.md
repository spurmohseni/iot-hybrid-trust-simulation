# Seed Variance Analysis

This folder contains scripts and analysis for investigating variance in ROC/PR curves across different simulation seeds.

## Purpose

When running simulations with multiple seeds, it's important to understand:
1. How much variance exists in detection performance across seeds
2. Whether aggregation methods (averaging) mask better individual seed performance
3. The distribution of AUC values across seeds
4. Whether some seeds perform significantly better/worse than others

## Scripts

### `analyze_seed_roc_pr_curves.py`

Analyzes per-seed ROC/PR curves to visualize variance across seeds.

**Features:**
- Loads ROC/PR curve data from all seed JSON files
- Plots all curves overlaid to show variance
- Computes mean ± std curves
- Shows distribution of AUC values
- Generates summary statistics

**Usage:**
```bash
# Default (S4, version 14.09.04, seeds 1001-1030)
python analysis/seed_variance_analysis/analyze_seed_roc_pr_curves.py

# Custom version and scenario
python analysis/seed_variance_analysis/analyze_seed_roc_pr_curves.py \
    --version 14.09.04 \
    --scenario S4_Adversarial \
    --seed-start 1001 \
    --num-seeds 30
```

**Output:**
- `output/seed_roc_pr_variance_analysis.png` - Comprehensive visualization with 6 panels:
  1. All ROC curves overlaid (with mean ± std)
  2. All PR curves overlaid (with mean ± std)
  3. ROC AUC distribution histogram
  4. PR AUC distribution histogram
  5. ROC AUC vs PR AUC scatter plot
  6. Summary statistics table
- `output/seed_aucs.csv` - Per-seed AUC values for further analysis

## Key Findings

Per-seed and aggregated detection metrics are stored in the result files. This README intentionally does not duplicate numerical findings; use the result CSV/JSON files and the manuscript for authoritative values.

## Related Scripts

- `analysis/optimization/utils/analyze_seed_results.py` - Analyzes per-seed detection metrics (precision, recall, F1, etc.)

## Future Work

1. Investigate why aggregation degrades performance
2. Test alternative aggregation methods (median, majority voting, etc.)
3. Analyze correlation between seed performance and simulation parameters
4. Identify characteristics of best/worst performing seeds

