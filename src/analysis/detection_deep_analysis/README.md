# Detection Deep Analysis

**Purpose:** Deep investigation into why detection performance is poor and detailed analysis of the detection process

---

## Scripts

### `analyze_detection_process.py`

Analyzes the detection process in detail:
- Criteria score distribution analysis
- Threshold sensitivity analysis
- Detection rate vs threshold
- Score overlap analysis

**Usage:**
```bash
python analysis/detection_deep_analysis/analyze_detection_process.py \
    --version 14.09.04 \
    --scenario S4_Adversarial \
    --seed 1001
```

**Output:**
- `output/detection_process_analysis.png` - 4-panel visualization
- Console output with statistics

### `analyze_attack_specific_detection.py`

Analyzes detection performance for each attack type:
- Per-attack-type detection performance
- Attack pattern analysis
- Attack-specific visualization
- Trust evolution by attack type

**Usage:**
```bash
python analysis/detection_deep_analysis/analyze_attack_specific_detection.py \
    --version 14.09.04 \
    --scenario S4_Adversarial \
    --seed 1001
```

**Output:**
- `output/attack_specific_detection_analysis.png` - Comprehensive visualization
- Console output with detailed statistics

---

## Key Questions

1. **Why is the detection rate low?**
   - Is the threshold too high?
   - Are anomaly scores too low?
   - Is victim exclusion too aggressive?

2. **Why is recall low?**
   - Are adversaries getting low anomaly scores?
   - Is threshold filtering out too many?
   - Are the criteria not effective?

3. **Why is ROC AUC worse than random?**
   - Are scores inverted?
   - Are the criteria weights wrong?
   - Are attack victims dominating?

4. **Which attacks are hardest to detect?**
   - Bad-mouthing (expected)
   - Others?
   - Why?

---

## Expected Findings

1. **Threshold too high** — a low detection rate suggests a conservative threshold.
2. **Bad-mouthing causes false positives** — targets get high scores.
3. **Attack-aware features not helping** — may not be enabled or weighted too low.
4. **Graph-based detection not enabled** — requires a configuration flag.

Numerical results are stored in the result files; this README intentionally does not duplicate them.
5. **Two-stage detection not effective** - Victim identification may be inaccurate

---

## Next Steps

1. Run analysis scripts to generate visualizations
2. Check configuration to verify enhancement status
3. Analyze results to identify bottlenecks
4. Document findings and recommendations

