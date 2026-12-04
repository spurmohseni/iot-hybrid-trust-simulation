# D45-Q11 — B1 Semantic-Source Audit

**Date:** 2026-09-02
**Question:** Are T_P and T_I genuinely independent observation channels?
**Verdict:** YES — T_P and T_I are genuinely independent observation channels

## Production Pipeline

### T_P (Horizontal Trust) — Peer Observations

| Component | Module | Function | Observation Source |
|-----------|--------|----------|-------------------|
| Horizontal trust | `trust_computation/horizontal_trust_evolution.py` | `update_trust_step` | Peer interaction observations via CRF |

### T_I (Vertical Trust) — Infrastructure Observations

| Component | Module | Function | Observation Source |
|-----------|--------|----------|-------------------|
| Device trust | `trust_computation/vertical_trust_evolution.py` | `compute_device_trust_step` | Device-level infrastructure |
| MEC trust | `trust_computation/vertical_trust_evolution.py` | `compute_mec_trust_step` | MEC infrastructure |
| Cloud trust | `trust_computation/vertical_trust_evolution.py` | `compute_cloud_trust_step` | Cloud infrastructure |
| Radio trust | `trust_computation/vertical_trust_evolution.py` | `compute_radio_trust_step` | Radio infrastructure |
| WAN trust | `trust_computation/vertical_trust_evolution.py` | `compute_wan_trust_step` | WAN infrastructure |

## Key Findings

### Finding 1: Independent Production

In `simulation_scenarios/adversarial.py`:
- `current_horizontal_trust` and `current_vertical_trust` are initialized independently
- They are updated by separate functions: `update_horizontal_trust_step` and `update_vertical_trust_step`
- No code path computes T_I from T_P or vice versa
- T_I is a composite of 5 independent infrastructure trust components

### Finding 2: Joint Trust is Linear Combination

The joint trust is computed as:
```python
current_joint_trust = (self.horizontal_weight * current_horizontal_trust +
                       self.vertical_weight * current_vertical_trust)
```

This shows that the joint trust is a linear combination of T_P and T_I, but T_P and T_I themselves are independently computed.

### Finding 3: Detector Receives Both Independently

In `adversary_detection/adversary_detection.py`:
- `detect_adversaries()` accepts `trust_evolution`, `horizontal_trust`, `vertical_trust` as separate parameters
- `hv_divergence_level = np.abs(horizontal_trust - vertical_trust)` computes the divergence
- The detector does NOT compute T_I from T_P or vice versa

## D45-Q11 Verdict

**T_P and T_I are genuinely independent observation channels in the B1 implementation.**

1. **Who produces T_P:** Peer interaction observations via CRF (`horizontal_trust_evolution.py`)
2. **Who produces T_I:** Infrastructure observations (device, MEC, cloud, radio, WAN) via factor graph (`vertical_trust_evolution.py`)
3. **What raw observations each uses:**
   - T_P: Peer-to-peer interaction history, trust updates from neighbor recommendations
   - T_I: Device-level behavior, MEC performance, cloud connectivity, radio signal quality, WAN latency
4. **Whether one is derived from the other:** NO — they are independently computed
5. **Whether both are available independently at runtime:** YES — both stored in `results` dict and passed to detector

## Implication for D45 Novelty

The D45-Q11 answer is YES: T_P and T_I are genuinely independent observation channels. This strengthens the B1 novelty claim that D_PI = |T_P - T_I| measures **cross-source inconsistency in the behavioral evidence**, not estimator disagreement.

The B1 contribution can now claim:
- **Independent trust-source semantics:** T_P (peer-derived) and T_I (infrastructure-derived) are from different observation channels
- **Cross-source disagreement as behavioral evidence:** D_PI = |T_P - T_I| measures behavioral inconsistency, not estimation error
- **Runtime availability:** Both T_P and T_I are available simultaneously at runtime

## Next Step

This audit closes D45-Q11. The remaining D45 work is:
1. Complete closest-work feature matrix against remaining papers
2. Final novelty judgment
3. D48: Contribution alignment
4. P25 protocol freeze
