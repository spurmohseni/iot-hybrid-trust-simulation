# Visualization Specification — Manuscript #3

**Project:** Manuscript #3 — *Hybrid Horizontal–Vertical Trust Modeling for Dependency-Aware Trust Propagation in Multi-Layer IoT Service Chains*
**Version:** 2.0 (publication-oriented)
**Date:** 2026-11-12
**Scope:** Specification for the main-text figures that present the formal model, its claimed innovations, and the ideal/model-derived evidence. This replaces the exploratory heatmap specification.

---

## 1. Purpose and design goals

The manuscript claims three things that the figures must make visible:

1. **A service-scoped system model.** The TMS is the sole trust authority; devices and infrastructure resources are assessed resources. Services are defined by templates, requests, and bindings, not by a fixed five-layer chain. The vertical assessment is a service-specific dependency graph, with WAN included only when the binding requires it.

2. **A two-channel computational model.** Horizontal behavioural trust `T_H` is estimated by a CRF; vertical service reliability `T_V` is estimated by a factor graph; the final operational score is `T_J = βT_H + (1−β)T_V`.

3. **Dependency-aware attribution.** An infrastructure failure affects a device only if the device’s service path traverses the failed component. The effect must be reported at the **component** level, including combinations of failed components, not only at the layer level and not as an anonymous trust-composition bar.

The figure set must therefore be **hierarchical, non-symmetric, and component-resolved**. It must avoid the main failure modes of the exploratory set:

- symmetric device×device matrices that duplicate every pair and hide the layer that produced a score;
- device×infrastructure heatmaps that conflate `T_H` and `T_V` and imply a dense similarity that the model does not define;
- trust-composition bars that do not name the failed component;
- layer-only effect matrices that cannot distinguish `MEC-0` from `MEC-1` or a single failure from a combination.

---

## 2. Non-negotiable design rules

1. **One message per panel.** If a panel needs two different messages, split it or move one to a supplementary figure.
2. **No symmetric matrices in the main text.** Device×device and device×infrastructure heatmaps are diagnostic only.
3. **No dual-axis plots.** Use separate panels or small multiples.
4. **Name the infrastructure component, not only the layer.** `MEC-0` is not the same as `MEC-1`; `MEC-0 + WAN-0` is not the same as `MEC-0` alone.
5. **Show the model hierarchy.** Device/path group → service path → infrastructure component → layer.
6. **Show uncertainty.** At minimum, show the distribution or the seed-level spread; do not present a single mean as if it were exact.
7. **Direct labels and annotations.** Avoid legends that force the reader to decode colors.
8. **Color is semantic, not decorative.** Use color for component state, device class, or trust channel; do not use a rainbow for unrelated categories.
9. **Colorblind-safe palette.** Use the manuscript palette: green `#2ca02c`, orange `#ff7f0e`, red `#d62728`, blue `#1f77b4`, gray `#7f7f7f`. Do not rely on red–green alone; add shape, hatch, or direct labels.
10. **Report the data contract.** Every figure caption must state the population, scenario, seed count, and the exact quantity plotted.
11. **Do not double-count.** The factor-graph posterior is the only authoritative vertical score; do not add a separate path penalty on top of it.
12. **Distinguish ideal/model-derived figures from real simulation results.** The current generator produces **ideal model expectations**, not measurements from a calibrated run. The manuscript must label them accordingly until a frozen real run replaces them.

---

## 3. Claim-to-figure map

| Claim | Where it is presented | Figure / panel |
|---|---|---|
| C1. TMS is the sole trustor; Radio/MEC/WAN/Cloud_Runtime are assessed resources; Cloud_Runtime is not the TMS. | System model | Fig. 1(a) |
| C2. Services are templates → requests → bindings; the vertical graph is service-specific; WAN is conditional. | System model | Fig. 1(a,b) |
| C3. Horizontal trust is a behavioural CRF posterior `T_H`; vertical trust is a service-scoped FG posterior `T_V`; the final score is `T_J = βT_H + (1−β)T_V`. | Computational model | Fig. 1(c), Fig. 3(a) |
| C4. An infrastructure failure affects only devices whose service path traverses the failed component. | Dependency-aware attribution | Fig. 2(a), Fig. 2(c), Fig. 3(a) |
| C5. The effect is component-specific and combination-specific, not layer-generic. | Component-level evidence | Fig. 2(b), Fig. 2(c), Fig. 3(c) |
| C6. Horizontal and vertical dimensions are separate; `T_H` should not be read as infrastructure reliability, and `T_V` should not be read as behavioural distrust. | Two-channel evidence | Fig. 3(a,b) |
| C7. Recovery/locality (S5/S6) — optional main text, otherwise supplementary. | Dynamic validation | Optional Fig. S1 |

---

## 4. Figure 1 — Model and service-scoped trust architecture

**File:** `docs/images/figures/fig1_model_and_service_scoped_trust_architecture.png`
**Type:** Schematic; no simulation data.
**Purpose:** Establish the system model and the computational pipeline before any numbers are shown.

### 4.1 Panel (a) — System model

Required elements:

- **TMS / IoT Platform** box: “sole trust authority”; owns evidence ingestion, CRF, FG, fusion, policy, and the assessment API.
- **Service layer** box: “template / request / binding”; connects service requests to resources.
- **Infrastructure resources** box: “Radio / MEC / WAN / Cloud_Runtime”; explicitly labelled as assessed resources, not trust authorities.
- **Devices** box: “behavioural evidence + service requests”.
- Arrows:
  - Devices → TMS: behavioural evidence.
  - Infrastructure → TMS: component evidence / QoS.
  - TMS → Service layer: trust scores / policy.
  - Service layer ↔ Infrastructure: binding / control.
- Annotation: “Radio / MEC / WAN / Cloud_Runtime are assessed resources, not competing trust authorities. WAN is included only when the service binding requires it.”

What to avoid:

- Do not draw a symmetric five-layer chain with bidirectional trust propagation.
- Do not draw the cloud as both the TMS and an assessed resource.
- Do not imply that devices compute infrastructure trust for each other.

### 4.2 Panel (b) — Service-scoped dependency graph `G_V(s,r)`

Required elements:

- Component nodes: `Radio c`, `MEC c`, `WAN c`, `Cloud_Runtime c`.
- Task nodes: `Device communication`, `Edge aggregation`, `Remote transfer`, `Cloud analytics`.
- Service outcome node: `Z_s`.
- TMS assessment box.
- Directed edges: component → task; task → service outcome; TMS → service outcome (assessment).
- Edge convention note: “component → task means the operation of the task depends on the component.”
- Note: “The TMS assesses the outcome; it is not a node in its own assessment graph.”
- Optional: mark WAN edges as conditional/dashed.

What to avoid:

- Do not draw packet-flow direction as dependency direction.
- Do not draw the TMS as a trustee in its own graph.
- Do not draw a single universal five-layer graph for every service.

### 4.3 Panel (c) — Trust computation pipeline

Required elements:

- Horizontal path: `X_d, G_H` → `CRF` → `T_H`.
- Vertical path: `E, Q, G_V(s,r)` → `FG` → `T_V`.
- Fusion: `T_H, T_V` → `T_J = βT_H + (1−β)T_V`.
- Policy: `τ_H, τ_V, τ_J` as separate thresholds.
- Annotation: “`T_H` = behavioural trustworthiness; `T_V` = service reliability; `T_J` = operational composite; thresholds remain separate.”

What to avoid:

- Do not show `T_H` and `T_V` as interchangeable.
- Do not show a single threshold for all three scores.
- Do not omit the CRF/FG labels; they are claimed contributions.

### 4.4 Caption

> **Figure 1. Service-scoped trust architecture and computation pipeline.** (a) The TMS is the sole trust authority; devices and Radio/MEC/WAN/Cloud_Runtime are assessed resources. (b) The vertical assessment uses a service-specific dependency graph; WAN is included only when the service binding requires it. (c) Horizontal behavioural trust `T_H` is estimated by a CRF, vertical service trust `T_V` by a factor graph, and the operational composite `T_J = βT_H + (1−β)T_V`.

---

## 5. Figure 2 — Infrastructure health, path exposure, and component effects

**File:** `docs/images/<scenario>/manuscript/fig2_infrastructure_exposure_and_component_effects.png`
**Type:** Model-derived data figure; S1–S4.
**Purpose:** Show which infrastructure component is unhealthy, which device/path groups are exposed, and how much each component affects final trust.

### 5.1 Panel (a) — Bipartite infrastructure health and path exposure

Required elements:

- Left nodes: device/path groups (`N-dev/N-inf`, `N-dev/F-inf`, `M-dev/N-inf`, `M-dev/F-inf`; add `A-dev` groups for S4).
- Right nodes: infrastructure components, grouped by layer (`Radio`, `MEC`, `WAN`, `Cloud`).
- Node color: healthy green, degraded orange, failed red.
- Edge width: exposed dependency (sum of dependency weights from devices in the group to the component).
- Direct labels: group labels on the left; component labels on the right; layer labels on the far right.

What it answers:

- Which component is unhealthy?
- Which device/path groups traverse it?
- Which layer is involved?

What to avoid:

- Do not use a dense device×component heatmap; the bipartite view is sparser and preserves the hierarchy.
- Do not omit the component state; the edge alone does not say whether the component is healthy.
- Do not draw edges to components that are not on any device’s path.

### 5.2 Panel (b) — Component-level effect matrix

Required elements:

- Rows: infrastructure components with a non-zero single-restoration effect or a non-healthy state (`RAD0…`, `MEC0…`, `WAN0…`, `CLO0…`). Healthy zero-effect components are omitted from this panel; they remain visible in panel (a). This keeps the matrix focused on the components that actually affect trust.
- Columns: device/path groups + an “All devices” column.
- Cell value: mean `ΔT_J` if **that component alone** is restored, holding all other components fixed.
- Blank/`n/a`: component is not on the group’s path.
- Color scale: sequential blue; annotate values.
- Layer boundaries: horizontal lines between Radio, MEC, WAN, and Cloud blocks.

What it answers:

- Which component has the largest single-restoration effect?
- Does the effect differ by device/path group?
- Is the effect localized to the exposed group?

What to avoid:

- Do not aggregate to layer means only; `MEC-0` and `MEC-1` must remain distinct.
- Do not show a symmetric matrix.
- Do not show a cell for a component that is not on the group’s path; use blank/`n/a`, not zero.

### 5.3 Panel (c) — Path-signature total effect

Required elements:

- X-axis: path signatures, e.g., `Healthy`, `MEC0`, `WAN0`, `RAD0`, `MEC0+RAD0`, `RAD0+WAN0`, `MEC0+RAD0+WAN0`.
- Bar height: mean `ΔT_J` if **all non-healthy components on that path** are restored.
- Annotation: device count `n=` and the signature label.
- Baseline: healthy signature at zero.
- If no infrastructure effect exists (S1), annotate “No infrastructure effect: all path components healthy.”

What it answers:

- What is the combined effect of a failure set?
- How does the effect change when multiple components fail on the same path?
- Which failure combination is most damaging?

What to avoid:

- Do not use a generic “normal vs failed” axis; the signature must name the components.
- Do not show only the total effect without the single-component panel; the reader cannot tell which component drives the total.

### 5.4 Data contracts

Let `C_d` be the set of components on device `d`’s service path, and `z_c` the component trust. For the AND/bottleneck requirement factor:

```text
T_V(d) = min_{c in C_d} z_c
```

**Single-component effect:**

```text
effect_single(d, c) = (1−β) · [T_V(if c is restored to u_H, others fixed) − T_V(d)]
```

**Total path effect:**

```text
effect_path(d) = (1−β) · [u_H − T_V(d)]
```

where `u_H = 0.95` is the healthy utility. If the final model uses OR/k-of-n/weighted requirement factors, these definitions must be recomputed for that factor.

### 5.5 Scenario-specific notes

| Scenario | What Figure 2 should show |
|---|---|
| S1 | All components healthy; all effects zero; annotate “no infrastructure effect.” |
| S2 | `MEC-0` and `WAN-0` failed; component effects on `N-dev/N-inf` vs `N-dev/F-inf`; no device-class effect. |
| S3 | `RAD0` degraded, `MEC-0` and `WAN-0` failed; component effects by device class and path; combinations `MEC0+RAD0`, `RAD0+WAN0`, etc. |
| S4 | Same as S3, with adversary device groups added; the infrastructure effect should be separated from the behavioural effect. |

### 5.6 Caption

> **Figure 2. Infrastructure health, path exposure, and component-level effects.** (a) Bipartite exposure of device/path groups to infrastructure components; node color is component state. (b) Mean effect on `T_J` of restoring each component alone, by device/path group. (c) Mean effect of restoring all non-healthy components on each service-path signature. Effects are model-derived and use the AND/bottleneck requirement factor.

---

## 6. Figure 3 — Path-signature trust composition, distribution, and component effects

**File:** `docs/images/<scenario>/manuscript/fig3_path_signature_trust_composition.png`
**Type:** Model-derived data figure; S1–S4.
**Purpose:** Replace the anonymous trust-composition stack with a view that names the failed components, shows the `T_H`/`T_V` separation, and shows the distribution and component-level effects.

### 6.1 Panel (a) — Stacked composition by path signature

Required elements:

- X-axis: path signatures (same labels as Figure 2c), with `n=` counts.
- Stack 1: `βT_H` (horizontal/behavioural contribution), blue.
- Stack 2: `(1−β)T_V` (vertical/infrastructure contribution), orange.
- Bar height: `T_J`.
- Annotate `T_J` above each bar.
- The x-axis label must name the failed/degraded components; this is the key correction to the old `trust_composition_stack`.

What it answers:

- How much of `T_J` is behavioural vs infrastructure?
- Does a failed component reduce `T_V` and therefore `T_J`?
- Does the effect differ by path signature?

### 6.2 Panel (b) — Distribution of `T_J` by path signature

Required elements:

- Box plot of per-device `T_J` for each path signature.
- Red dot = mean.
- Boxes = IQR; whiskers = 1.5×IQR; outliers omitted or shown as small points.
- Same x-axis labels as panel (a).

What it answers:

- Is the path-signature mean representative, or is there large device-level spread?
- Are there subpopulations within a signature?

### 6.3 Panel (c) — Single-component restoration tornado

Required elements:

- Horizontal bars, one per `(path signature, non-healthy component)`.
- Bar length: mean `ΔT_J` if that component alone is restored.
- Labels: `signature: component`, e.g., `MEC0+RAD0: MEC0`.
- Sort by signature and component; annotate values.
- If no failed/degraded components exist (S1), annotate “No failed/degraded components on any service path.”

What it answers:

- Within a combination, which component is the limiting one?
- Is the effect additive, sub-additive, or dominated by one component?
- Which component should be repaired first?

A zero bar in a combination is meaningful: restoring that component alone does not change `T_V` because another component on the path remains the bottleneck. Use Figure 2(c) for the combined effect and Figure 3(c) for the component-level attribution.

### 6.4 Data contracts

The path-signature table must contain, for each signature:

- `signature`: tuple of non-healthy `(layer, component)` pairs;
- `label`: short label (e.g., `MEC0+RAD0`);
- `n`: number of devices;
- `T_H`, `T_V`, `T_J`: means;
- `total_effect_J`: mean effect of restoring all non-healthy components on the path;
- `single_effects`: map from component to mean single-restoration effect.

A path signature is **not** a device class. It groups devices by the infrastructure components on their realized service path, so the `T_H` mean for a signature is the mean over all device classes on that path. Report device-class separation separately (for example, in Figure 2b by column or in a supplementary panel).

### 6.5 Scenario-specific notes

| Scenario | What Figure 3 should show |
|---|---|
| S1 | One healthy signature; `T_H ≈ T_V ≈ T_J`; no infrastructure effect. |
| S2 | Healthy, `MEC0`, `WAN0`, `MEC0+WAN0`; `T_H` unchanged; `T_V` and `T_J` drop. |
| S3 | Add `RAD0` and combinations; show that `T_H` separates device class while `T_V` separates path. |
| S4 | Add adversary class; show that the infrastructure effect is independent of the behavioural class. |

### 6.6 Caption

> **Figure 3. Path-signature trust composition, distribution, and component effects.** (a) `T_J` decomposed into horizontal behavioural and vertical infrastructure contributions, with the failed/degraded components named on the x-axis. (b) Per-device `T_J` distribution by path signature; red dot = mean. (c) Single-component restoration effects within each signature. The figure shows that infrastructure effects are path-specific and component-specific, not layer-generic.

---

## 7. Optional supplementary figures

Use these only if the main text needs additional evidence; do not put all of them in the main text.

| ID | Figure | When to use |
|---|---|---|
| S1 | S5 locality / S6 recovery summary | If the manuscript claims locality or recovery; otherwise supplementary. |
| S2 | Seed-level variability / confidence intervals | If a reviewer questions the stability of the ideal means. |
| S3 | Sensitivity to `β`, `u_H`, and component utilities | If the manuscript claims robustness to fusion weight or utility calibration. |
| S4 | Real-run replacement of Figures 2–3 | After the frozen real run; the figure contracts stay the same. |

---

## 8. Deprecated exploratory figures

The following figures remain useful for internal diagnostics but **must not** be used as main-text evidence:

| Deprecated figure | Why it is not suitable | Replacement |
|---|---|---|
| `device_to_device_trust_similarity_all_devices_ideal.png` | Symmetric; behavioural evidence only; hides infrastructure layer; diagonal redundancy. | Fig. 2(a,b), Fig. 3(a,c) |
| `device_to_infrastructure_trust_similarity_*` | Conflates `T_H` and `T_V`; dense invented similarity; not a formal quantity. | Fig. 2(a,b) |
| `trust_correlation_all_devices_ideal.png` | Symmetric; per-device noise creates texture that is not a model parameter; no layer/component identity. | Fig. 3(b) or supplementary |
| `layer_profiles_parallel.png` | Shows node-level trust but not concurrent effects or counterfactual effect. | Fig. 3(a,c) |
| `layer_group_effect_heatmap.png` | Layer-level only; cannot distinguish `MEC-0` from `MEC-1`; no combinations. | Fig. 2(b,c) |
| `trust_composition_stack.png` | Does not name the failed layer/component; cannot show combinations. | Fig. 3(a,c) |

---

## 9. Data definitions and attribution rules

### 9.1 Trust quantities

```text
T_H(d) = P(Y_d = 1 | X_d, G_H)                 # behavioural CRF posterior
T_V(s,r) = E[Z_{s,r} | E, Q, G_V(s,r)]          # service-scoped FG posterior
T_J = β T_H + (1−β) T_V                          # operational composite
```

`T_H`, `T_V`, and `T_J` are not interchangeable. A decrease in `T_V` is not behavioural distrust; a decrease in `T_H` is not infrastructure failure.

### 9.2 Component states and utilities

```text
u(Healthy) = 0.95
u(Degraded) = 0.55
u(Failed) = 0.10
```

These are illustrative ideal-model utilities. If the final model calibrates them from data, update the figures and captions.

### 9.3 Path signature

A path signature is the sorted tuple of non-healthy components on a device’s realized service path:

```text
signature(d) = sorted({(layer, index) in path(d) : state(layer,index) != Healthy})
```

The healthy signature is `()`. A signature such as `MEC0+RAD0` means both `MEC-0` and `Radio-0` are degraded/failed on that path.

### 9.4 Attribution rules

- **Single-component effect:** restore one component, hold all others fixed.
- **Total path effect:** restore all non-healthy components on the path.
- **Bottleneck attribution (optional):** distribute `u_H − T_V` equally across the component(s) attaining the minimum.
- Do not apply an external path penalty after the FG posterior; that double-counts the failure.
- Do not aggregate effects across components with different states; report each component and signature.

---

## 10. Generators

### 10.1 Ideal model figures

**Script:** `visualization/generate_manuscript_figures.py`

```powershell
python visualization/generate_manuscript_figures.py
python visualization/generate_manuscript_figures.py --scenarios S3_JointTrust --dpi 200
python visualization/generate_manuscript_figures.py --n-devices 1000 --n-components 20 --n-steps 100 --dpi 300
```

**Outputs:**

```text
docs/images/figures/fig1_model_and_service_scoped_trust_architecture.png
docs/images/<scenario>/manuscript/fig2_infrastructure_exposure_and_component_effects.png
docs/images/<scenario>/manuscript/fig3_path_signature_trust_composition.png
```

**Model source:** `visualization/generate_reference_diagrams.py::build_model_population` (service-scoped CRF/FG ideal model).

**Important:** These are **ideal model expectations**, not measurements from a calibrated run. Use them for model illustration, not for the manuscript's empirical claims.

### 10.2 Historical real-result figures (05.08.18)

**Script:** `visualization/generate_result_figures.py`

```powershell
python visualization/generate_result_figures.py --version 05.08.18 --scenarios S3_JointTrust
python visualization/generate_result_figures.py --version 05.08.18 --scenarios S2_VerticalOnly S1_HorizontalOnly S4_Adversarial
python visualization/generate_result_figures.py --version 05.08.18 --seed 11 --dpi 300
```

**Outputs:**

```text
docs/images/<scenario>/results/fig2_result_infrastructure_exposure_and_component_effects.png
docs/images/<scenario>/results/fig3_result_path_signature_trust_composition.png
docs/images/S1_HorizontalOnly/results/fig3_result_behaviour_summary.png
docs/images/S4_Adversarial/results/fig3_result_behaviour_detection_summary.png
```

**Data sources for the historical `05.08.18` run:**

| Scenario | Per-device data used | Notes |
|---|---|---|
| S3_JointTrust | `analysis_seed-11.json`, `infrastructure_data_seed-11.json`, `horizontal/vertical/joint_trust_evolution.csv` | Only seed 11 has full per-device data; the figure title states the seed and the 5-seed aggregate. |
| S2_VerticalOnly | `analysis_seed-1.json`, `device_trust_evolution.csv`, `radio/mec/wan/cloud_trust_evolution.csv` | T_H is not available; the figure reports T_V only. |
| S1_HorizontalOnly | `seed-1.json`, `trust_evolution.csv` | No infrastructure path data; behaviour-only summary. |
| S4_Adversarial | `seed-16.json`, `horizontal/vertical/trust_evolution.csv` | No service-path data; behaviour/detection summary. |

**Important run caveats:**

- The `05.08.18` run is a **partial historical test run**, not the later `05.09.11` batch. S1/S3 have 5 seeds, S2 has 10, S4 has 5; S5/S6 are zero-byte.
- The `results/tables/05.08.18/summary_S3.csv` reports `n=433` and values `T_H=0.8095`, `T_V=0.5612`, `T_J=0.7516`. This does not match the 5 seed JSONs (`T_H=0.8143`, `T_V=0.6491`, `T_J=0.7758`). The summary CSV has an unresolved aggregation anomaly; use the seed-level metrics or regenerate the summary from the seed files.
- The real-result figures use seed 11 for S3 per-device path/component analysis. They are **illustrative of the real run**, not a full-seed aggregate. The figure context line reports the 5-seed aggregate for the headline means.

### 10.3 Current 05.09.11 S2 actual-data companion

**Script:** `visualization/generate_actual_s2_trust_correlation.py`

```powershell
python visualization/generate_actual_s2_trust_correlation.py --version 05.09.11
```

**Output:** `docs/images/05.09.11/S2_VerticalOnly/heatmap/trust_correlation_block_mean.png`

This plot is generated from the saved S2 device-trust trajectory and the matching `analysis_seed` exposure map. For `05.09.11`, the trace matches seed 31 by its exact final mean; it contains 100 observations for 1,000 normal devices. The two groups are devices with no scheduled-failure exposure and devices exposed to one or more scheduled failures. The figure also shows the representative-seed trust trajectories and scheduled failure markers.

**Comparison warning:** This actual heatmap has two scheduled-exposure groups; `trust_correlation_block_mean_ideal.png` has six device-class/path-class groups (normal, malfunctioning, adversary crossed with normal or failed path) and comes from a formal model population. Thus the grouping and population differ, and the heatmap cells are not directly comparable. The actual values are all near 0.98-0.99, while the ideal figure includes negative cross-path cells and approximately 0.85 within failed-path cells. Do not alter the actual color values to make the pictures look alike; a valid direct comparison requires regenerating the ideal/model baseline for the same all-normal cohort and matching group definition.

**Limits:** This is a descriptive, representative-seed view, not a 30-seed device-level estimate. The S2/S3 `analysis_seed` files currently embed `version="unknown"`; the generator reports that limitation and verifies the join using scenario, seed, and exact trace-summary match. Do not interpret the high correlations by themselves as model effectiveness.

The five S2 figures under `docs/images/05.09.11/S2_VerticalOnly/hierarchical/` were generated from the ideal/model population and predate the `05.09.11` run. They are not actual-run figures. The standalone `generate_result_figures.py` also remains tied to `05.08.18` seed defaults and titles; do not use it for `05.09.11` until it accepts the current seed ranges and labels the selected version accurately.

### 10.4 Which figures to use

- For **model explanation**: use the ideal figures (`docs/images/figures` and `docs/images/<scenario>/manuscript`).
- For **empirical results**: use verified `05.09.11` versioned figures and aggregate tables. The actual S2 companion is representative-seed only; the S3 infrastructure-device divergence panel is stale/blocked pending component-trace recovery.
- Do not mix ideal and real values in the same panel or caption.

---

## 11. Scenario matrix

| Scenario | Question | Main figures | What to annotate |
|---|---|---|---|
| S1 | Behaviour-only; healthy infrastructure | Fig. 1; Fig. 2; Fig. 3 | All infrastructure effects zero; `T_H` separates normal vs malfunctioning/adversary. |
| S2 | Infrastructure-only; all devices normal | Fig. 2; Fig. 3; actual-data correlation companion | Six scheduled events across MEC, radio, cloud, and WAN; group by actual failure-path exposure; report representative-seed and 30-seed quantities separately. |
| S3 | Matched device + infrastructure conditions | Fig. 1; Fig. 2; Fig. 3 | `RAD0`, `MEC0`, `WAN0`, combinations; `T_H` vs `T_V` separation. |
| S4 | Adversarial extension | Fig. 2; Fig. 3 | Adversary groups; infrastructure effect independent of behavioural class. |
| S5 | Dependency locality | Optional Fig. S1 | Exposed vs matched unexposed paths. |
| S6 | Controlled restoration check | Optional Fig. S1 | Compare normal/degraded/restored states; do not describe the modeled restoration as automatic recovery. |

---

## 12. Manuscript captions (draft)

Use these as a starting point; adjust to the final run values.

**Figure 1.** Service-scoped trust architecture and computation pipeline. (a) The TMS is the sole trust authority; devices and Radio/MEC/WAN/Cloud_Runtime are assessed resources. (b) The vertical assessment uses a service-specific dependency graph; WAN is included only when the service binding requires it. (c) Horizontal behavioural trust `T_H` is estimated by a CRF and vertical service trust `T_V` by a factor graph. Name the fusion rule used in the figure: the ideal formal-model generator uses a weighted sum, whereas the `05.09.11` S3 run uses harmonic fusion with declared weights 0.767/0.233.

**Figure 2 (ideal model figure).** Infrastructure health, path exposure, and component-level effects. (a) Bipartite exposure of device/path groups to infrastructure components; node color is component state. (b) Mean effect on `T_J` of restoring each component alone, by device/path group. (c) Mean effect of restoring all non-healthy components on each service-path signature. Effects are model-derived and use the AND/bottleneck requirement factor; do not caption as measured `05.09.11` effects.

**Figure 3 (ideal model figure).** Path-signature trust composition, distribution, and component effects. (a) `T_J` decomposed into horizontal behavioural and vertical infrastructure contributions, with the failed/degraded components named on the x-axis. (b) Per-device `T_J` distribution by path signature; red dot = mean. (c) Single-component restoration effects within each signature. The current generator's decomposition uses weighted-sum fusion; a harmonic-aware actual-run counterpart is still needed before using this as an empirical M3 figure.

---

## 13. Acceptance checklist

Before a figure enters the manuscript:

- [ ] No symmetric device×device or device×infrastructure matrix.
- [ ] Every infrastructure effect names the component (`MEC-0`, `WAN-0`, etc.), not only the layer.
- [ ] Every failure combination is visible as a path signature.
- [ ] `T_H`, `T_V`, and `T_J` are labelled separately; no single “trust” axis conflates them.
- [ ] The system model shows TMS as sole trustor and Cloud_Runtime as an assessed resource.
- [ ] WAN is shown as conditional on the service binding.
- [ ] The figure reports the population, scenario, and seed count in the caption or panel.
- [ ] Uncertainty is shown (distribution, box plot, or seed-level spread) where a mean is presented.
- [ ] No external path penalty is added on top of the FG posterior.
- [ ] The figure is colorblind-safe and readable in grayscale.
- [ ] The figure is generated from the frozen run or explicitly labelled as an ideal model expectation.
- [ ] The manuscript caption defines every abbreviation and every quantity.

---

*End of specification.*