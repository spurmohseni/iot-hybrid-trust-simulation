# Manuscript 3 — Hybrid Horizontal–Vertical Trust Modeling for Dependency-Aware Trust Propagation in Multi-Layer IoT Service Chains

Reproducible implementation and released results for Manuscript #3.

> **Source of record:** This package is a snapshot of the Manuscript #3 project workspace. The final data may change in the future; the source workspace is authoritative.
>
> **Companion package:** [`iot-trust-data-generator`](../iot-trust-data-generator) — the shared synthetic data generator used by this simulation.
>
> **Boundary:** this package consumes generated inputs and owns all simulation results, model analysis, and figures. It does not duplicate the generator's input-generation or generator-validation artifacts.
>
> **License:** MIT — see [LICENSE](./LICENSE).
>
> **Citation:** see [CITATION.cff](./CITATION.cff).

**Released version:** `feedback-driven-v10-20261118`
**Batch:** 10 seeds per scenario, full mode (1000 devices, 100 time steps)
**Scenarios in this release:** S1 HorizontalTrust, S2 VerticalTrust, S3 JointTrust (S5 Locality and S6 Recovery are included in the code and results for completeness)

---

## 1. Package layout

```
iot-hybrid-trust-simulation/
├── src/                     # Simulator code (self-contained; runnable from here)
│   ├── conf/                # Configuration profiles loaded at runtime
│   ├── simulation_data/     # Device + infrastructure + QoS generators
│   ├── simulation_scenarios/ # S1, S2, S3, S5, S6
│   ├── trust_computation/   # CRF scoring, factor graph, fusion engine, evolution law
│   ├── adversary_detection/ # Detection utilities (out of scope for M3 results)
│   ├── visualization/       # Figure generation
│   ├── analysis/            # Result aggregation and CSV export
│   ├── utils/
│   ├── config.py
│   ├── run_all_scenarios_custom.py
│   ├── run_simulation.py
│   ├── verify_evidence_defaults.py
│   └── smoke_scenarios.py
├── data/
│   ├── input/v10/           # Frozen representative inputs (see §4)
│   ├── diagnostics/         # Input-data diagnostics
│   ├── validation/          # Model-validation outputs (CSV, JSON, YAML; placeholder)
│   └── results/
│       ├── tables/feedback-driven-v10-20261118/   # Aggregate statistics (CSV)
│       ├── S1_HorizontalOnly/feedback-driven-v10-20261118/
│       ├── S2_VerticalOnly/feedback-driven-v10-20261118/
│       ├── S3_JointTrust/feedback-driven-v10-20261118/
│       ├── S5_Locality/...
│       └── S6_Recovery/...
├── figures/                 # Manuscript-referenced figures
├── tools/
│   └── freeze_inputs.py     # Materialises inputs for one scenario/seed
├── README.md
├── EXECUTION_GUIDE.md
├── requirements.txt
└── .gitignore
```

---

## 2. Requirements

- Python 3.11+ (tested on 3.12)
- `pip install -r requirements.txt`
- NumPy, pandas, SciPy, scikit-learn, matplotlib, seaborn, networkx
- LaTeX (MiKTeX 24.1+ or TeX Live 2023+) only if you rebuild the manuscript PDF

---

## 3. Reproducing the released batch

From `src/`:

```bash
python run_all_scenarios_custom.py \
    --profile manuscript3 \
    --scenarios S1,S2,S3,S5,S6 \
    --seeds-per-scenario 10 \
    --workers 10 \
    --mode full \
    --version-tag feedback-driven-v10-20261118 \
    --manuscript-filter m3

python analysis/utils/export_latex_tables.py --version feedback-driven-v10-20261118
python verify_evidence_defaults.py
```

The first command regenerates per-seed results and figures; the second writes `data/results/tables/<version>/` (CSV only); the third runs six evidence/config checks (static defaults, dynamic defaults, scoring parameters, label blindness, path evidence, interaction evidence) and must end with `RESULT: PASS`.

Single-scenario smoke test:

```bash
python run_simulation.py --scenario S3 --quick
```

---

## 4. Input data

The batch runner generates inputs from a seed. `JointTrustSimulation` also accepts `frozen_input_dir` for S3, but the batch-runner CLI does not currently expose that option. The files in `data/input/v10/` are retained as input snapshots for audit; do not assume that rerunning the batch consumes them or reproduces every scenario-specific field until input parity has been verified.

| File | Scenario | Seed |
|---|---|---|
| `S1_seed-1_inputs.json` | HorizontalTrust | 1 |
| `S2_seed-11_inputs.json` | VerticalTrust | 11 |
| `S3_seed-21_inputs.json` | JointTrust | 21 |

Each file records device records, infrastructure components, and (for S2/S3) the per-device service paths. The materialization helper runs a scenario generator and writes a snapshot; it does not replay a snapshot:

```bash
python tools/freeze_inputs.py --scenario S3 --seed 21 --out data/input/v10
```

Device-level variables are produced by a Gaussian copula with a fixed dependence matrix and inverse-CDF marginal transforms. Infrastructure layer attributes are drawn from independent uniform marginals. The validation in the manuscript establishes internal statistical consistency (marginals, rank dependence), not real-world fidelity.

An audit rerun of S3 seed 21 reproduced the stored `device_data` exactly but did **not** reproduce the stored `infrastructure_data`. The released snapshot remains useful as a preserved input artifact, but it is not yet a full replay record for the current package state.

---

## 5. Results and provenance

Every seed run writes:

| Artifact | Meaning |
|---|---|
| `seed-*.json` (S1/S5/S6) or `analysis_seed-*.json` (S2/S3) | per-seed metrics and class indices |
| `analysis_seed-*.json` (S3) | `device_paths`, `failure_events`, `failure_exposure` |
| `provenance.json` | measured-vs-substituted evidence fields and config/defaults hashes |
| `*_trust_evolution.csv` | per-device trust trajectories |
| `events_failures.csv/.json` (S2) | effective failure schedule |

**Known limitation:** the current writer still uses the shared `provenance.json` name. In a multi-seed run, later seeds overwrite earlier manifests, so the v10 release does not provide a complete per-seed provenance manifest. Per-seed `analysis_seed-*.json` files are distinct, but they do not replace the missing manifests.

---

## 6. Results

Per-seed and aggregate results are stored under `data/results/` as CSV, JSON, and YAML. Model-validation outputs are stored under `data/validation/`. This package owns simulation results and analysis; generated input datasets and generator validation belong to the companion `iot-trust-data-generator` package. This README intentionally does not duplicate numerical results; use the result folders and the manuscript for authoritative values.

### Release-scope cautions

- The v10 run includes S1, S2, S3, S5, and S6. The adjacent `summary_S4.csv` is a 45-seed artifact from another run, not an S4 result from this v10 batch; do not cite it as v10 or as a Manuscript #3 result.
- The `5.9/` directories under S1–S3 are historical outputs, not the released v10 results.
- Manuscript #3's S1/S2/S3 evaluation is intentionally non-adversarial: S1 and S3 include malfunctioning devices, S2 is infrastructure-only with normal devices, and adversary detection belongs to the separate S4 / Manuscripts 4–5 work.
- Adversary-detection columns in the S1/S3 summaries are stored as zero despite having no adversary cohort. They are non-applicable placeholders, not measured detection performance; omit them from Manuscript #3 results or label them not evaluated/N/A. Do not treat this as a missing adversarial experiment.

---

## 7. Model summary (what the code actually does)

- **HorizontalTrust** — potential-based CRF scoring over device-to-device interactions, followed by a single bounded update law shared by every scenario (`trust_computation/horizontal_trust_evolution.py`). Trust is driven by *attributable* quality and by neighbour feedback; devices with no ratings are left untouched. Discriminative CRF parameter learning is off by default and documented as ill-posed in this scope (`learn_crf_potentials.py`).
- **VerticalTrust** — a service-scoped factor graph over a functional dependency DAG. Component marginals are computed by `SharedVerticalAssessor` and aggregated along each device's own service path, so a device's vertical trust depends only on the components it actually uses.
- **JointTrust** — configurable fusion (`trust_computation/joint_fusion.py`) with four policies (`weighted_sum`, `harmonic`, `min`, `veto`), fail-loud configuration validation, and recorded provenance. The evaluation uses `harmonic`.
- **Label blindness** — ground-truth class and failure schedule are used for generation and evaluation only; `assert_label_blind` fails the run if a label reaches an inference input.

---

## 8. Limitations

1. Synthetic data only; no real IoT trace was available for empirical equivalence validation.
2. Infrastructure attributes use independent uniform marginals, not the copula-config distributions.
3. The batch runner regenerates inputs from a seed; the frozen-input constructor is not exposed by the batch CLI. The S3 seed-21 audit reproduced device records but not infrastructure records.
4. Per-scenario `provenance.json` retains only the last seed's manifest in the v10 outputs and the current writer.
5. `LEARN_CRF` is off; the horizontal channel is not a trained CRF.
6. Manuscript 3 does not evaluate adversary detection. Zero-valued detection columns in S1/S3 outputs are non-applicable placeholders because there is no adversary cohort; adversary evaluation belongs to Manuscripts 4 and 5.

---

## 9. Citation / contact

**Sajad Pourmohseni** — [Google Scholar](https://scholar.google.com/citations?user=sleVGE4AAAAJ&hl=en) · [ResearchGate](https://www.researchgate.net/profile/Sajad-Pourmohseni) · [LinkedIn](https://www.linkedin.com/in/spurmohseni/)  
**Ahmad Akbari Azirani**

A persistent identifier for this release is pending; until it is issued, cite the version tag `feedback-driven-v10-20261118`.

**Publication status:** this directory is an initialized Git repository with a staged initial release (`LICENSE`, `CITATION.cff`, source, data, and figures). No commit or remote push has been performed yet; commit and push after reviewing the release contents and adding the GitHub remote.