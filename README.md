# iot-hybrid-trust-simulation

Hybrid Horizontal–Vertical Trust Modeling for Dependency-Aware Trust Propagation in Multi-Layer IoT Service Chains.

Reproducible implementation and released results for the trust modeling manuscript.

> **Source of record:** This package is a snapshot of the Manuscript #3 project workspace. The final data may change in the future; the source workspace is authoritative.
>
> **Companion package:** [`iot-trust-data-generator`](../iot-trust-data-generator) — the shared synthetic data generator used by this simulation.
>
> **Boundary:** This package consumes generated inputs and owns all simulation results, model analysis, and figures. It does not duplicate the generator's input-generation or generator-validation artifacts.
>
> **License:** MIT — see [LICENSE](./LICENSE).
>
> **Citation:** see [CITATION.cff](./CITATION.cff).

**Released version:** `05.09.11` (corresponds to manuscript results from 05.09.11)
**Scenarios:** S1 HorizontalTrust, S2 VerticalTrust, S3 JointTrust, S5 Locality, S6 Recovery

---

## 1. Package layout

```
iot-hybrid-trust-simulation/
├── src/                     # Simulator code (self-contained; runnable from here)
│   ├── conf/                # Configuration profiles loaded at runtime (manuscript3)
│   ├── simulation_scenarios/ # S1, S2, S3, S5, S6
│   ├── trust_computation/   # CRF scoring, factor graph, fusion engine, evolution law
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
│   ├── validation/          # Model-validation outputs
│   └── results/
│       ├── tables/05.09.11/   # Aggregate statistics (LaTeX macros, CSV)
│       ├── S1_HorizontalOnly/05.09.11/
│       ├── S2_VerticalOnly/05.09.11/
│       ├── S3_JointTrust/05.09.11/
│       ├── S5_Locality/05.09.11/
│       ├── S6_Recovery/05.09.11/
│       └── smoke-<date>/      # Smoke test results (gitignored, not for publication)
├── figures/                 # Manuscript-referenced figures
├── tools/
│   └── freeze_inputs.py     # Materialises inputs for one scenario/seed
├── configs/                 # Human-facing copy of active profiles (manuscript3)
├── README.md
├── EXECUTION_GUIDE.md
├── requirements.txt
└── .gitignore
```

---

## 2. Requirements

- Python 3.11+ (tested on 3.12)
- `pip install -r requirements.txt`
- Key dependencies: NumPy, pandas, SciPy, scikit-learn, matplotlib, seaborn, networkx, pgmpy, graphviz, cairosvg, pydot, jsonschema, PyYAML, synthia
- LaTeX (MiKTeX 24.1+ or TeX Live 2023+) only if you rebuild the manuscript PDF

---

## 3. Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run a single scenario (smoke test)

From the project root:

```bash
python src/run_simulation.py --scenario S3 --quick
```

Or from `src/`:

```bash
cd src
python run_simulation.py --scenario S3 --quick
```

This runs the JointTrust scenario (S3) with 50 devices and 20 time steps.

### Run all scenarios (batch mode)

```bash
python src/run_all_scenarios_custom.py \
    --profile balanced \
    --scenarios S1,S2,S3,S5,S6 \
    --seeds-per-scenario 10 \
    --workers 4 \
    --mode full \
    --version-tag 05.09.11
```

### Verify configuration

```bash
python src/verify_evidence_defaults.py
```

Should output `RESULT: PASS` after six checks.

### Run smoke tests for all scenarios

```bash
python src/smoke_scenarios.py
```

### Export LaTeX tables from results

```bash
python src/analysis/utils/export_latex_tables.py --version 05.09.11
```

---

## 4. Input data

The batch runner generates inputs from a seed. The companion `iot-trust-data-generator` package provides the synthetic data generation.

Frozen input snapshots for audit are in `data/input/v10/`:

| File | Scenario | Seed |
|---|---|---|
| `S1_seed-1_inputs.json` | HorizontalTrust | 1 |
| `S2_seed-11_inputs.json` | VerticalTrust | 11 |
| `S3_seed-21_inputs.json` | JointTrust | 21 |

To materialize new frozen inputs:

```bash
python tools/freeze_inputs.py --scenario S3 --seed 21 --out data/input/v10
```

Device-level variables are produced by a Gaussian copula with a fixed dependence matrix and inverse-CDF marginal transforms. Infrastructure layer attributes are drawn from independent uniform marginals.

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

**Known limitation:** The current writer uses the shared `provenance.json` name. In a multi-seed run, later seeds overwrite earlier manifests.

---

## 6. Released results

The `05.09.11` release includes:

- **S1 HorizontalTrust**: Malfunctioning device detection (no adversaries)
- **S2 VerticalTrust**: Infrastructure-only with normal devices
- **S3 JointTrust**: Combined device and infrastructure (malfunction-only, no adversaries)
- **S5 Locality**: Dependency-locality experiment
- **S6 Recovery**: Normal → Degraded → Recovered phase

Results are stored under `data/results/` as JSON and CSV. LaTeX macros for tables are in `data/results/tables/05.09.11/`.

### Release-scope cautions

- Manuscript #3's S1/S2/S3 evaluation is intentionally non-adversarial: S1 and S3 include malfunctioning devices, S2 is infrastructure-only with normal devices.
- Adversary detection belongs to separate projects (`iot-adversary-detection`, `iot-realtime-trust-detection`).
- Zero-valued detection columns in S1/S3 outputs are non-applicable placeholders (no adversary cohort).

---

## 7. Model summary

- **HorizontalTrust** — Potential-based CRF scoring over device-to-device interactions, followed by a single bounded update law (`trust_computation/horizontal_trust_evolution.py`). Trust is driven by *attributable* quality and neighbour feedback; devices with no ratings are left untouched. Discriminative CRF parameter learning is off by default (`learn_crf_potentials.py`).
- **VerticalTrust** — Service-scoped factor graph over a functional dependency DAG. Component marginals computed by `SharedVerticalAssessor` and aggregated along each device's service path.
- **JointTrust** — Configurable fusion (`trust_computation/joint_fusion.py`) with four policies (`weighted_sum`, `harmonic`, `min`, `veto`), fail-loud configuration validation, and recorded provenance. The evaluation uses `harmonic` with weights `w_H=0.767`, `w_V=0.233`.
- **Label blindness** — Ground-truth class and failure schedule used for generation and evaluation only; `assert_label_blind` fails if a label reaches an inference input.

---

## 8. Limitations

1. Synthetic data only; no real IoT trace for empirical equivalence validation.
2. Infrastructure attributes use independent uniform marginals, not copula-config distributions.
3. Batch runner regenerates inputs from seed; frozen-input constructor not exposed by batch CLI.
4. Per-scenario `provenance.json` retains only the last seed's manifest.
5. `LEARN_CRF` is off; horizontal channel is not a trained CRF.
6. Manuscript 3 does not evaluate adversary detection.

---

## 9. Documentation

- **EXECUTION_GUIDE.md** — Detailed execution instructions
- **configs/** — Human-facing configuration profiles (manuscript3)
- LaTeX macros for tables are in `data/results/tables/05.09.11/`

---

## 10. Citation / contact

**Sajad Pourmohseni** — [Google Scholar](https://scholar.google.com/citations?user=sleVGE4AAAAJ&hl=en) · [ResearchGate](https://www.researchgate.net/profile/Sajad-Pourmohseni) · [LinkedIn](https://www.linkedin.com/in/spurmohseni/)  
**Ahmad Akbari Azirani**

Cite the version tag `05.09.11` (corresponding to manuscript results).