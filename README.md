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

**Released results:** 30 seeds per scenario (S1/S2/S3 authoritative run set; S5/S6 included)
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
│   ├── input/
│   │   ├── examples/         # Frozen representative inputs (see §4)
│   │   └── diagnostics/      # Frozen input diagnostics (S2)
│   ├── diagnostics/          # Input-data diagnostics
│   ├── validation/           # Model-validation outputs
│   └── results/
│       ├── per_seed/         # Per-seed 30-seed results (S1/S2/S3 + config_snapshot)
│       ├── tables/           # Aggregate statistics (LaTeX macros, CSV)
│       ├── runs/             # Batch provenance manifests
│       └── README.md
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
    --seeds-per-scenario 30 \
    --workers 4 \
    --mode full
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

Exported summary tables and LaTeX macros are published directly under
`data/results/tables/` (`summary_S1..S3.csv`, `macros_*.tex`,
`aggregate_30seed_computed.json`); no separate export step is required to
consume the released results.

---

## 4. Input data

The batch runner generates inputs from a seed. The companion `iot-trust-data-generator` package provides the synthetic data generation.

Frozen representative input snapshots for audit are in `data/input/examples/`:

| File | Scenario | Seed |
|---|---|---|
| `S1_seed-1_inputs.json` | HorizontalTrust | 1 |
| `S2_seed-11_inputs.json` | VerticalTrust | 11 |
| `S3_seed-21_inputs.json` | JointTrust | 21 |

To materialize new frozen inputs:

```bash
python tools/freeze_inputs.py --scenario S3 --seed 21 --out data/input/examples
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

The published results include the authoritative 30-seed-per-scenario run for
S1/S2/S3 (plus S5 Locality and S6 Recovery):

- **S1 HorizontalTrust**: Malfunctioning device detection (no adversaries)
- **S2 VerticalTrust**: Infrastructure-only with normal devices
- **S3 JointTrust**: Combined device and infrastructure (malfunction-only, no adversaries)
- **S5 Locality**: Dependency-locality experiment
- **S6 Recovery**: Normal → Degraded → Recovered phase

Per-seed results are under `data/results/per_seed/` (S1/S2/S3, each with 30
seeds, plus `config_snapshot`); aggregate statistics and LaTeX macros are in
`data/results/tables/`; batch provenance manifests are in `data/results/runs/`.
The authoritative manuscript run set is the 30-seed set; a separate 10-seed
exploratory batch (`feedback-driven-v10`) is not the source of the manuscript
numbers.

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
2. Infrastructure attributes use independent uniform marginals, not copula-config distributions (documented; a defect only if copula-distributed infrastructure is essential — then rerun).
3. Frozen-input replay is implemented (`--frozen-input-dir`; verified S2/S3 reproduce exactly from frozen inputs and S1 within reconstruction tolerance of derived structures) but still needs to be exposed/documented as a clean-checkout end-to-end reproduction diff; by default the batch regenerates inputs from seed.
4. Per-seed provenance manifests (`provenance_seed-<seed>.json`) are written per scenario and seed for the published 1405.10.02 run (commit SHA, effective config, input hashes, failure schedule, output hashes, env), plus an aggregate `provenance.json`. A persistent DOI/tag for the accepted release is still pending.
5. `LEARN_CRF` is off; the horizontal channel is potential-based CRF scoring with fixed potentials plus a bounded update law, not a data-trained CRF.
6. Manuscript 3 does not evaluate adversary detection (next manuscript); S1/S3 zero detection columns are non-applicable placeholders.
7. Runtime configuration (`src/config.py` + `conf/manuscript3`) and the human-facing `configs/` copies should be verified equal; designate one authoritative source and export the effective snapshot.
8. Generator caveats (hard-coded copula matrix, inert scalar correlation, legacy lognormal path, uniform infrastructure marginals) should be marked/removed or repaired+tested; exported inapplicable metrics are emitted as `NA` (not 0.0) when a class is absent (e.g., S2 malfunctioning averages).

---

## 9. Documentation

- **EXECUTION_GUIDE.md** — Detailed execution instructions
- **configs/** — Human-facing configuration profiles (manuscript3)
- LaTeX macros and summary tables are in `data/results/tables/`
- Per-seed results and aggregates are in `data/results/per_seed/` and `data/results/tables/`

---

## 10. Citation / contact

**Sajad Pourmohseni** — [Google Scholar](https://scholar.google.com/citations?user=sleVGE4AAAAJ&hl=en) · [ResearchGate](https://www.researchgate.net/profile/Sajad-Pourmohseni) · [LinkedIn](https://www.linkedin.com/in/spurmohseni/)  
**Ahmad Akbari Azirani**