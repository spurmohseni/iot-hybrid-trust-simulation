# Manuscript 3 — Execution Guide

How to reproduce the authoritative released batch (30 seeds per scenario for
S1/S2/S3, plus S5/S6) and rebuild the manuscript figures and tables.

## 1. Prerequisites

- Windows 10/11 (tested), Linux, or macOS
- Python 3.11+ (3.12 recommended)
- 8 GB+ RAM, ~3 GB free disk for one batch
- LaTeX (MiKTeX 24.1+ or TeX Live 2023+) only if rebuilding the manuscript PDF

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

All commands below are run from the **`src/`** directory, which is self-contained (it carries its own `conf/` profiles).

## 2. Sanity checks first

```bash
python verify_evidence_defaults.py
```

Must end with `RESULT: PASS`. It checks six things: no silent numeric defaults in the trust code, evidence defaults load and fail loudly, scoring parameters load, the label-blindness guard is wired, path-scoped evidence is present, and interaction outcomes/ratings/feedback are populated.

A single-scenario smoke test:

```bash
python run_simulation.py --scenario S3 --quick
```

## 3. Reproduce the released batch

```bash
python run_all_scenarios_custom.py \
    --profile manuscript3 \
    --scenarios S1,S2,S3,S5,S6 \
    --seeds-per-scenario 30 \
    --workers 10 \
    --mode full \
    --manuscript-filter m3
```

Runtime is roughly 30–60 minutes on 10 workers. Outputs:

- `../data/results/per_seed/S{1,2,3}/` — per-seed results (30 seeds each) and `config_snapshot/`
- `../data/results/tables/` — exported summary CSVs and LaTeX macros
- `../figures/` — figures
- `../data/diagnostics/` — input diagnostics (updated automatically)

## 4. Export tables

The released summary CSVs and LaTeX macros are already published under
`../data/results/tables/`. To regenerate them from a fresh run:

```bash
python analysis/utils/export_latex_tables.py --results ../data/results --out ../data/results/tables
```

(If `export_latex_tables.py` is not present in your checkout, the published
`../data/results/tables/` contents are the authoritative exported results.)

## 5. Freeze inputs for inspection

The batch-runner CLI does not currently accept frozen input files. `JointTrustSimulation` supports `frozen_input_dir` for S3 when constructed directly; the helper below materializes an input snapshot for inspection and does not replay one.

```bash
python ../tools/freeze_inputs.py --scenario S3 --seed 21 --out ../data/input/examples
python ../tools/freeze_inputs.py --scenario S1 --seed 1  --out ../data/input/examples
python ../tools/freeze_inputs.py --scenario S2 --seed 11 --out ../data/input/examples
```

## 6. Compile the manuscript PDF (optional)

From the manuscript directory (outside this package):

```bash
pdflatex main.tex
pdflatex main.tex
```

Run twice for cross-references. Figures are selected by the `\figVersion` macro in
`preamble.tex`; the published figures are under `figures/` (no version suffix).

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Unknown configuration profile 'manuscript3'` | Command run outside `src/`, or `conf/` missing | Run from `src/`; ensure `src/conf/manuscript3/` exists |
| `verify_evidence_defaults.py` fails STATIC check | A numeric default was hard-coded in trust code | Move the value to `src/conf/manuscript3/*.yaml` |
| Identical results for every seed | `--seeds-per-scenario` not passed, or seeds reused | Pass the seed count explicitly |
| Flat `../figures/` stale | Batch interrupted before the mirror step | Re-run, or call `mirror_version_to_flat(version)` from `utils/results_utils.py` |

## 7. Known limitations of the released batch

See `README.md` §8. In short: synthetic data only; per-scenario `provenance.json` keeps only the last seed's manifest; the batch CLI does not replay frozen inputs; the S3 seed-21 audit reproduced device records but not infrastructure records; `LEARN_CRF` is off.