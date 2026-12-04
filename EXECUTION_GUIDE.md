# Manuscript 3 — Execution Guide

How to reproduce the released batch (`feedback-driven-v10-20261118`) and rebuild the manuscript figures and tables.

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
    --seeds-per-scenario 10 \
    --workers 10 \
    --mode full \
    --version-tag feedback-driven-v10-20261118 \
    --manuscript-filter m3
```

Runtime is roughly 7–10 minutes on 10 workers. Outputs:

- `../data/results/S{1,2,3,5,6}_*/<version>/` — per-seed results, schedules, provenance
- `../figures/` — figures
- `../data/diagnostics/` — input diagnostics (updated automatically)

## 4. Export tables

```bash
python analysis/utils/export_latex_tables.py --version feedback-driven-v10-20261118
```

Writes `../data/results/tables/<version>/` (CSV only) and updates the figure version used by the manuscript.

## 5. Freeze inputs for inspection

The batch-runner CLI does not currently accept frozen input files. `JointTrustSimulation` supports `frozen_input_dir` for S3 when constructed directly; the helper below materializes an input snapshot for inspection and does not replay one.

```bash
python ../tools/freeze_inputs.py --scenario S3 --seed 21 --out ../data/input/v10
python ../tools/freeze_inputs.py --scenario S1 --seed 1  --out ../data/input/v10
python ../tools/freeze_inputs.py --scenario S2 --seed 11 --out ../data/input/v10
```

## 6. Compile the manuscript PDF (optional)

From the manuscript directory (outside this package):

```bash
pdflatex main.tex
pdflatex main.tex
```

Run twice for cross-references. The `\figVersion` macro in `preamble.tex` selects the figure directory (`feedback-driven-v10-20261118` by default).

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Unknown configuration profile 'manuscript3'` | Command run outside `src/`, or `conf/` missing | Run from `src/`; ensure `src/conf/manuscript3/` exists |
| `verify_evidence_defaults.py` fails STATIC check | A numeric default was hard-coded in trust code | Move the value to `src/conf/manuscript3/*.yaml` |
| Identical results for every seed | `--seeds-per-scenario` not passed, or seeds reused | Pass the seed count explicitly |
| Flat `../figures/` stale | Batch interrupted before the mirror step | Re-run, or call `mirror_version_to_flat(version)` from `utils/results_utils.py` |

## 7. Known limitations of the released batch

See `README.md` §8. In short: synthetic data only; per-scenario `provenance.json` keeps only the last seed's manifest; the batch CLI does not replay frozen inputs; the S3 seed-21 audit reproduced device records but not infrastructure records; `LEARN_CRF` is off.