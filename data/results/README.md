# Results directory

This package owns all simulation results and model analysis. Generated input datasets come from the companion `iot-trust-data-generator` package; they are not duplicated here.

## Authoritative release

`tables/feedback-driven-v10-20261118/` and `S*_*/feedback-driven-v10-20261118/` are the results of the released batch (10 seeds per scenario, full mode).

| Path | Contents |
|---|---|
| `tables/feedback-driven-v10-20261118/summary_S*.csv` | per-metric mean, 95 % CI, n |
| `tables/feedback-driven-v10-20261118/macros_*.tex` | LaTeX macros consumed by the manuscript |
| `S1_HorizontalOnly/feedback-driven-v10-20261118/` | `seed-*.json`, `trust_evolution.csv`, `provenance.json` |
| `S2_VerticalOnly/feedback-driven-v10-20261118/` | per-layer trust CSVs, drift/QoS CSVs, `events_failures.*`, `analysis_seed-*.json` |
| `S3_JointTrust/feedback-driven-v10-20261118/` | H/V/J trajectories, `analysis_seed-*.json` with paths and failure exposure |
| `S5_Locality/...`, `S6_Recovery/...` | locality and recovery runs |

## Everything else is historical

Directories such as `S2_VerticalOnly_v1.0/`, `S3_JointTrust_v1.0/`, `S4_Adversarial/5.9/`, and any unversioned `S*/` files predate the current model. Do not cite them.

## Caveats

- `provenance.json` is written once per scenario directory, so only the last seed's manifest survives a multi-seed run. Per-seed `analysis_seed-*.json` files are complete.
- `tables/feedback-driven-v10-20261118/summary_S4.csv` was produced from an older S4 artifact (`n = 45`) because S4 was not part of this batch. It is not a v10 result.
- Large CSVs (per-device trajectories) make this directory ~30 MB; use Git LFS if publishing to GitHub.
