# Input data

The simulator generates its inputs in memory from a random seed; it does not yet read a frozen input file. The files here are the **exact inputs a released seed produced**, materialised with `tools/freeze_inputs.py` so that the released dataset can be inspected and checked.

| File | Scenario | Seed | Devices | Infrastructure layers |
|---|---|---|---|---|
| `v10/S1_seed-1_inputs.json` | HorizontalTrust | 1 | 1000 | none (healthy infrastructure) |
| `v10/S2_seed-11_inputs.json` | VerticalTrust | 11 | 1000 | MEC, Cloud, Radio, WAN + device paths |
| `v10/S3_seed-21_inputs.json` | JointTrust | 21 | 1000 | MEC, Cloud, Radio, WAN + device paths |

## Schema

```json
{
  "scenario": "S3",
  "seed": 21,
  "config_profile": "manuscript3",
  "device_data": [ { "device_id": "...", "initial_trust": 0.0, "...": "..." } ],
  "infrastructure_data": {
    "mec_servers":  [ { "entity_id": "mec_0", "cpu_utilization": 0.0, "...": "..." } ],
    "cloud_servers": [ ... ],
    "radio_nodes":  [ ... ],
    "wan_nodes":    [ ... ],
    "device_paths": { "radio": [0, 1, ...], "mec": [...], "wan": [...], "cloud": [...] }
  }
}
```

`device_paths[layer][d]` is the index of the component serving device `d`, which is what makes vertical trust path-aware.

## Regenerating

```bash
python tools/freeze_inputs.py --scenario S3 --seed 21 --out data/input/v10
```

## How the data are produced

- **Device variables** (initial trust, latency, reliability, signal strength) are drawn jointly from a Gaussian copula with a fixed dependence matrix, transformed to the target marginals by inverse CDF with clipping.
- **Infrastructure attributes** are drawn from independent uniform marginals per layer.
- **Service requirements** are assigned per device from a fixed service mix (`periodic_monitoring`, `edge_analytics`, `cloud_coordinated_control`).

The manuscript's validation establishes that the generated sample reproduces its specified marginals and rank dependence; it does not establish real-world fidelity. See `Shared_Simulation_Data_Generator/docs/` for the generation methodology.
