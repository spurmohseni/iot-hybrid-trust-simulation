"""Model-derived ideal reference heatmaps for Manuscript #3.

This script generates *ideal* heatmaps from the formal computational model,
not from simulation outputs and not from arbitrary mock tables.  The purpose
is to show what the model predicts when its assumptions hold exactly.

Formal model
============
This script uses the service-specific CRF + Factor Graph formal model from
Phase 4A.1 / Proposal 06-07: TMS as the sole trustor, devices and
infrastructure resources as trustees, service templates/requests/bindings,
and service-specific dependency graphs.  It does not use the older five-layer
recursive update that is still present in the current manuscript text.

Horizontal (CRF):  T_H(d) = P(Y_d = 1 | X_d, G_H)
Vertical (FG):     T_V(s,r) = E[Z_{s,r} | E, Q, G_V^{s,r}]
Fusion:            T_J = beta * T_H + (1 - beta) * T_V

The formal CRF is binary.  S4 is generated only as an explicitly labelled
illustrative extension; it is not part of the binary formal model.

The temporal trajectories and the mean-field CRF surrogate are illustrative
devices for visualization.  The formal model defines the posterior at each
time; it does not prescribe a particular AR(1) trajectory or a particular
mean-field approximation.

Ideal patterns
==============
1. T_H separates normal > malfunctioning (and adversary in the S4 extension).
2. T_V separates healthy paths > degraded > failed.
3. corr(T_H(d), T_V(c)) is approximately zero on bound pairs: the dimensions
   are separate by construction.
4. corr(T_H(d), T_H(d')) is high within a behavioural/service group; cross-group
   values reflect class separation, not a causal anticorrelation.
5. corr(T_V(d), T_V(d')) is high for devices sharing an infrastructure path.
6. Device-to-infrastructure plots show path exposure, not a dense similarity
   table.  Only bound pairs exist in the formal model.

The device-to-device similarity is generated in four variants: behavioural
evidence, T_H, T_V, and T_J.  The historical filename
``device_to_device_trust_similarity_all_devices_ideal.png`` is the behavioural
variant; the scalar-trust variants are written to separate files.  The formal
model does not define one scalar "trust similarity"; the dimensions are
separate and must not be substituted for one another.

Audit of the previous version
=============================
The previous script produced plausible-looking images but not model-derived
expectations.  Its main defects were:

* arbitrary per-group means and simulation-era group counts;
* device-device similarity defined as 1 - |T_i - T_j|, which is a trust-level
  distance, not behavioural evidence similarity;
* an arbitrary device-infrastructure similarity lookup table, filled densely,
  although the formal model has sparse service-specific bindings only;
* independent per-device noise, so the trust-correlation matrix had no
  block structure;
* independent device/infrastructure random walks, so device-infrastructure
  correlations were random rather than the formal expected near-zero;
* identical selected/all variants of the trust-correlation figure;
* a default --version 05.08.18 output path that did not match the existing
  unversioned image tree.

This rewrite replaces all of that with an explicit, deterministic, documented
model population, while keeping the original output filenames and layout.

Usage
=====
    python visualization/generate_reference_diagrams.py
    python visualization/generate_reference_diagrams.py --n-devices 200 --scenarios S3_JointTrust --dpi 150
    python visualization/generate_reference_diagrams.py --version 05.08.18

Default output: docs/images/<scenario>/heatmap/
Versioned output: docs/images/<version>/<scenario>/heatmap/
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle


# ---------------------------------------------------------------------------
# Presentation constants (match visualization/trust_plots.py)
# ---------------------------------------------------------------------------
DEVICE_COLORS = {
    "normal": "#2ca02c",
    "malfunctioning": "#ff7f0e",
    "adversary": "#d62728",
}
INFRA_COLORS = {"normal": "black", "failed": "gray"}

DEVICE_CLASS_ORDER = {"normal": 0, "malfunctioning": 1, "adversary": 2}
INFRA_CLASS_ORDER = {"normal": 0, "failed": 1}
LAYER_ORDER = {"radio": 0, "mec": 1, "wan": 2, "cloud": 3}

LAYOUT_DEVICE_TO_DEVICE = {
    "left": 0.22,
    "bottom": 0.24,
    "width": 0.60,
    "height": 0.62,
}
LAYOUT_DEVICE_TO_INFRA = {
    "left": 0.22,
    "bottom": 0.26,
    "width": 0.58,
    "height": 0.60,
}

# Set from the command line in main().
OUTPUT_DPI = 300

# Presentation profiles, not simulation results.  The formal model prescribes
# structure (device class, service class, path binding, component state); it
# does not prescribe exact population proportions.
SCENARIO_PROFILES: Dict[str, Dict] = {
    "S1_HorizontalOnly": {
        "device_classes": {"normal": 0.8, "malfunctioning": 0.1, "adversary": 0.1},
        "service_classes": {"local": 0.5, "edge": 0.5},
        "failures": [],
        "primary_quantity": "H",
        "description": "Behaviour-only; healthy infrastructure.",
    },
    "S2_VerticalOnly": {
        "device_classes": {"normal": 0.7, "malfunctioning": 0.2, "adversary": 0.1},
        "service_classes": {"edge": 0.5, "cloud": 0.5},
        "failures": [("mec", 0, "failed", 25), ("wan", 0, "failed", 55)],
        "primary_quantity": "V",
        "description": "Infrastructure-only; mixed device conditions.",
    },
    "S3_JointTrust": {
        "device_classes": {"normal": 0.6, "malfunctioning": 0.3, "adversary": 0.1},
        "service_classes": {"local": 0.2, "edge": 0.4, "cloud": 0.4},
        "failures": [
            ("radio", 0, "degraded", 15),
            ("mec", 0, "failed", 25),
            ("wan", 0, "failed", 55),
        ],
        "primary_quantity": "J",
        "description": "Matched device + infrastructure conditions.",
    },
    "S4_Adversarial": {
        "device_classes": {"normal": 0.6, "malfunctioning": 0.3, "adversary": 0.1},
        "service_classes": {"local": 0.2, "edge": 0.4, "cloud": 0.4},
        "failures": [
            ("radio", 0, "degraded", 15),
            ("mec", 0, "failed", 25),
            ("wan", 0, "failed", 55),
        ],
        "primary_quantity": "J",
        "description": "Illustrative extension; the formal CRF is binary.",
    },
}


# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelParams:
    beta: float = 0.7667

    # Horizontal CRF mean-field surrogate.
    crf_bias: float = -4.5
    crf_feature_weight: float = 8.0
    crf_peer_weight: float = 0.55
    crf_iterations: int = 40
    crf_tol: float = 1e-6

    # Temporal dynamics.
    tau_h: float = 18.0
    tau_v: float = 10.0
    ar_phi: float = 0.82
    noise_h: float = 0.012
    noise_v: float = 0.010
    common_h: float = 0.020
    common_v: float = 0.012

    # Infrastructure states.
    component_healthy: float = 0.95
    component_degraded: float = 0.55
    component_failed: float = 0.10
    component_noise: float = 0.02

    # Behavioural feature model.
    feature_means: Optional[Dict[str, np.ndarray]] = None
    feature_sds: Optional[Dict[str, float]] = None

    # Similarity kernel.
    similarity_sigma: float = 0.35

    # Deployment.
    n_zones: int = 10

    def __post_init__(self) -> None:
        if self.feature_means is None:
            object.__setattr__(
                self,
                "feature_means",
                {
                    "normal": np.array([0.86, 0.88, 0.85, 0.84, 0.87]),
                    "malfunctioning": np.array([0.36, 0.31, 0.41, 0.33, 0.38]),
                    "adversary": np.array([0.24, 0.20, 0.30, 0.22, 0.28]),
                },
            )
        if self.feature_sds is None:
            object.__setattr__(
                self,
                "feature_sds",
                {"normal": 0.05, "malfunctioning": 0.08, "adversary": 0.10},
            )


# ---------------------------------------------------------------------------
# Population container
# ---------------------------------------------------------------------------
@dataclass
class ModelPopulation:
    scenario: str
    n_devices: int
    n_components: int

    device_classes: List[str]
    service_classes: List[str]
    zones: List[int]
    features: np.ndarray
    path_components: List[List[Tuple[str, int, float]]]
    path_infra_class: List[str]

    T_H: np.ndarray
    T_V: np.ndarray
    T_J: np.ndarray

    component_layers: List[str]
    component_indices: List[int]
    component_states: List[str]
    component_trust: np.ndarray

    group_bounds: List[Tuple[int, int, str, str]]
    ordered_components: List[Tuple[str, int]]

    h_series: np.ndarray
    v_series: np.ndarray
    j_series: np.ndarray
    component_series: np.ndarray

    h_residual: np.ndarray
    v_residual: np.ndarray
    component_residual: np.ndarray

    exposure: np.ndarray
    bound_similarity: np.ndarray
    device_infra_correlation: np.ndarray


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _largest_remainder(proportions: Dict[str, float], n: int) -> Dict[str, int]:
    total = float(sum(proportions.values()))
    if total <= 0:
        raise ValueError("proportions must have a positive sum")
    raw = {key: value * n / total for key, value in proportions.items()}
    counts = {key: int(np.floor(value)) for key, value in raw.items()}
    remainder = n - sum(counts.values())
    order = sorted(raw, key=lambda key: raw[key] - counts[key], reverse=True)
    for key in order[:remainder]:
        counts[key] += 1
    return counts


def _ar1_noise(
    n_steps: int,
    n_series: int,
    phi: float,
    sigma: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    if n_steps <= 0 or n_series <= 0:
        return np.zeros((n_steps, n_series))
    noise = np.zeros((n_steps, n_series))
    noise[0] = rng.normal(0.0, sigma, n_series)
    innovation = rng.normal(
        0.0,
        sigma * np.sqrt(max(0.0, 1.0 - phi * phi)),
        size=(n_steps - 1, n_series),
    )
    for t in range(1, n_steps):
        noise[t] = phi * noise[t - 1] + innovation[t - 1]
    return noise


# ---------------------------------------------------------------------------
# Population generation
# ---------------------------------------------------------------------------
def _assign_classes(
    scenario: str,
    n_devices: int,
    params: ModelParams,
    rng: np.random.RandomState,
) -> Tuple[List[str], List[str], List[int]]:
    profile = SCENARIO_PROFILES[scenario]

    device_counts = _largest_remainder(profile["device_classes"], n_devices)
    device_classes: List[str] = []
    for cls in sorted(device_counts, key=lambda c: DEVICE_CLASS_ORDER[c]):
        device_classes.extend([cls] * device_counts[cls])

    service_names = list(profile["service_classes"].keys())
    weights = np.array(
        [profile["service_classes"][name] for name in service_names], dtype=float
    )
    weights /= weights.sum()
    service_classes = list(rng.choice(service_names, size=n_devices, p=weights))
    zones = [int(i % params.n_zones) for i in range(n_devices)]
    return device_classes, service_classes, zones


def _generate_features(
    device_classes: Sequence[str],
    params: ModelParams,
    rng: np.random.RandomState,
) -> np.ndarray:
    n_devices = len(device_classes)
    features = np.zeros((n_devices, 5), dtype=float)
    for cls in sorted(set(device_classes), key=lambda c: DEVICE_CLASS_ORDER[c]):
        idx = np.array([i for i, value in enumerate(device_classes) if value == cls])
        features[idx] = rng.normal(
            params.feature_means[cls],
            params.feature_sds[cls],
            size=(len(idx), len(params.feature_means[cls])),
        )
    return np.clip(features, 0.01, 0.99)


def _component_layer_counts(n_components: int) -> Dict[str, int]:
    n_radio = max(1, int(round(0.40 * n_components)))
    n_mec = max(1, int(round(0.30 * n_components)))
    n_wan = max(1, int(round(0.20 * n_components)))
    n_cloud = max(1, n_components - n_radio - n_mec - n_wan)

    while n_radio + n_mec + n_wan + n_cloud > n_components:
        largest = max(
            [("radio", n_radio), ("mec", n_mec), ("wan", n_wan), ("cloud", n_cloud)],
            key=lambda item: item[1],
        )[0]
        if largest == "radio":
            n_radio -= 1
        elif largest == "mec":
            n_mec -= 1
        elif largest == "wan":
            n_wan -= 1
        else:
            n_cloud -= 1
        if min(n_radio, n_mec, n_wan, n_cloud) <= 0:
            break
    while n_radio + n_mec + n_wan + n_cloud < n_components:
        n_radio += 1

    return {"radio": n_radio, "mec": n_mec, "wan": n_wan, "cloud": n_cloud}


def _build_components(
    scenario: str,
    n_components: int,
    params: ModelParams,
    rng: np.random.RandomState,
) -> Tuple[List[str], List[int], List[str], np.ndarray, Dict[Tuple[str, int], int]]:
    counts = _component_layer_counts(n_components)

    component_layers: List[str] = []
    component_indices: List[int] = []
    for layer in ("radio", "mec", "wan", "cloud"):
        for index in range(counts[layer]):
            component_layers.append(layer)
            component_indices.append(index)

    states = ["healthy"] * len(component_layers)
    profile = SCENARIO_PROFILES[scenario]
    for layer, index, state, _step in profile["failures"]:
        if layer not in counts or index >= counts[layer]:
            continue
        position = None
        for pos, (comp_layer, comp_index) in enumerate(
            zip(component_layers, component_indices)
        ):
            if comp_layer == layer and comp_index == index:
                position = pos
                break
        if position is None:
            continue
        if states[position] == "healthy" or state == "failed":
            states[position] = state

    trust = np.empty(len(component_layers), dtype=float)
    for i, state in enumerate(states):
        if state == "healthy":
            trust[i] = params.component_healthy
        elif state == "degraded":
            trust[i] = params.component_degraded
        else:
            trust[i] = params.component_failed
        trust[i] = float(
            np.clip(trust[i] + rng.normal(0.0, params.component_noise), 0.01, 0.99)
        )

    lookup = {
        (layer, index): pos
        for pos, (layer, index) in enumerate(zip(component_layers, component_indices))
    }
    return component_layers, component_indices, states, trust, lookup


def _build_paths(
    services: Sequence[str],
    zones: Sequence[int],
    counts: Dict[str, int],
) -> List[List[Tuple[str, int, float]]]:
    paths: List[List[Tuple[str, int, float]]] = []
    for service, zone in zip(services, zones):
        radio = int(zone % counts["radio"])
        mec = int((zone // 2) % counts["mec"])
        wan = int(zone % counts["wan"])
        cloud = int(zone % counts["cloud"])

        if service == "local":
            path = [("radio", radio, 1.0)]
        elif service == "edge":
            path = [("radio", radio, 1.0), ("mec", mec, 0.95)]
        elif service == "cloud":
            path = [
                ("radio", radio, 1.0),
                ("mec", mec, 0.95),
                ("wan", wan, 0.90),
                ("cloud", cloud, 0.85),
            ]
        else:
            raise ValueError(f"Unknown service class {service!r}")
        paths.append(path)
    return paths


def _crf_posterior(
    features: np.ndarray,
    device_classes: Sequence[str],
    service_classes: Sequence[str],
    params: ModelParams,
) -> np.ndarray:
    """Mean-field surrogate for the binary CRF posterior.

    The formal CRF is P(Y|X,G_H) = exp(sum_i psi_i + sum_ij psi_ij) / Z.
    This surrogate uses a logistic unary term and a peer-mean pairwise term:

        T_H(d) <- sigmoid(b0 + b_x x_d + eta mean_{j in N(d)} T_H(j))

    It is not full partition-function inference; it is a transparent,
    deterministic approximation with the same qualitative behaviour.
    """
    n_devices = len(device_classes)
    x = features.mean(axis=1)

    groups: Dict[Tuple[str, str], List[int]] = {}
    for index in range(n_devices):
        groups.setdefault((device_classes[index], service_classes[index]), []).append(
            index
        )

    trust = np.full(n_devices, 0.5, dtype=float)
    for _ in range(params.crf_iterations):
        updated = np.empty(n_devices, dtype=float)
        for indices in groups.values():
            idx = np.asarray(indices, dtype=int)
            peer_mean = float(trust[idx].mean())
            updated[idx] = _sigmoid(
                params.crf_bias
                + params.crf_feature_weight * x[idx]
                + params.crf_peer_weight * peer_mean
            )
        if np.max(np.abs(updated - trust)) < params.crf_tol:
            trust = updated
            break
        trust = 0.5 * trust + 0.5 * updated
    return np.clip(trust, 0.01, 0.99)


def _service_vertical_trust(
    path_components: Sequence[Sequence[Tuple[str, int, float]]],
    component_lookup: Dict[Tuple[str, int], int],
    component_trust: np.ndarray,
) -> np.ndarray:
    """AND/bottleneck requirement factor over the realized service path."""
    vertical = np.empty(len(path_components), dtype=float)
    for index, path in enumerate(path_components):
        if not path:
            vertical[index] = 1.0
            continue
        values = [
            float(component_trust[component_lookup[(layer, component)]])
            for layer, component, _weight in path
        ]
        vertical[index] = float(min(values))
    return np.clip(vertical, 0.01, 0.99)


def _path_infra_class(
    path_components: Sequence[Sequence[Tuple[str, int, float]]],
    component_states: Sequence[str],
    component_lookup: Dict[Tuple[str, int], int],
) -> List[str]:
    classes: List[str] = []
    for path in path_components:
        failed = any(
            component_states[component_lookup[(layer, component)]] != "healthy"
            for layer, component, _weight in path
        )
        classes.append("failed" if failed else "normal")
    return classes


def _failure_steps(
    scenario: str,
    component_layers: Sequence[str],
    component_indices: Sequence[int],
    component_states: Sequence[str],
) -> Dict[int, int]:
    profile = SCENARIO_PROFILES[scenario]
    steps: Dict[int, int] = {}
    for layer, index, _state, step in profile["failures"]:
        for pos, (comp_layer, comp_index) in enumerate(
            zip(component_layers, component_indices)
        ):
            if comp_layer == layer and comp_index == index:
                steps[pos] = int(step)
                break
    for pos, state in enumerate(component_states):
        if state != "healthy" and pos not in steps:
            steps[pos] = 0
    return steps


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------
def _build_horizontal_series(
    T_H: np.ndarray,
    device_classes: Sequence[str],
    params: ModelParams,
    rng: np.random.RandomState,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_devices = len(T_H)
    noise = _ar1_noise(n_steps, n_devices, params.ar_phi, params.noise_h, rng)
    class_names = sorted(set(device_classes), key=lambda c: DEVICE_CLASS_ORDER[c])
    common = _ar1_noise(n_steps, len(class_names), params.ar_phi, params.common_h, rng)

    series = np.empty((n_steps, n_devices), dtype=float)
    residual = np.empty((n_steps, n_devices), dtype=float)
    for t in range(n_steps):
        base = T_H + (0.5 - T_H) * np.exp(-(t + 1) / params.tau_h)
        for class_index, class_name in enumerate(class_names):
            idx = np.array(
                [i for i, value in enumerate(device_classes) if value == class_name]
            )
            series[t, idx] = base[idx] + noise[t, idx] + common[t, class_index]
            residual[t, idx] = noise[t, idx] + common[t, class_index]
    return np.clip(series, 0.01, 0.99), residual


def _build_vertical_series(
    T_V: np.ndarray,
    path_components: Sequence[Sequence[Tuple[str, int, float]]],
    component_lookup: Dict[Tuple[str, int], int],
    component_states: Sequence[str],
    failure_steps: Dict[int, int],
    params: ModelParams,
    rng: np.random.RandomState,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_devices = len(T_V)
    noise = _ar1_noise(n_steps, n_devices, params.ar_phi, params.noise_v, rng)

    signatures: Dict[Tuple[Tuple[str, int], ...], List[int]] = {}
    for index, path in enumerate(path_components):
        signature = tuple(sorted((layer, component) for layer, component, _ in path))
        signatures.setdefault(signature, []).append(index)

    signature_names = list(signatures.keys())
    signature_index = {name: pos for pos, name in enumerate(signature_names)}
    common = _ar1_noise(
        n_steps, max(1, len(signature_names)), params.ar_phi, params.common_v, rng
    )

    series = np.empty((n_steps, n_devices), dtype=float)
    residual = np.empty((n_steps, n_devices), dtype=float)
    for index, path in enumerate(path_components):
        healthy_baseline = (
            min(params.component_healthy for _layer, _component, _weight in path)
            if path
            else 1.0
        )
        final_value = float(T_V[index])

        first_failure = n_steps
        for layer, component, _weight in path:
            position = component_lookup[(layer, component)]
            if component_states[position] != "healthy":
                first_failure = min(first_failure, failure_steps.get(position, 0))

        signature = tuple(sorted((layer, component) for layer, component, _ in path))
        common_series = common[:, signature_index[signature]]

        for t in range(n_steps):
            if t < first_failure:
                value = healthy_baseline
            else:
                value = healthy_baseline + (final_value - healthy_baseline) * (
                    1.0 - np.exp(-(t - first_failure + 1) / params.tau_v)
                )
            series[t, index] = value + noise[t, index] + common_series[t]
            residual[t, index] = noise[t, index] + common_series[t]
    return np.clip(series, 0.01, 0.99), residual


def _build_component_series(
    component_trust: np.ndarray,
    failure_steps: Dict[int, int],
    params: ModelParams,
    rng: np.random.RandomState,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_components = len(component_trust)
    noise = _ar1_noise(n_steps, n_components, params.ar_phi, params.noise_v, rng)
    common = _ar1_noise(n_steps, n_components, params.ar_phi, params.common_v, rng)

    series = np.empty((n_steps, n_components), dtype=float)
    residual = np.empty((n_steps, n_components), dtype=float)
    for component in range(n_components):
        start = params.component_healthy
        final = float(component_trust[component])
        first_change = failure_steps.get(component, n_steps)
        for t in range(n_steps):
            if t < first_change:
                value = start
            else:
                value = start + (final - start) * (
                    1.0 - np.exp(-(t - first_change + 1) / params.tau_v)
                )
            series[t, component] = value + noise[t, component] + common[t, component]
            residual[t, component] = noise[t, component] + common[t, component]
    return np.clip(series, 0.01, 0.99), residual


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------
def _behavioural_similarity(features: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian RBF similarity over raw behavioural evidence.

    The features are already on a [0, 1] scale.  Standardizing them would
    inflate distances in 5-D and make all off-diagonal similarities collapse
    to zero, so the RBF is applied directly to the evidence vectors.
    """
    sq = np.sum(features * features, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (features @ features.T)
    d2 = np.maximum(d2, 0.0)
    return np.exp(-d2 / (2.0 * sigma * sigma))


def _exposure_matrix(
    path_components: Sequence[Sequence[Tuple[str, int, float]]],
    component_lookup: Dict[Tuple[str, int], int],
    n_components: int,
) -> np.ndarray:
    matrix = np.zeros((len(path_components), n_components), dtype=float)
    for device, path in enumerate(path_components):
        for layer, component, weight in path:
            matrix[device, component_lookup[(layer, component)]] = float(weight)
    return matrix


def _bound_trust_similarity(
    T_H: np.ndarray,
    path_components: Sequence[Sequence[Tuple[str, int, float]]],
    component_lookup: Dict[Tuple[str, int], int],
    component_trust: np.ndarray,
    n_components: int,
) -> np.ndarray:
    matrix = np.full((len(T_H), n_components), np.nan, dtype=float)
    for device, path in enumerate(path_components):
        for layer, component, _weight in path:
            column = component_lookup[(layer, component)]
            matrix[device, column] = 1.0 - abs(
                float(T_H[device]) - float(component_trust[column])
            )
    return matrix


def _device_infra_correlation(
    path_components: Sequence[Sequence[Tuple[str, int, float]]],
    component_lookup: Dict[Tuple[str, int], int],
    n_devices: int,
    n_components: int,
    params: ModelParams,
    rng: np.random.RandomState,
    n_steps: int,
) -> np.ndarray:
    """Expected T_H/T_V correlation on bound device-component pairs.

    The formal model makes the two dimensions independent by construction, so
    the expected correlation is zero.  This function draws a finite sample of
    independent innovations and computes the sample correlation, which shows
    the expected scatter around zero rather than a deterministic blank matrix.
    Unbound pairs are structurally absent (NaN).
    """
    h_noise = rng.normal(0.0, params.noise_h, size=(n_steps, n_devices))
    c_noise = rng.normal(0.0, params.noise_v, size=(n_steps, n_components))

    h_std = h_noise.std(axis=0)
    h_std[h_std < 1e-12] = 1.0
    h_z = (h_noise - h_noise.mean(axis=0, keepdims=True)) / h_std

    c_std = c_noise.std(axis=0)
    c_std[c_std < 1e-12] = 1.0
    c_z = (c_noise - c_noise.mean(axis=0, keepdims=True)) / c_std

    correlation = np.full((n_devices, n_components), np.nan, dtype=float)
    for device, path in enumerate(path_components):
        for layer, component, _weight in path:
            column = component_lookup[(layer, component)]
            correlation[device, column] = float(
                np.mean(h_z[:, device] * c_z[:, column])
            )
    return correlation


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------
def _group_bounds(
    device_classes: Sequence[str],
    path_infra_class: Sequence[str],
) -> List[Tuple[int, int, str, str]]:
    bounds: List[Tuple[int, int, str, str]] = []
    start = 0
    n_devices = len(device_classes)
    while start < n_devices:
        cls = device_classes[start]
        infra = path_infra_class[start]
        end = start + 1
        while (
            end < n_devices
            and device_classes[end] == cls
            and path_infra_class[end] == infra
        ):
            end += 1
        bounds.append((start, end, cls, infra))
        start = end
    return bounds


def _reorder_population(population: ModelPopulation) -> ModelPopulation:
    n_devices = population.n_devices
    n_components = population.n_components

    class_order = np.array(
        [DEVICE_CLASS_ORDER[value] for value in population.device_classes], dtype=int
    )
    infra_order = np.array(
        [INFRA_CLASS_ORDER[value] for value in population.path_infra_class], dtype=int
    )
    service_names = list(
        SCENARIO_PROFILES[population.scenario]["service_classes"].keys()
    )
    service_order = np.array(
        [service_names.index(value) for value in population.service_classes], dtype=int
    )
    zone_order = np.array(population.zones, dtype=int)

    device_order = np.lexsort((zone_order, service_order, infra_order, class_order))
    component_order = sorted(
        range(n_components),
        key=lambda c: (
            0 if population.component_states[c] == "healthy" else 1,
            LAYER_ORDER[population.component_layers[c]],
            population.component_indices[c],
        ),
    )

    reordered = ModelPopulation(
        scenario=population.scenario,
        n_devices=n_devices,
        n_components=n_components,
        device_classes=[population.device_classes[i] for i in device_order],
        service_classes=[population.service_classes[i] for i in device_order],
        zones=[population.zones[i] for i in device_order],
        features=population.features[device_order],
        path_components=[population.path_components[i] for i in device_order],
        path_infra_class=[population.path_infra_class[i] for i in device_order],
        T_H=population.T_H[device_order],
        T_V=population.T_V[device_order],
        T_J=population.T_J[device_order],
        component_layers=[population.component_layers[i] for i in component_order],
        component_indices=[population.component_indices[i] for i in component_order],
        component_states=[population.component_states[i] for i in component_order],
        component_trust=population.component_trust[component_order],
        group_bounds=[],
        ordered_components=[
            (population.component_layers[i], population.component_indices[i])
            for i in component_order
        ],
        h_series=population.h_series[:, device_order],
        v_series=population.v_series[:, device_order],
        j_series=population.j_series[:, device_order],
        component_series=population.component_series[:, component_order],
        h_residual=population.h_residual[:, device_order],
        v_residual=population.v_residual[:, device_order],
        component_residual=population.component_residual[:, component_order],
        exposure=population.exposure[np.ix_(device_order, component_order)],
        bound_similarity=population.bound_similarity[
            np.ix_(device_order, component_order)
        ],
        device_infra_correlation=population.device_infra_correlation[
            np.ix_(device_order, component_order)
        ],
    )
    reordered.group_bounds = _group_bounds(
        reordered.device_classes, reordered.path_infra_class
    )
    return reordered


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------
def build_model_population(
    scenario: str,
    n_devices: int = 1000,
    n_components: int = 20,
    params: Optional[ModelParams] = None,
    seed: int = 20261112,
    n_steps: int = 100,
) -> ModelPopulation:
    if scenario not in SCENARIO_PROFILES:
        raise ValueError(f"Unsupported scenario {scenario!r}")
    if n_devices < 1:
        raise ValueError("n_devices must be positive")
    if n_components < 4:
        raise ValueError("n_components must be at least 4")

    params = params or ModelParams()
    rng = np.random.RandomState(seed)

    device_classes, service_classes, zones = _assign_classes(
        scenario, n_devices, params, rng
    )
    features = _generate_features(device_classes, params, rng)

    (
        component_layers,
        component_indices,
        component_states,
        component_trust,
        component_lookup,
    ) = _build_components(scenario, n_components, params, rng)

    counts = _component_layer_counts(n_components)
    path_components = _build_paths(service_classes, zones, counts)

    T_H = _crf_posterior(features, device_classes, service_classes, params)
    T_V = _service_vertical_trust(path_components, component_lookup, component_trust)
    T_J = params.beta * T_H + (1.0 - params.beta) * T_V
    path_infra_class = _path_infra_class(
        path_components, component_states, component_lookup
    )

    failure_steps = _failure_steps(
        scenario, component_layers, component_indices, component_states
    )

    h_series, h_residual = _build_horizontal_series(
        T_H, device_classes, params, rng, n_steps
    )
    v_series, v_residual = _build_vertical_series(
        T_V,
        path_components,
        component_lookup,
        component_states,
        failure_steps,
        params,
        rng,
        n_steps,
    )
    j_series = params.beta * h_series + (1.0 - params.beta) * v_series
    component_series, component_residual = _build_component_series(
        component_trust, failure_steps, params, rng, n_steps
    )

    exposure = _exposure_matrix(path_components, component_lookup, n_components)
    bound_similarity = _bound_trust_similarity(
        T_H, path_components, component_lookup, component_trust, n_components
    )
    device_infra_correlation = _device_infra_correlation(
        path_components,
        component_lookup,
        n_devices,
        n_components,
        params,
        rng,
        n_steps,
    )

    population = ModelPopulation(
        scenario=scenario,
        n_devices=n_devices,
        n_components=n_components,
        device_classes=device_classes,
        service_classes=service_classes,
        zones=zones,
        features=features,
        path_components=path_components,
        path_infra_class=path_infra_class,
        T_H=T_H,
        T_V=T_V,
        T_J=T_J,
        component_layers=component_layers,
        component_indices=component_indices,
        component_states=component_states,
        component_trust=component_trust,
        group_bounds=[],
        ordered_components=[],
        h_series=h_series,
        v_series=v_series,
        j_series=j_series,
        component_series=component_series,
        h_residual=h_residual,
        v_residual=v_residual,
        component_residual=component_residual,
        exposure=exposure,
        bound_similarity=bound_similarity,
        device_infra_correlation=device_infra_correlation,
    )
    return _reorder_population(population)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _add_group_strips(ax, group_bounds: Sequence[Tuple[int, int, str, str]], n_devices: int) -> None:
    strip_width = 0.012
    strip_gap = 0.005
    device_offset = 2 * strip_width + 2 * strip_gap
    infra_offset = strip_width + strip_gap

    for start, end, device_type, infra_type in group_bounds:
        fraction = (end - start) / n_devices
        x_start = start / n_devices
        y_start = 1.0 - end / n_devices
        strips = (
            ((-device_offset, y_start), strip_width, fraction, DEVICE_COLORS[device_type]),
            ((-infra_offset, y_start), strip_width, fraction, INFRA_COLORS[infra_type]),
            ((x_start, -device_offset), fraction, strip_width, DEVICE_COLORS[device_type]),
            ((x_start, -infra_offset), fraction, strip_width, INFRA_COLORS[infra_type]),
        )
        for (x, y), width, height, color in strips:
            ax.add_patch(
                Rectangle(
                    (x, y),
                    width,
                    height,
                    transform=ax.transAxes,
                    facecolor=color,
                    edgecolor="none",
                    clip_on=False,
                    zorder=5,
                )
            )


def _add_strip_legend(fig) -> None:
    handles = [
        Patch(facecolor=DEVICE_COLORS["normal"], label="Normal device"),
        Patch(facecolor=DEVICE_COLORS["malfunctioning"], label="Malfunctioning device"),
        Patch(facecolor=DEVICE_COLORS["adversary"], label="Adversary device"),
        Patch(facecolor=INFRA_COLORS["normal"], label="Normal infrastructure"),
        Patch(facecolor=INFRA_COLORS["failed"], label="Degraded/failed infrastructure"),
    ]
    fig.legend(
        handles=handles,
        title="Strip colors",
        loc="upper left",
        bbox_to_anchor=(0.015, 0.5),
        frameon=False,
        fontsize=9,
        title_fontsize=10,
        handlelength=1.2,
        handleheight=1.0,
        labelspacing=0.8,
    )


def _new_square_figure(
    matrix: np.ndarray,
    title: str,
    colorbar_label: str,
    cmap: str,
    vmin: float,
    vmax: float,
    group_bounds: Sequence[Tuple[int, int, str, str]],
    n_devices: int,
    figure_size: Tuple[float, float] = (14, 12),
    layout: Optional[Dict[str, float]] = None,
):
    layout = layout or LAYOUT_DEVICE_TO_DEVICE
    figure = plt.figure(figsize=figure_size)
    ax = figure.add_axes(
        (layout["left"], layout["bottom"], layout["width"], layout["height"])
    )
    image = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
    )
    cbar_ax = figure.add_axes(
        (
            layout["left"] + layout["width"] + 0.02,
            layout["bottom"],
            0.015,
            layout["height"],
        )
    )
    cbar = figure.colorbar(image, cax=cbar_ax)
    cbar.set_label(colorbar_label, fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    for _start, end, _device_type, _infra_type in group_bounds[:-1]:
        ax.axhline(end - 0.5, color="black", linewidth=1.2)
        ax.axvline(end - 0.5, color="black", linewidth=1.2)

    tick_step = max(1, n_devices // 15)
    ticks = list(range(0, n_devices, tick_step))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(i) for i in ticks], rotation=90, fontsize=7)
    ax.set_yticklabels([str(i) for i in ticks], fontsize=7)
    ax.tick_params(axis="x", pad=18)
    ax.tick_params(axis="y", pad=18)

    _add_group_strips(ax, group_bounds, n_devices)
    _add_strip_legend(figure)

    ax.set_xlabel("Device Index (grouped by device type + path state)", fontsize=12)
    ax.set_ylabel("Device Index (grouped by device type + path state)", fontsize=12)
    ax.xaxis.set_label_coords(0.5, -0.18)
    ax.yaxis.set_label_coords(-0.22, 0.5)

    figure.suptitle(title, fontsize=13, fontweight="bold")
    return figure, ax, cbar


def _style_infra_axes(
    ax,
    n_devices: int,
    ordered_components: Sequence[Tuple[str, int]],
    group_bounds: Sequence[Tuple[int, int, str, str]],
) -> None:
    n_components = len(ordered_components)

    for _start, end, _device_type, _infra_type in group_bounds[:-1]:
        ax.axhline(end - 0.5, color="black", linewidth=1.2)

    layer_counts: Dict[str, int] = {}
    for layer, _index in ordered_components:
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
    boundary = 0
    for layer in ("radio", "mec", "wan", "cloud"):
        boundary += layer_counts.get(layer, 0)
        if boundary < n_components:
            ax.axvline(boundary - 0.5, color="black", linewidth=1.2)

    comp_tick_step = max(1, n_components // 10)
    comp_ticks = list(range(0, n_components, comp_tick_step))
    ax.set_xticks(comp_ticks)
    ax.set_xticklabels(
        [f"{ordered_components[i][0][:3]}{ordered_components[i][1]}" for i in comp_ticks],
        rotation=90,
        fontsize=7,
    )

    dev_tick_step = max(1, n_devices // 15)
    dev_ticks = list(range(0, n_devices, dev_tick_step))
    ax.set_yticks(dev_ticks)
    ax.set_yticklabels([str(i) for i in dev_ticks], fontsize=7)
    ax.tick_params(axis="x", pad=18)
    ax.tick_params(axis="y", pad=18)


def _new_infra_figure(
    matrix: np.ndarray,
    title: str,
    colorbar_label: str,
    cmap: str,
    vmin: float,
    vmax: float,
    ordered_components: Sequence[Tuple[str, int]],
    component_states: Sequence[str],
    group_bounds: Sequence[Tuple[int, int, str, str]],
    n_devices: int,
    figure_size: Tuple[float, float] = (14, 30),
    layout: Optional[Dict[str, float]] = None,
):
    layout = layout or LAYOUT_DEVICE_TO_INFRA
    figure = plt.figure(figsize=figure_size)
    ax = figure.add_axes(
        (layout["left"], layout["bottom"], layout["width"], layout["height"])
    )
    image = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
    )
    cbar_ax = figure.add_axes(
        (
            layout["left"] + layout["width"] + 0.02,
            layout["bottom"],
            0.015,
            layout["height"],
        )
    )
    cbar = figure.colorbar(image, cax=cbar_ax)
    cbar.set_label(colorbar_label, fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    _style_infra_axes(ax, n_devices, ordered_components, group_bounds)

    n_healthy = 0
    for state in component_states:
        if state == "healthy":
            n_healthy += 1
        else:
            break
    if 0 < n_healthy < len(component_states):
        ax.axvline(n_healthy - 0.5, color="black", linewidth=1.8, linestyle="--")

    _add_group_strips(ax, group_bounds, n_devices)
    _add_strip_legend(figure)

    ax.set_xlabel(
        "Infrastructure component (layer + index; cloud = Cloud_Runtime, not TMS)",
        fontsize=12,
    )
    ax.set_ylabel("Device Index (grouped by device type + path state)", fontsize=12)
    ax.xaxis.set_label_coords(0.5, -0.18)
    ax.yaxis.set_label_coords(-0.22, 0.5)

    figure.suptitle(title, fontsize=13, fontweight="bold")
    return figure, ax, cbar


def _save(figure, save_path) -> None:
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[OSError] = None
    for attempt in range(5):
        try:
            figure.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
            print(f"Saved ideal diagram to {output_path}")
            plt.close(figure)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.3 * (attempt + 1))
    if last_error is not None:
        raise last_error
    plt.close(figure)


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------
def plot_trust_correlation_ideal(
    trust_evolution: np.ndarray,
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    n_devices: int,
    title_suffix: str = "(All Devices)",
    quantity_label: str = "T_H",
) -> None:
    corr = np.corrcoef(trust_evolution.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
    if corr.ndim == 0:
        corr = np.ones((1, 1))

    title = (
        f"Trust Correlation {title_suffix} - {quantity_label}\n"
        "Formal-model expectation: block structure by class/path; "
        "cross-block values reflect class separation, not causal anticorrelation"
    )
    figure, _ax, _cbar = _new_square_figure(
        corr,
        title,
        "Correlation (-1 = anti-correlated, +1 = correlated)",
        "RdBu_r",
        -1.0,
        1.0,
        group_bounds,
        n_devices,
    )
    _save(figure, save_path)


def _scalar_similarity(values: np.ndarray) -> np.ndarray:
    """Similarity for a scalar trust score: 1 - |T_i - T_j|."""
    return 1.0 - np.abs(values[:, None] - values[None, :])


def plot_trust_correlation_block_constant_ideal(
    trust_evolution: np.ndarray,
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    n_devices: int,
    quantity_label: str = "T_J",
) -> None:
    """Plot a block-constant ideal correlation matrix.

    This is the version that matches the expectation "all devices in the same
    state combination have the same correlation".  Each group is represented
    by one mean trajectory, and the device-level matrix is expanded from the
    group-level correlations.  Within-block entries are therefore all 1.

    It is an idealization, not the per-device posterior output.  The full
    pairwise matrix is the model's finite-sample realization; this file shows
    the block-constant limit.
    """
    representatives = []
    for start, end, _device_type, _infra_type in group_bounds:
        representatives.append(trust_evolution[:, start:end].mean(axis=1))
    rep_matrix = np.asarray(representatives, dtype=float).T
    group_corr = np.corrcoef(rep_matrix.T)
    group_corr = np.nan_to_num(group_corr, nan=0.0, posinf=1.0, neginf=-1.0)
    if group_corr.ndim == 0:
        group_corr = np.ones((1, 1))

    group_index = np.zeros(n_devices, dtype=int)
    for group_pos, (start, end, _device_type, _infra_type) in enumerate(
        group_bounds
    ):
        group_index[start:end] = group_pos

    matrix = group_corr[np.ix_(group_index, group_index)]

    title = (
        f"Block-Constant Trust Correlation {quantity_label}\n"
        "One trajectory per state combination; within-block entries are 1. "
        "Idealization, not per-device output."
    )
    figure, _ax, _cbar = _new_square_figure(
        matrix,
        title,
        "Correlation (-1 = anti-correlated, +1 = correlated)",
        "RdBu_r",
        -1.0,
        1.0,
        group_bounds,
        n_devices,
    )
    _save(figure, save_path)


def plot_trust_correlation_block_mean_ideal(
    trust_evolution: np.ndarray,
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    quantity_label: str = "T_J",
) -> None:
    """Plot the block-mean trust correlation.

    The full pairwise matrix is textured because each device has its own
    trajectory/noise.  This view collapses each (device-class, path-class)
    block to one number, which is the solid-color segment view.  It is a
    summary of the pairwise matrix, not a separate model.
    """
    corr = np.corrcoef(trust_evolution.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
    if corr.ndim == 0:
        corr = np.ones((1, 1))

    n_groups = len(group_bounds)
    block = np.zeros((n_groups, n_groups), dtype=float)
    for i, (start_i, end_i, _device_i, _infra_i) in enumerate(group_bounds):
        for j, (start_j, end_j, _device_j, _infra_j) in enumerate(group_bounds):
            sub = corr[start_i:end_i, start_j:end_j]
            if i == j:
                size = end_i - start_i
                if size > 1:
                    off = ~np.eye(size, dtype=bool)
                    block[i, j] = float(sub[off].mean()) if off.any() else 1.0
                else:
                    block[i, j] = 1.0
            else:
                block[i, j] = float(sub.mean())

    labels = []
    for _start, _end, device_type, infra_type in group_bounds:
        device_short = {"normal": "N", "malfunctioning": "M", "adversary": "A"}[
            device_type
        ]
        infra_short = {"normal": "N", "failed": "F"}[infra_type]
        labels.append(f"{device_short}-dev\n{infra_short}-inf")

    figure, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(
        block,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    cbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Mean {quantity_label} correlation", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks(range(n_groups))
    ax.set_yticks(range(n_groups))
    ax.set_xticklabels(labels, fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(labels, fontsize=8)

    for i in range(n_groups):
        for j in range(n_groups):
            value = block[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.55 else "black",
            )

    for i in range(1, n_groups):
        ax.axhline(i - 0.5, color="black", linewidth=0.8)
        ax.axvline(i - 0.5, color="black", linewidth=0.8)

    ax.set_xlabel("Device group (device class + path class)", fontsize=10)
    ax.set_ylabel("Device group (device class + path class)", fontsize=10)
    ax.set_title(
        f"Block-Mean Trust Correlation - {quantity_label}\n"
        "Each cell is the mean pairwise correlation of that segment; "
        "solid block view",
        fontsize=11,
        fontweight="bold",
    )

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved ideal diagram to {output_path}")
    plt.close(figure)


def plot_device_to_device_similarity_ideal(
    features: np.ndarray,
    T_H: np.ndarray,
    T_V: np.ndarray,
    T_J: np.ndarray,
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    n_devices: int,
    basis: str = "behaviour",
    sigma: float = 0.35,
    title_suffix: str = "(All Devices)",
) -> None:
    """Plot a device-to-device similarity matrix.

    ``basis`` selects the quantity:

    * ``behaviour``: Gaussian RBF over behavioural CRF evidence (default).
    * ``T_H``: horizontal behavioural trust similarity, 1 - |T_H(i) - T_H(j)|.
    * ``T_V``: vertical service-trust similarity, 1 - |T_V(i) - T_V(j)|.
    * ``T_J``: fused operational-trust similarity, 1 - |T_J(i) - T_J(j)|.

    The formal model does not define a single scalar "trust similarity"; the
    dimensions are separate.  ``behaviour`` is the horizontal-evidence
    diagnostic, while ``T_J`` is the fused operational score.  They answer
    different questions and should not be substituted for one another.
    """
    if basis == "behaviour":
        matrix = _behavioural_similarity(features, sigma)
        colorbar_label = "Behavioural similarity (0 = dissimilar, 1 = identical evidence)"
        title_basis = (
            "Formal-model basis: CRF behavioural evidence; "
            "similarity = exp(-||x_i - x_j||^2 / 2 sigma^2)\n"
            "This is NOT final trust similarity; it is independent of infrastructure path."
        )
    elif basis in ("T_H", "T_V", "T_J"):
        values = {"T_H": T_H, "T_V": T_V, "T_J": T_J}[basis]
        matrix = _scalar_similarity(values)
        label = {
            "T_H": "Horizontal behavioural trust",
            "T_V": "Vertical service trust",
            "T_J": "Fused operational trust",
        }[basis]
        colorbar_label = f"{label} similarity (1 - |T_i - T_j|)"
        title_basis = (
            f"Formal-model basis: {basis} scalar trust; "
            "similarity = 1 - |T_i - T_j|\n"
            "The dimensions are separate; compare with the behavioural-evidence panel."
        )
    else:
        raise ValueError(f"Unknown similarity basis {basis!r}")

    title = f"Device-to-Device Similarity {title_suffix} - {basis}\n{title_basis}"
    figure, _ax, _cbar = _new_square_figure(
        matrix,
        title,
        colorbar_label,
        "RdBu_r",
        0.0,
        1.0,
        group_bounds,
        n_devices,
    )
    _save(figure, save_path)


def plot_device_to_infra_exposure_ideal(
    exposure: np.ndarray,
    ordered_components: Sequence[Tuple[str, int]],
    component_states: Sequence[str],
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    n_devices: int,
    title_suffix: str = "(All Devices)",
) -> None:
    title = (
        f"Device-to-Infrastructure Service Binding {title_suffix}\n"
        "Formal-model quantity: realized G_V(s,r) dependency, not trust similarity"
    )
    figure, _ax, _cbar = _new_infra_figure(
        exposure,
        title,
        "Binding weight (0 = not on path, 1 = required dependency)",
        "Blues",
        0.0,
        1.0,
        ordered_components,
        component_states,
        group_bounds,
        n_devices,
    )
    _save(figure, save_path)


def plot_device_to_infra_similarity_ideal(
    similarity: np.ndarray,
    ordered_components: Sequence[Tuple[str, int]],
    component_states: Sequence[str],
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    n_devices: int,
    title_suffix: str = "(Selected Devices)",
) -> None:
    masked = np.ma.masked_invalid(similarity)
    title = (
        f"Device-to-Infrastructure Trust-Level Comparison {title_suffix}\n"
        "Bound pairs only; NOT a formal model quantity (T_H and T_V differ)"
    )
    figure, _ax, _cbar = _new_infra_figure(
        masked,
        title,
        "Bound-pair trust-level comparison\n(heuristic: 1 - |T_H - T_V|)",
        "RdBu_r",
        0.0,
        1.0,
        ordered_components,
        component_states,
        group_bounds,
        n_devices,
    )
    _save(figure, save_path)


def plot_device_to_infra_correlation_ideal(
    correlation: np.ndarray,
    ordered_components: Sequence[Tuple[str, int]],
    component_states: Sequence[str],
    group_bounds: Sequence[Tuple[int, int, str, str]],
    save_path,
    n_devices: int,
    title_suffix: str = "(All Devices)",
) -> None:
    masked = np.ma.masked_invalid(correlation)
    bound = ~np.isnan(correlation)
    mean_abs = float(np.mean(np.abs(correlation[bound]))) if bound.any() else 0.0
    title = (
        f"Device-to-Infrastructure Trust Correlation {title_suffix}\n"
        "Formal-model expectation: ~0 on bound pairs (dimension separation); "
        f"mean |r| = {mean_abs:.4f}"
    )
    figure, _ax, _cbar = _new_infra_figure(
        masked,
        title,
        "Correlation between T_H(d,t) and T_V(c,t)\n(expected ~ 0)",
        "RdBu_r",
        -1.0,
        1.0,
        ordered_components,
        component_states,
        group_bounds,
        n_devices,
    )
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def _print_summary(population: ModelPopulation) -> None:
    print(f"\n[{population.scenario}]")
    print(
        f"  devices={population.n_devices}, components={population.n_components}, "
        f"beta={ModelParams().beta:.4f}"
    )
    print("  Class/path means:")
    for cls in sorted(set(population.device_classes), key=lambda c: DEVICE_CLASS_ORDER[c]):
        idx = [i for i, value in enumerate(population.device_classes) if value == cls]
        print(
            f"    {cls:15s} n={len(idx):4d}  "
            f"T_H={population.T_H[idx].mean():.3f}  "
            f"T_V={population.T_V[idx].mean():.3f}  "
            f"T_J={population.T_J[idx].mean():.3f}"
        )
    for infra in ("normal", "failed"):
        idx = [
            i
            for i, value in enumerate(population.path_infra_class)
            if value == infra
        ]
        if idx:
            print(
                f"    path={infra:8s} n={len(idx):4d}  "
                f"T_V={population.T_V[idx].mean():.3f}"
            )
    bound = ~np.isnan(population.device_infra_correlation)
    if bound.any():
        print(
            f"  Bound device-component pairs: {int(bound.sum())}; "
            f"mean |corr(T_H,T_V)| = "
            f"{float(np.mean(np.abs(population.device_infra_correlation[bound]))):.4f}"
        )
    else:
        print("  No bound device-component pairs.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    global OUTPUT_DPI

    parser = argparse.ArgumentParser(
        description=(
            "Generate model-derived ideal reference heatmaps for Manuscript #3. "
            "The outputs are formal-model expectations, not simulation results."
        )
    )
    parser.add_argument(
        "--version",
        default=None,
        help=(
            "Optional version tag. If supplied, outputs go to "
            "docs/images/<version>/<scenario>/heatmap/. If omitted, outputs go "
            "to docs/images/<scenario>/heatmap/ (the current unversioned tree)."
        ),
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override the docs/images root (default: <repo>/docs/images).",
    )
    parser.add_argument("--n-devices", type=int, default=1000)
    parser.add_argument("--n-components", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIO_PROFILES.keys()),
        choices=list(SCENARIO_PROFILES.keys()),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution (300 for publication, 120-150 for quick inspection).",
    )
    args = parser.parse_args()
    OUTPUT_DPI = int(args.dpi)

    root = (
        Path(args.output_root)
        if args.output_root
        else Path(__file__).resolve().parent.parent / "docs" / "images"
    )
    base = root / args.version if args.version else root

    params = ModelParams()
    quantity_names = {"H": "T_H", "V": "T_V", "J": "T_J"}

    for scenario in args.scenarios:
        population = build_model_population(
            scenario=scenario,
            n_devices=args.n_devices,
            n_components=args.n_components,
            params=params,
            seed=args.seed,
            n_steps=args.n_steps,
        )
        _print_summary(population)

        scenario_dir = base / scenario / "heatmap"
        primary = SCENARIO_PROFILES[scenario]["primary_quantity"]
        quantity_label = quantity_names[primary]
        trust_evolution = {
            "H": population.h_series,
            "V": population.v_series,
            "J": population.j_series,
        }[primary]

        # Selected subset: evenly spaced devices, preserving the presentation order.
        n_selected = min(200, population.n_devices)
        selected = np.linspace(0, population.n_devices - 1, n_selected).astype(int)
        selected_classes = [population.device_classes[i] for i in selected]
        selected_infra = [population.path_infra_class[i] for i in selected]
        selected_bounds = _group_bounds(selected_classes, selected_infra)

        # 1-2. Trust correlation (selected and all)
        plot_trust_correlation_ideal(
            trust_evolution[:, selected],
            selected_bounds,
            scenario_dir / "trust_correlation_ideal.png",
            n_selected,
            title_suffix="(Selected Devices)",
            quantity_label=quantity_label,
        )
        plot_trust_correlation_ideal(
            trust_evolution,
            population.group_bounds,
            scenario_dir / "trust_correlation_all_devices_ideal.png",
            population.n_devices,
            title_suffix="(All Devices)",
            quantity_label=quantity_label,
        )
        plot_trust_correlation_block_mean_ideal(
            trust_evolution,
            population.group_bounds,
            scenario_dir / "trust_correlation_block_mean_ideal.png",
            quantity_label=quantity_label,
        )
        plot_trust_correlation_block_constant_ideal(
            trust_evolution,
            population.group_bounds,
            scenario_dir / "trust_correlation_block_constant_ideal.png",
            population.n_devices,
            quantity_label=quantity_label,
        )

        # 3. Device-to-device similarity.  The historical filename is retained
        # for the behavioural-evidence matrix; the three scalar-trust variants
        # are added explicitly so the dimensions are not conflated.
        for basis, filename in (
            ("behaviour", "device_to_device_trust_similarity_all_devices_ideal.png"),
            (
                "T_H",
                "device_to_device_horizontal_trust_similarity_all_devices_ideal.png",
            ),
            (
                "T_V",
                "device_to_device_vertical_trust_similarity_all_devices_ideal.png",
            ),
            (
                "T_J",
                "device_to_device_joint_trust_similarity_all_devices_ideal.png",
            ),
        ):
            plot_device_to_device_similarity_ideal(
                population.features,
                population.T_H,
                population.T_V,
                population.T_J,
                population.group_bounds,
                scenario_dir / filename,
                population.n_devices,
                basis=basis,
                sigma=params.similarity_sigma,
                title_suffix="(All Devices)",
            )

        # 4-5. Device-to-infrastructure trust-level comparison (bound pairs only)
        plot_device_to_infra_similarity_ideal(
            population.bound_similarity[selected],
            population.ordered_components,
            population.component_states,
            selected_bounds,
            scenario_dir
            / "device_to_infrastructure_trust_similarity_selected_ideal.png",
            n_selected,
            title_suffix="(Selected Devices)",
        )
        plot_device_to_infra_similarity_ideal(
            population.bound_similarity,
            population.ordered_components,
            population.component_states,
            population.group_bounds,
            scenario_dir
            / "device_to_infrastructure_trust_similarity_all_devices_ideal.png",
            population.n_devices,
            title_suffix="(All Devices)",
        )

        # 6-7. Device-to-infrastructure correlation (expected near zero)
        plot_device_to_infra_correlation_ideal(
            population.device_infra_correlation[selected],
            population.ordered_components,
            population.component_states,
            selected_bounds,
            scenario_dir
            / "device_to_infrastructure_trust_correlation_selected_ideal.png",
            n_selected,
            title_suffix="(Selected Devices)",
        )
        plot_device_to_infra_correlation_ideal(
            population.device_infra_correlation,
            population.ordered_components,
            population.component_states,
            population.group_bounds,
            scenario_dir
            / "device_to_infrastructure_trust_correlation_all_devices_ideal.png",
            population.n_devices,
            title_suffix="(All Devices)",
        )

        # 8. New: formal path-exposure matrix
        plot_device_to_infra_exposure_ideal(
            population.exposure,
            population.ordered_components,
            population.component_states,
            population.group_bounds,
            scenario_dir / "device_to_infrastructure_exposure_all_devices_ideal.png",
            population.n_devices,
            title_suffix="(All Devices)",
        )

    print("\nAll model-derived ideal diagrams generated successfully.")


if __name__ == "__main__":
    main()