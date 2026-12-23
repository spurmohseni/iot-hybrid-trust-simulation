"""Generate publication figures from the real results of the last experiment.

The default experiment is ``05.08.18`` (the current runner tag).  The script
loads the actual per-seed outputs, reconstructs the service-path/component
tables, and produces the same non-symmetric, component-resolved views used in
the manuscript specification.

Supported scenarios
===================
S3_JointTrust (primary)
    Uses ``analysis_seed-11.json``, ``infrastructure_data_seed-11.json`` and the
    horizontal/vertical/joint trust evolution CSVs.  This is the only scenario
    in the 05.08.18 run with full per-device T_H/T_V/T_J and component data.

S2_VerticalOnly
    Uses ``analysis_seed-1.json`` and the radio/MEC/WAN/cloud/device trust
    evolution CSVs.  T_H is not available in this scenario; the figure reports
    T_V only and says so explicitly.

S1_HorizontalOnly
    Behaviour-only; no infrastructure path data.  Produces a two-panel summary
    of T_H by device class and the mean trajectory.

S4_Adversarial
    No service-path data in the 05.08.18 output.  Produces a two-panel summary
    of trust by class and detection metrics.

Outputs
=======
docs/images/<scenario>/results/fig2_result_infrastructure_exposure_and_component_effects.png
docs/images/<scenario>/results/fig3_result_path_signature_trust_composition.png
docs/images/S1_HorizontalOnly/results/fig3_result_behaviour_summary.png
docs/images/S4_Adversarial/results/fig3_result_behaviour_detection_summary.png

Usage
=====
    python visualization/generate_result_figures.py
    python visualization/generate_result_figures.py --version 05.08.18 --scenarios S3_JointTrust
    python visualization/generate_result_figures.py --seed 11 --dpi 200
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

try:
    from visualization.generate_reference_diagrams import (
        DEVICE_COLORS,
        INFRA_COLORS,
        ModelParams,
        SCENARIO_PROFILES,
    )
except ImportError:
    from generate_reference_diagrams import (  # type: ignore
        DEVICE_COLORS,
        INFRA_COLORS,
        ModelParams,
        SCENARIO_PROFILES,
    )

try:
    from visualization.generate_hierarchical_trust_views import _group_label
except ImportError:
    from generate_hierarchical_trust_views import _group_label  # type: ignore


LAYERS = ("radio", "mec", "wan", "cloud")
LAYER_LABELS = {"radio": "Radio", "mec": "MEC", "wan": "WAN", "cloud": "Cloud"}
LAYER_ORDER = {"radio": 0, "mec": 1, "wan": 2, "cloud": 3}
DEVICE_CLASS_ORDER = {"normal": 0, "malfunctioning": 1, "adversary": 2}
INFRA_CLASS_ORDER = {"normal": 0, "failed": 1}
OUTPUT_DPI = 300


@dataclass
class RealPopulation:
    scenario: str
    seed: int
    n_devices: int
    n_components: int
    device_classes: List[str]
    path_infra_class: List[str]
    path_components: List[List[Tuple[str, int, float]]]
    component_layers: List[str]
    component_indices: List[int]
    component_states: List[str]
    component_trust: np.ndarray
    ordered_components: List[Tuple[str, int]]
    T_H: np.ndarray
    T_V: np.ndarray
    T_J: np.ndarray
    group_bounds: List[Tuple[int, int, str, str]]
    healthy_utility: float
    source_files: List[str]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _component_lookup(population: RealPopulation) -> Dict[Tuple[str, int], int]:
    return {
        (layer, index): position
        for position, (layer, index) in enumerate(population.ordered_components)
    }


def _safe_nanmean(values: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def _parse_failure_id(layer: str, component_id: str) -> Tuple[str, int]:
    layer_key = layer.lower()
    if layer_key not in LAYER_ORDER:
        raise ValueError(f"Unknown layer {layer!r}")
    index = int(str(component_id).split("-")[-1]) - 1
    return layer_key, index


def _failed_components(analysis: Dict) -> set:
    failed = set()
    for event in analysis.get("failure_events", []):
        failed.add(_parse_failure_id(event["layer"], event["id"]))
    return failed


def _component_trust_arrays(
    scenario: str,
    base: Path,
    seed: int,
    analysis: Dict,
) -> Tuple[List[str], List[int], List[str], np.ndarray, List[Tuple[str, int]]]:
    """Load component trust and states for S2/S3."""
    lookup_trust: Dict[str, List[float]] = {}
    counts: Dict[str, int] = {}

    if scenario == "S3_JointTrust":
        infra = json.loads((base / f"infrastructure_data_seed-{seed}.json").read_text())
        lookup_trust["radio"] = [x["trust_level"] for x in infra["radio_nodes"]]
        lookup_trust["mec"] = [x["trust_level"] for x in infra["mec_servers"]]
        lookup_trust["wan"] = [x["trust_level"] for x in infra["wan_nodes"]]
        lookup_trust["cloud"] = [x["trust_level"] for x in infra["cloud_servers"]]
    else:
        for layer in LAYERS:
            csv_path = base / f"{layer}_trust_evolution.csv"
            if csv_path.exists():
                series = pd.read_csv(csv_path).iloc[-1].to_numpy(dtype=float)
                lookup_trust[layer] = series.tolist()

    for layer in LAYERS:
        counts[layer] = len(lookup_trust.get(layer, []))

    layers: List[str] = []
    indices: List[int] = []
    trust: List[float] = []
    ordered: List[Tuple[str, int]] = []
    for layer in LAYERS:
        for index, value in enumerate(lookup_trust.get(layer, [])):
            layers.append(layer)
            indices.append(index)
            trust.append(float(value))
            ordered.append((layer, index))

    failed = _failed_components(analysis)
    states = [
        "failed" if (layer, index) in failed else "healthy"
        for layer, index in zip(layers, indices)
    ]
    return layers, indices, states, np.asarray(trust, dtype=float), ordered


def _device_classes(seed_metrics: Dict, n_devices: int) -> List[str]:
    classes = ["normal"] * n_devices
    for index in seed_metrics.get("malfunctioning_indices", []):
        if 0 <= index < n_devices:
            classes[index] = "malfunctioning"
    for index in seed_metrics.get("adversary_indices", []):
        if 0 <= index < n_devices:
            classes[index] = "adversary"
    return classes


def _finalize(
    scenario: str,
    seed: int,
    n_devices: int,
    device_classes: List[str],
    path_components: List[List[Tuple[str, int, float]]],
    component_layers: List[str],
    component_indices: List[int],
    component_states: List[str],
    component_trust: np.ndarray,
    ordered_components: List[Tuple[str, int]],
    T_H: np.ndarray,
    T_V: np.ndarray,
    T_J: np.ndarray,
    healthy_utility: float,
    source_files: List[str],
) -> RealPopulation:
    lookup = {pair: pos for pos, pair in enumerate(ordered_components)}
    path_infra_class = []
    for path in path_components:
        failed = any(
            component_states[lookup[(layer, index)]] != "healthy"
            for layer, index, _weight in path
        )
        path_infra_class.append("failed" if failed else "normal")

    class_order = np.array([DEVICE_CLASS_ORDER[c] for c in device_classes], dtype=int)
    infra_order = np.array([INFRA_CLASS_ORDER[c] for c in path_infra_class], dtype=int)
    device_order = np.lexsort((np.arange(n_devices), infra_order, class_order))

    component_order = sorted(
        range(len(component_layers)),
        key=lambda pos: (
            0 if component_states[pos] == "healthy" else 1,
            LAYER_ORDER[component_layers[pos]],
            component_indices[pos],
        ),
    )

    reordered = RealPopulation(
        scenario=scenario,
        seed=seed,
        n_devices=n_devices,
        n_components=len(component_layers),
        device_classes=[device_classes[i] for i in device_order],
        path_infra_class=[path_infra_class[i] for i in device_order],
        path_components=[path_components[i] for i in device_order],
        component_layers=[component_layers[i] for i in component_order],
        component_indices=[component_indices[i] for i in component_order],
        component_states=[component_states[i] for i in component_order],
        component_trust=component_trust[component_order],
        ordered_components=[ordered_components[i] for i in component_order],
        T_H=T_H[device_order],
        T_V=T_V[device_order],
        T_J=T_J[device_order],
        group_bounds=[],
        healthy_utility=healthy_utility,
        source_files=source_files,
    )
    reordered.group_bounds = _group_bounds(reordered)
    return reordered


def _group_bounds(population: RealPopulation) -> List[Tuple[int, int, str, str]]:
    bounds = []
    start = 0
    n = population.n_devices
    while start < n:
        cls = population.device_classes[start]
        infra = population.path_infra_class[start]
        end = start + 1
        while (
            end < n
            and population.device_classes[end] == cls
            and population.path_infra_class[end] == infra
        ):
            end += 1
        bounds.append((start, end, cls, infra))
        start = end
    return bounds


def load_s3_population(version: str, seed: int = 11) -> RealPopulation:
    base = Path("results") / "S3_JointTrust" / version
    analysis = json.loads((base / f"analysis_seed-{seed}.json").read_text())
    metrics = json.loads((base / f"seed-{seed}.json").read_text())
    h = pd.read_csv(base / "horizontal_trust_evolution.csv").iloc[-1].to_numpy(dtype=float)
    v = pd.read_csv(base / "vertical_trust_evolution.csv").iloc[-1].to_numpy(dtype=float)
    j = pd.read_csv(base / "joint_trust_evolution.csv").iloc[-1].to_numpy(dtype=float)

    component_layers, component_indices, component_states, component_trust, ordered = (
        _component_trust_arrays("S3_JointTrust", base, seed, analysis)
    )
    lookup = {pair: pos for pos, pair in enumerate(ordered)}

    path_components: List[List[Tuple[str, int, float]]] = []
    for device in range(metrics["metrics"]["num_devices"]):
        path = []
        for layer in LAYERS:
            index = int(analysis["device_paths"][layer][device])
            if index >= 0 and (layer, index) in lookup:
                path.append((layer, index, 1.0))
        path_components.append(path)

    return _finalize(
        scenario="S3_JointTrust",
        seed=seed,
        n_devices=int(metrics["metrics"]["num_devices"]),
        device_classes=_device_classes(metrics, int(metrics["metrics"]["num_devices"])),
        path_components=path_components,
        component_layers=component_layers,
        component_indices=component_indices,
        component_states=component_states,
        component_trust=component_trust,
        ordered_components=ordered,
        T_H=h,
        T_V=v,
        T_J=j,
        healthy_utility=float(np.max(component_trust)) if len(component_trust) else 0.95,
        source_files=[
            str(base / f"analysis_seed-{seed}.json"),
            str(base / f"infrastructure_data_seed-{seed}.json"),
            str(base / "horizontal_trust_evolution.csv"),
            str(base / "vertical_trust_evolution.csv"),
            str(base / "joint_trust_evolution.csv"),
        ],
    )


def load_s2_population(version: str, seed: int = 1) -> RealPopulation:
    base = Path("results") / "S2_VerticalOnly" / version
    analysis = json.loads((base / f"analysis_seed-{seed}.json").read_text())
    metrics = json.loads((base / f"seed-{seed}.json").read_text())
    v = pd.read_csv(base / "device_trust_evolution.csv").iloc[-1].to_numpy(dtype=float)

    component_layers, component_indices, component_states, component_trust, ordered = (
        _component_trust_arrays("S2_VerticalOnly", base, seed, analysis)
    )
    lookup = {pair: pos for pos, pair in enumerate(ordered)}

    path_components: List[List[Tuple[str, int, float]]] = []
    for device in range(int(metrics["metrics"]["num_devices"])):
        path = []
        for layer in LAYERS:
            index = int(analysis["device_paths"][layer][device])
            if index >= 0 and (layer, index) in lookup:
                path.append((layer, index, 1.0))
        path_components.append(path)

    n_devices = int(metrics["metrics"]["num_devices"])
    return _finalize(
        scenario="S2_VerticalOnly",
        seed=seed,
        n_devices=n_devices,
        device_classes=["normal"] * n_devices,
        path_components=path_components,
        component_layers=component_layers,
        component_indices=component_indices,
        component_states=component_states,
        component_trust=component_trust,
        ordered_components=ordered,
        T_H=np.full(n_devices, np.nan, dtype=float),
        T_V=v,
        T_J=v,
        healthy_utility=float(np.max(component_trust)) if len(component_trust) else 0.95,
        source_files=[
            str(base / f"analysis_seed-{seed}.json"),
            str(base / "device_trust_evolution.csv"),
        ],
    )


# ---------------------------------------------------------------------------
# Real-data tables
# ---------------------------------------------------------------------------
def _signature(
    path: Sequence[Tuple[str, int, float]],
    population: RealPopulation,
    lookup: Dict[Tuple[str, int], int],
) -> Tuple[Tuple[str, int], ...]:
    return tuple(
        sorted(
            (layer, index)
            for layer, index, _weight in path
            if population.component_states[lookup[(layer, index)]] != "healthy"
        )
    )


def _signature_label(signature: Sequence[Tuple[str, int]]) -> str:
    if not signature:
        return "Healthy"
    return "+".join(f"{layer[:3].upper()}{index + 1}" for layer, index in signature)


def _path_table(population: RealPopulation) -> List[Dict]:
    lookup = _component_lookup(population)
    beta = ModelParams().beta
    healthy = population.healthy_utility
    by_signature: Dict[Tuple[Tuple[str, int], ...], List[int]] = {}

    for device, path in enumerate(population.path_components):
        signature = _signature(path, population, lookup)
        by_signature.setdefault(signature, []).append(device)

    rows = []
    for signature, indices in by_signature.items():
        idx = np.asarray(indices, dtype=int)
        total_effects = []
        for device in idx:
            if signature:
                total_effects.append(
                    max(0.0, healthy - float(population.T_V[device]))
                )
        total_effect_J = (
            float(np.mean(total_effects) * (1.0 - beta)) if total_effects else 0.0
        )

        single_effects = {}
        for layer, component in signature:
            values = []
            for device in idx:
                path = population.path_components[device]
                restored = [
                    healthy
                    if (item_layer == layer and item_index == component)
                    else float(
                        population.component_trust[
                            lookup[(item_layer, item_index)]
                        ]
                    )
                    for item_layer, item_index, _item_weight in path
                ]
                values.append(
                    max(0.0, float(min(restored)) - float(population.T_V[device]))
                )
            single_effects[(layer, component)] = (
                float(np.mean(values) * (1.0 - beta)) if values else 0.0
            )

        rows.append(
            {
                "signature": signature,
                "label": _signature_label(signature),
                "indices": idx,
                "count": int(len(idx)),
                "T_H": _safe_nanmean(population.T_H[idx]),
                "T_V": _safe_nanmean(population.T_V[idx]),
                "T_J": _safe_nanmean(population.T_J[idx]),
                "total_effect_J": total_effect_J,
                "single_effects": single_effects,
            }
        )

    rows.sort(key=lambda row: (len(row["signature"]), row["T_J"]))
    return rows


def _filter_path_rows(rows: Sequence[Dict], max_rows: int = 8) -> List[Dict]:
    """Keep the largest signatures and aggregate the long tail.

    The real run can produce many small combinations because every device has
    all four layers and the failed components are assigned across the fleet.
    Showing 20+ one-device signatures is not informative; the top signatures
    plus an explicit "Other" row preserve the total and the message.
    """
    rows = [row for row in rows if row["count"] > 0]
    if len(rows) <= max_rows:
        return rows

    ordered = sorted(rows, key=lambda row: row["count"], reverse=True)
    kept = ordered[:max_rows]
    tail = ordered[max_rows:]
    total = sum(row["count"] for row in tail)
    if total == 0:
        return kept

    weighted_T_H = sum(row["T_H"] * row["count"] for row in tail) / total
    weighted_T_V = sum(row["T_V"] * row["count"] for row in tail) / total
    weighted_T_J = sum(row["T_J"] * row["count"] for row in tail) / total
    weighted_effect = (
        sum(row["total_effect_J"] * row["count"] for row in tail) / total
    )
    single: Dict[Tuple[str, int], float] = {}
    for row in tail:
        for key, value in row["single_effects"].items():
            single[key] = single.get(key, 0.0) + value * row["count"]
    single = {key: value / total for key, value in single.items()}

    other = {
        "signature": ("other",),
        "label": f"Other ({len(tail)} signatures)",
        "indices": np.concatenate([row["indices"] for row in tail]),
        "count": int(total),
        "T_H": float(weighted_T_H),
        "T_V": float(weighted_T_V),
        "T_J": float(weighted_T_J),
        "total_effect_J": float(weighted_effect),
        "single_effects": single,
    }
    return kept + [other]


def _component_single_effects(population: RealPopulation) -> np.ndarray:
    lookup = _component_lookup(population)
    beta = ModelParams().beta
    healthy = population.healthy_utility
    effect = np.zeros((population.n_devices, population.n_components), dtype=float)

    for device, path in enumerate(population.path_components):
        observed = float(population.T_V[device])
        for layer, component, _weight in path:
            position = lookup[(layer, component)]
            if population.component_states[position] == "healthy":
                continue
            restored = [
                healthy
                if (item_layer == layer and item_index == component)
                else float(
                    population.component_trust[lookup[(item_layer, item_index)]]
                )
                for item_layer, item_index, _item_weight in path
            ]
            effect[device, position] = max(
                0.0, float(min(restored)) - observed
            )
    return (1.0 - beta) * effect


def _component_effect_matrix(
    population: RealPopulation,
    effect: np.ndarray,
) -> Tuple[np.ndarray, List[str], List[int]]:
    groups = population.group_bounds
    failed_positions = [
        position
        for position, state in enumerate(population.component_states)
        if state != "healthy"
    ]
    if not failed_positions:
        return np.empty((0, len(groups) + 1)), [], []

    lookup = _component_lookup(population)
    exposure = np.zeros((population.n_devices, population.n_components), dtype=bool)
    for device, path in enumerate(population.path_components):
        for layer, component, _weight in path:
            exposure[device, lookup[(layer, component)]] = True

    matrix = np.full((len(failed_positions), len(groups) + 1), np.nan)
    for row, position in enumerate(failed_positions):
        for group_index, (start, end, _device, _infra) in enumerate(groups):
            indices = np.arange(start, end, dtype=int)
            if exposure[indices, position].any():
                matrix[row, group_index] = float(
                    effect[indices, position][exposure[indices, position]].mean()
                )
        if exposure[:, position].any():
            matrix[row, -1] = float(
                effect[:, position][exposure[:, position]].mean()
            )

    labels = [
        f"{population.component_layers[position][:3].upper()}"
        f"{population.component_indices[position] + 1}"
        for position in failed_positions
    ]
    return matrix, labels, failed_positions


# ---------------------------------------------------------------------------
# Figure 2: real exposure + component effects
# ---------------------------------------------------------------------------
def _bezier(ax, start, end, color, width, alpha):
    x0, y0 = start
    x1, y1 = end
    path = MplPath(
        [(x0, y0), ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x1, y1)],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(
        PathPatch(path, facecolor="none", edgecolor=color, linewidth=width, alpha=alpha)
    )


def plot_real_fig2(
    population: RealPopulation,
    save_path: Path,
    context: str = "",
) -> None:
    lookup = _component_lookup(population)
    groups = population.group_bounds
    failed_positions = [
        position
        for position, state in enumerate(population.component_states)
        if state != "healthy"
    ]
    if not failed_positions:
        print(f"  {population.scenario}: no failed components; skipping Figure 2")
        return

    exposure = np.zeros((len(groups), len(failed_positions)), dtype=float)
    for group_index, (start, end, device_type, infra_type) in enumerate(groups):
        indices = np.arange(start, end, dtype=int)
        for row, position in enumerate(failed_positions):
            layer = population.component_layers[position]
            component = population.component_indices[position]
            count = sum(
                1
                for device in indices
                if any(
                    item_layer == layer and item_index == component
                    for item_layer, item_index, _weight in population.path_components[
                        device
                    ]
                )
            )
            exposure[group_index, row] = count

    effect = _component_single_effects(population)
    matrix, component_labels, failed_positions = _component_effect_matrix(
        population, effect
    )
    path_rows = _path_table(population)
    group_labels = [_group_label(device, infra) for _start, _end, device, infra in groups] + ["All"]

    figure = plt.figure(figsize=(18, 11))
    grid = figure.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    # (a) bipartite failed components.
    ax1 = figure.add_subplot(grid[0, :])
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.08, 1.08)
    ax1.axis("off")
    n_left = len(groups)
    n_right = len(failed_positions)
    left_y = np.linspace(1.0, 0.0, n_left) if n_left > 1 else np.array([0.5])
    right_y = np.linspace(1.0, 0.0, n_right) if n_right > 1 else np.array([0.5])

    max_exposure = max(1.0, float(exposure.max()))
    for group_index, (_start, _end, device_type, infra_type) in enumerate(groups):
        y_left = left_y[group_index]
        ax1.scatter(
            0.0,
            y_left,
            s=260,
            color=DEVICE_COLORS.get(device_type, "#666666"),
            edgecolor=INFRA_COLORS.get(infra_type, "black"),
            linewidth=1.3,
            zorder=3,
        )
        ax1.text(
            -0.02,
            y_left,
            _group_label(device_type, infra_type),
            ha="right",
            va="center",
            fontsize=8,
        )
        for row, position in enumerate(failed_positions):
            value = exposure[group_index, row]
            if value <= 0:
                continue
            _bezier(
                ax1,
                (0.02, y_left),
                (0.80, right_y[row]),
                "#d62728",
                0.4 + 4.0 * (value / max_exposure),
                0.2 + 0.6 * (value / max_exposure),
            )

    for row, position in enumerate(failed_positions):
        ax1.scatter(
            0.82,
            right_y[row],
            s=120,
            color="#d62728",
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
        ax1.text(
            0.84,
            right_y[row],
            component_labels[row],
            ha="left",
            va="center",
            fontsize=8,
        )

    healthy_counts = {
        layer: sum(
            1
            for position, state in enumerate(population.component_states)
            if state == "healthy"
            and population.component_layers[position] == layer
        )
        for layer in LAYERS
    }
    total_counts = {
        layer: sum(
            1 for layer_name in population.component_layers if layer_name == layer
        )
        for layer in LAYERS
    }
    ax1.text(
        0.5,
        -0.04,
        "Healthy components: "
        + ", ".join(
            f"{LAYER_LABELS[layer]} {healthy_counts[layer]}/{total_counts[layer]}"
            for layer in LAYERS
        ),
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
    )
    ax1.set_title(
        "(a) Real failed components and exposed device/path groups\n"
        "Edge width = number of exposed devices; red nodes = failed components",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )

    # (b) component effect matrix.
    ax2 = figure.add_subplot(grid[1, 0])
    if len(component_labels) == 0:
        ax2.text(
            0.5,
            0.5,
            "No failed components",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=9,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
    else:
        masked = np.ma.masked_invalid(matrix)
        max_value = max(0.001, float(np.nanmax(matrix)))
        image = ax2.imshow(
            masked,
            cmap="Blues",
            vmin=0.0,
            vmax=max_value,
            aspect="auto",
            interpolation="nearest",
        )
        cbar = figure.colorbar(image, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label("Mean ΔT_J if component alone restored", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        ax2.set_xticks(range(len(group_labels)))
        ax2.set_xticklabels(group_labels, rotation=30, ha="right", fontsize=7)
        ax2.set_yticks(range(len(component_labels)))
        ax2.set_yticklabels(component_labels, fontsize=8)
        for row in range(len(component_labels)):
            for column in range(len(group_labels)):
                value = matrix[row, column]
                if np.isfinite(value):
                    ax2.text(
                        column,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if value > 0.55 * max_value else "black",
                    )
        for row in range(1, len(failed_positions)):
            if (
                population.component_layers[failed_positions[row]]
                != population.component_layers[failed_positions[row - 1]]
            ):
                ax2.axhline(row - 0.5, color="black", linewidth=0.8)
    ax2.set_title(
        "(b) Component-level effect on real T_J\n"
        "Rows: failed components; columns: device/path groups",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_xlabel("Device / path group", fontsize=9)
    ax2.set_ylabel("Failed component", fontsize=9)

    # (c) path-signature total effect.
    ax3 = figure.add_subplot(grid[1, 1])
    rows = [row for row in path_rows if row["count"] > 0]
    labels = [f"{row['label']}\n(n={row['count']})" for row in rows]
    values = [row["total_effect_J"] for row in rows]
    positions = np.arange(len(rows))
    ax3.bar(positions, values, color="#4c72b0", width=0.65)
    for index, value in enumerate(values):
        ax3.text(
            index,
            value + 0.002,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )
    ax3.set_xticks(positions)
    ax3.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax3.set_ylabel("Mean ΔT_J if path restored", fontsize=9)
    ax3.set_title(
        "(c) Real path-signature total effect\n"
        "Combinations of failed components",
        fontsize=10,
        fontweight="bold",
    )
    ax3.grid(axis="y", alpha=0.25)
    ax3.set_axisbelow(True)

    figure.suptitle(
        f"{population.scenario} — real 05.08.18 results (seed {population.seed})\n"
        "Infrastructure exposure and component-level effects",
        fontsize=13,
        fontweight="bold",
    )
    if context:
        figure.text(
            0.5,
            0.01,
            context,
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
        )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 3: real path-signature trust composition
# ---------------------------------------------------------------------------
def plot_real_fig3(
    population: RealPopulation,
    save_path: Path,
    context: str = "",
) -> None:
    path_rows = _filter_path_rows(_path_table(population), max_rows=8)
    rows = [row for row in path_rows if row["count"] > 0]
    labels = [f"{row['label']}\n(n={row['count']})" for row in rows]
    positions = np.arange(len(rows))
    beta = ModelParams().beta

    figure, axes = plt.subplots(1, 3, figsize=(18, 6.4))

    # (a) composition.
    ax = axes[0]
    has_h = np.isfinite(population.T_H).any()
    horizontal = [beta * row["T_H"] if np.isfinite(row["T_H"]) else 0.0 for row in rows]
    vertical = [(1.0 - beta) * row["T_V"] for row in rows]
    ax.bar(positions, horizontal, width=0.62, color="#1f77b4", label="βT_H (behaviour)")
    ax.bar(
        positions,
        vertical,
        width=0.62,
        bottom=horizontal,
        color="#ff7f0e",
        label="(1−β)T_V (infrastructure)",
    )
    for index, row in enumerate(rows):
        ax.text(
            index,
            row["T_J"] + 0.01,
            f"T_J={row['T_J']:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Mean trust contribution", fontsize=9)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(
        "(a) Real trust composition by path signature"
        + ("" if has_h else "\n(T_H not available in this scenario)"),
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="lower right")

    # (b) T_J distribution.
    ax = axes[1]
    data = [population.T_J[row["indices"]] for row in rows]
    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#c7d7f0")
        patch.set_alpha(0.8)
    for index, row in enumerate(rows):
        ax.scatter(index, row["T_J"], color="#d62728", s=18, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Real T_J", fontsize=9)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(
        "(b) Real T_J distribution by path signature\n"
        "Box = IQR; red dot = mean",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    # (c) tornado.
    ax = axes[2]
    y_labels = []
    y_values = []
    y_positions = []
    cursor = 0.0
    for row in rows:
        for (layer, component), value in sorted(row["single_effects"].items()):
            y_labels.append(f"{row['label']}: {layer[:3].upper()}{component + 1}")
            y_values.append(value)
            y_positions.append(cursor)
            cursor += 1.0
        cursor += 0.6
    if y_positions:
        ax.barh(y_positions, y_values, color="#4c72b0", height=0.65)
        for y, value in zip(y_positions, y_values):
            ax.text(value + 0.001, y, f"{value:.3f}", va="center", fontsize=7)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Mean ΔT_J if component alone restored", fontsize=9)
        ax.set_xlim(0.0, max(0.001, max(y_values) * 1.25))
    else:
        ax.text(
            0.5,
            0.5,
            "No failed/degraded components",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
        )
    ax.set_title(
        "(c) Real single-component restoration effect\n"
        "Concurrent effects within each signature",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    figure.suptitle(
        f"{population.scenario} — real 05.08.18 results (seed {population.seed})\n"
        "Path-signature trust composition, distribution, and component effects",
        fontsize=13,
        fontweight="bold",
    )
    if context:
        figure.text(
            0.5,
            0.01,
            context,
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
        )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close(figure)


# ---------------------------------------------------------------------------
# S1 / S4 summaries
# ---------------------------------------------------------------------------
def plot_s1_summary(version: str, seed: int, save_path: Path) -> None:
    base = Path("results") / "S1_HorizontalOnly" / version
    metrics = json.loads((base / f"seed-{seed}.json").read_text())
    trust = pd.read_csv(base / "trust_evolution.csv")
    classes = _device_classes(metrics, int(metrics["metrics"]["num_devices"]))
    final = trust.iloc[-1].to_numpy(dtype=float)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    normal = [i for i, c in enumerate(classes) if c == "normal"]
    malf = [i for i, c in enumerate(classes) if c == "malfunctioning"]
    data = [final[normal], final[malf]] if malf else [final[normal]]
    labels = ["Normal", "Malfunctioning"] if malf else ["Normal"]
    box = axes[0].boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#c7d7f0")
    axes[0].set_ylabel("Final T_H")
    axes[0].set_title("(a) Final horizontal trust by device class", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    for index, class_name in enumerate(["normal", "malfunctioning"]):
        idx = [i for i, c in enumerate(classes) if c == class_name]
        if not idx:
            continue
        axes[1].plot(
            trust.to_numpy()[:, idx].mean(axis=1),
            label=class_name,
            color=DEVICE_COLORS[class_name],
        )
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Mean T_H")
    axes[1].set_title("(b) Mean horizontal-trust trajectory", fontsize=11, fontweight="bold")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    figure.suptitle(
        f"S1_HorizontalOnly — real {version} results (seed {seed})\n"
        "Behaviour-only: no infrastructure path data",
        fontsize=12,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close(figure)


def plot_s4_summary(version: str, seed: int, save_path: Path) -> None:
    base = Path("results") / "S4_Adversarial" / version
    metrics = json.loads((base / f"seed-{seed}.json").read_text())
    h = pd.read_csv(base / "horizontal_trust_evolution.csv").iloc[-1].to_numpy(dtype=float)
    v = pd.read_csv(base / "vertical_trust_evolution.csv").iloc[-1].to_numpy(dtype=float)
    j = pd.read_csv(base / "trust_evolution.csv").iloc[-1].to_numpy(dtype=float)
    classes = _device_classes(metrics, len(h))

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    positions = []
    labels = []
    data = []
    for class_name in ("normal", "malfunctioning", "adversary"):
        idx = [i for i, c in enumerate(classes) if c == class_name]
        if idx:
            data.append(j[idx])
            labels.append(class_name)
            positions.append(len(positions) + 1)
    box = axes[0].boxplot(data, positions=positions, widths=0.55, showfliers=False, patch_artist=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#c7d7f0")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(labels, rotation=20)
    axes[0].set_ylabel("Final T_J")
    axes[0].set_title("(a) Final joint trust by device class", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    metric_names = ["auc_roc", "auc_pr", "detection_precision", "detection_recall", "detection_f1_score"]
    values = [metrics["metrics"].get(name, 0.0) for name in metric_names]
    axes[1].bar(metric_names, values, color="#4c72b0")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xticks(range(len(metric_names)))
    axes[1].set_xticklabels(metric_names, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Score")
    axes[1].set_title("(b) Detection metrics (seed aggregate)", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    figure.suptitle(
        f"S4_Adversarial — real {version} results (seed {seed})\n"
        "No service-path data in this run; behaviour/detection summary",
        fontsize=12,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close(figure)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _aggregate_context(base: Path, scenario: str) -> str:
    """Summarize all seed-level metrics available for the run."""
    files = sorted(base.glob("seed-*.json"))
    if not files:
        return ""
    keys = {
        "S3_JointTrust": ("final_avg_horizontal", "final_avg_vertical", "final_avg_joint"),
        "S2_VerticalOnly": ("final_avg_device_trust",),
        "S1_HorizontalOnly": ("final_avg_trust",),
        "S4_Adversarial": ("final_trust_mean",),
    }.get(scenario, ())
    values = {key: [] for key in keys}
    for path in files:
        try:
            metrics = json.loads(path.read_text()).get("metrics", {})
        except Exception:
            continue
        for key in keys:
            if key in metrics and metrics[key] is not None:
                values[key].append(float(metrics[key]))
    parts = []
    for key in keys:
        if values[key]:
            parts.append(f"{key}={np.mean(values[key]):.4f} (n={len(values[key])} seeds)")
    return f"Run aggregate: " + "; ".join(parts) if parts else ""


def main() -> None:
    global OUTPUT_DPI

    parser = argparse.ArgumentParser(
        description="Generate manuscript figures from the real last-experiment results."
    )
    parser.add_argument("--version", default="05.08.18")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["S3_JointTrust"],
        choices=["S1_HorizontalOnly", "S2_VerticalOnly", "S3_JointTrust", "S4_Adversarial"],
    )
    args = parser.parse_args()
    OUTPUT_DPI = int(args.dpi)

    root = (
        Path(args.output_root)
        if args.output_root
        else Path(__file__).resolve().parent.parent / "docs" / "images"
    )

    for scenario in args.scenarios:
        output_dir = root / scenario / "results"
        base = Path("results") / scenario / args.version
        if scenario == "S3_JointTrust":
            population = load_s3_population(args.version, args.seed)
            path_rows = _filter_path_rows(_path_table(population), max_rows=8)
            print(f"\n[{scenario}] seed={population.seed} n={population.n_devices}")
            for row in path_rows:
                print(
                    f"  {row['label']:28s} n={row['count']:4d}  "
                    f"T_H={row['T_H']:.3f}  T_V={row['T_V']:.3f}  "
                    f"T_J={row['T_J']:.3f}  totalΔT_J={row['total_effect_J']:.4f}"
                )
            context = _aggregate_context(base, scenario)
            print(f"  {context}")
            plot_real_fig2(
                population,
                output_dir / "fig2_result_infrastructure_exposure_and_component_effects.png",
                context=context,
            )
            plot_real_fig3(
                population,
                output_dir / "fig3_result_path_signature_trust_composition.png",
                context=context,
            )
        elif scenario == "S2_VerticalOnly":
            population = load_s2_population(args.version, 1)
            print(f"\n[{scenario}] seed={population.seed} n={population.n_devices}")
            context = _aggregate_context(base, scenario)
            print(f"  {context}")
            plot_real_fig2(
                population,
                output_dir / "fig2_result_infrastructure_exposure_and_component_effects.png",
                context=context,
            )
            plot_real_fig3(
                population,
                output_dir / "fig3_result_path_signature_trust_composition.png",
                context=context,
            )
        elif scenario == "S1_HorizontalOnly":
            plot_s1_summary(args.version, 1, output_dir / "fig3_result_behaviour_summary.png")
        elif scenario == "S4_Adversarial":
            plot_s4_summary(args.version, 16, output_dir / "fig3_result_behaviour_detection_summary.png")

    print("\nReal-result figures generated.")


if __name__ == "__main__":
    main()