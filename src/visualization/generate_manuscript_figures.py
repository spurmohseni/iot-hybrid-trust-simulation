"""Publication-oriented, non-redundant trust figures for Manuscript #3.

This script replaces the exploratory heatmap set with a small number of dense
figures that map directly to the manuscript's claimed contributions.

Figure 1 (schematic, scenario-independent)
    ``fig1_model_and_service_scoped_trust_architecture.png``
    Three panels:
      (a) system architecture: TMS as sole trustor; devices and
          Radio/MEC/WAN/Cloud_Runtime as assessed resources;
      (b) service-scoped dependency DAG G_V^{s,r}: component -> task ->
          service outcome, with conditional WAN;
      (c) trust pipeline: CRF -> T_H, FG -> T_V, fusion -> T_J, thresholds.

Figure 2 (S1-S4; data)
    ``fig2_infrastructure_exposure_and_component_effects.png``
      (a) bipartite infrastructure health/path exposure: device/path groups
          vs infrastructure components, edge width = exposed dependency,
          node color = component state;
      (b) component-level effect matrix: rows = infrastructure components,
          columns = device/path groups + all devices; value = mean ΔT_J if
          that component alone is restored;
      (c) path-signature total effect: for each combination of failed/degraded
          components on a service path, the mean ΔT_J if all non-healthy
          components on that path are restored.

Figure 3 (S1-S4; data)
    ``fig3_path_signature_trust_composition.png``
      (a) stacked trust composition by path signature: βT_H + (1−β)T_V,
          with the failed components named on the x-axis;
      (b) distribution of T_J by path signature (box plot with mean overlay);
      (c) tornado of single-component restoration effects within each path
          signature, showing concurrent effects and combinations.

Design rules
============
* No symmetric device-by-device matrix in the main figures.
* No dual-axis or chartjunk; direct labels; one message per panel.
* Infrastructure effects are reported at the component level, not only the
  layer level, because the manuscript's contribution is service-specific
  dependency assessment.
* Attribution uses the AND/bottleneck requirement factor of the ideal model.
  Single-component effect: restore one component, hold all others fixed.
  Total path effect: restore all non-healthy components on the path.
* The figures reuse the formal model population from
  ``generate_reference_diagrams.py``; they do not introduce a second model.

Usage
=====
    python visualization/generate_manuscript_figures.py
    python visualization/generate_manuscript_figures.py --scenarios S3_JointTrust --dpi 200
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

try:
    from visualization.generate_reference_diagrams import (
        DEVICE_COLORS,
        INFRA_COLORS,
        ModelParams,
        SCENARIO_PROFILES,
        build_model_population,
    )
except ImportError:  # running from inside visualization/
    from generate_reference_diagrams import (  # type: ignore
        DEVICE_COLORS,
        INFRA_COLORS,
        ModelParams,
        SCENARIO_PROFILES,
        build_model_population,
    )

try:
    from visualization.generate_hierarchical_trust_views import (
        _component_lookup,
        _group_label,
        _groups,
    )
except ImportError:
    from generate_hierarchical_trust_views import (  # type: ignore
        _component_lookup,
        _group_label,
        _groups,
    )


LAYERS = ("radio", "mec", "wan", "cloud")
LAYER_LABELS = {"radio": "Radio", "mec": "MEC", "wan": "WAN", "cloud": "Cloud"}
OUTPUT_DPI = 300


# ---------------------------------------------------------------------------
# Data tables
# ---------------------------------------------------------------------------
def _signature(
    path: Sequence[Tuple[str, int, float]],
    component_states: Sequence[str],
    lookup: Dict[Tuple[str, int], int],
) -> Tuple[Tuple[str, int], ...]:
    """Non-healthy components on a service path, as a sorted signature."""
    return tuple(
        sorted(
            (layer, index)
            for layer, index, _weight in path
            if component_states[lookup[(layer, index)]] != "healthy"
        )
    )


def _signature_label(signature: Sequence[Tuple[str, int]]) -> str:
    if not signature:
        return "Healthy"
    return "+".join(f"{layer[:3].upper()}{index}" for layer, index in signature)


def _component_single_effects(
    population, healthy_utility: Optional[float] = None
) -> np.ndarray:
    """Per-device, per-component single-restoration effect on T_J.

    ``effect[d, c] = (1-beta) * (T_V(if c healthy, others fixed) - T_V(d))``.
    Components not on the device's path and components already healthy are zero.
    """
    lookup = _component_lookup(population)
    beta = ModelParams().beta
    healthy = (
        float(healthy_utility)
        if healthy_utility is not None
        else ModelParams().component_healthy
    )
    n_devices = population.n_devices
    n_components = population.n_components
    effect = np.zeros((n_devices, n_components), dtype=float)

    for device, path in enumerate(population.path_components):
        observed = float(population.T_V[device])
        for layer, component, _weight in path:
            if population.component_states[lookup[(layer, component)]] == "healthy":
                continue
            counterfactual = [
                healthy
                if (item_layer == layer and item_index == component)
                else float(population.component_trust[lookup[(item_layer, item_index)]])
                for item_layer, item_index, _item_weight in path
            ]
            effect[device, lookup[(layer, component)]] = max(
                0.0, float(min(counterfactual)) - observed
            )

    return (1.0 - beta) * effect


def _exposure_mask(population) -> np.ndarray:
    lookup = _component_lookup(population)
    mask = np.zeros((population.n_devices, population.n_components), dtype=bool)
    for device, path in enumerate(population.path_components):
        for layer, component, _weight in path:
            mask[device, lookup[(layer, component)]] = True
    return mask


def _path_table(
    population, healthy_utility: Optional[float] = None
) -> List[Dict]:
    """One row per service-path signature."""
    lookup = _component_lookup(population)
    beta = ModelParams().beta
    healthy = (
        float(healthy_utility)
        if healthy_utility is not None
        else ModelParams().component_healthy
    )
    by_signature: Dict[Tuple[Tuple[str, int], ...], List[int]] = {}

    for device, path in enumerate(population.path_components):
        signature = _signature(path, population.component_states, lookup)
        by_signature.setdefault(signature, []).append(device)

    rows: List[Dict] = []
    for signature, indices in by_signature.items():
        idx = np.asarray(indices, dtype=int)
        total_effects = []
        for device in idx:
            path = population.path_components[device]
            restored = [
                healthy
                if population.component_states[lookup[(layer, component)]] != "healthy"
                else float(population.component_trust[lookup[(layer, component)]])
                for layer, component, _weight in path
            ]
            total_effects.append(max(0.0, float(min(restored)) - float(population.T_V[device])))
        total_effect_J = float(np.mean(total_effects) * (1.0 - beta)) if len(idx) else 0.0

        single_effects: Dict[Tuple[str, int], float] = {}
        for layer, component in signature:
            values = []
            for device in idx:
                path = population.path_components[device]
                restored = [
                    healthy
                    if (item_layer == layer and item_index == component)
                    else float(population.component_trust[lookup[(item_layer, item_index)]])
                    for item_layer, item_index, _item_weight in path
                ]
                values.append(max(0.0, float(min(restored)) - float(population.T_V[device])))
            single_effects[(layer, component)] = (
                float(np.mean(values) * (1.0 - beta)) if len(idx) else 0.0
            )

        rows.append(
            {
                "signature": signature,
                "label": _signature_label(signature),
                "indices": idx,
                "count": int(len(idx)),
                "T_H": float(population.T_H[idx].mean()),
                "T_V": float(population.T_V[idx].mean()),
                "T_J": float(population.T_J[idx].mean()),
                "total_effect_J": total_effect_J,
                "single_effects": single_effects,
            }
        )

    rows.sort(key=lambda row: (len(row["signature"]), row["T_J"]))
    return rows


def _component_effect_matrix(
    population,
    effect_component_J: np.ndarray,
    groups: Sequence[Tuple[str, str, np.ndarray]],
) -> Tuple[np.ndarray, List[str], List[int]]:
    """Rows = components with a non-zero effect or non-healthy state.

    Healthy components with zero effect are omitted from the matrix; they are
    still visible in the bipartite panel.  This keeps the matrix dense and
    focused on the components that actually affect trust.
    """
    exposure = _exposure_mask(population)
    n_components = population.n_components
    n_groups = len(groups)
    matrix = np.full((n_components, n_groups + 1), np.nan, dtype=float)
    labels = []

    for group_index, (_device_type, _infra_type, indices) in enumerate(groups):
        for component in range(n_components):
            if exposure[indices, component].any():
                matrix[component, group_index] = float(
                    effect_component_J[indices, component][
                        exposure[indices, component]
                    ].mean()
                )
    for component in range(n_components):
        if exposure[:, component].any():
            matrix[component, -1] = float(
                effect_component_J[:, component][exposure[:, component]].mean()
            )

    for layer, index in population.ordered_components:
        labels.append(f"{layer[:3].upper()}{index}")

    positions = [
        component
        for component in range(n_components)
        if population.component_states[component] != "healthy"
        or (np.isfinite(matrix[component]).any() and np.nanmax(np.abs(matrix[component])) > 1e-9)
    ]
    if not positions:
        return (
            np.empty((0, n_groups + 1), dtype=float),
            [],
            [],
        )
    return matrix[positions], [labels[position] for position in positions], positions


# ---------------------------------------------------------------------------
# Figure 1: model architecture
# ---------------------------------------------------------------------------
def _box(ax, x, y, width, height, text, facecolor, edgecolor="black", fontsize=8):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2.0,
        y + height / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True,
    )


def _arrow(ax, start, end, text="", color="black", style="-|>", lw=1.2, fontsize=7):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=12,
        color=color,
        linewidth=lw,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)
    if text:
        ax.text(
            (start[0] + end[0]) / 2.0,
            (start[1] + end[1]) / 2.0 + 0.12,
            text,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=color,
        )


def plot_model_architecture(save_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(18, 6.2))

    # Panel (a): system architecture.
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    _box(ax, 0.5, 7.0, 2.8, 1.6, "TMS / IoT Platform\n\nsole trust authority", "#dbe9f6")
    _box(ax, 4.0, 7.0, 3.2, 1.6, "Service layer\n\ntemplate / request / binding", "#e8f5e9")
    _box(ax, 4.0, 3.2, 3.2, 1.6, "Infrastructure resources\n\nRadio / MEC / WAN / Cloud_Runtime", "#fff2cc")
    _box(ax, 0.5, 3.2, 2.8, 1.6, "Devices\n\nbehavioural evidence + service requests", "#f4cccc")

    _arrow(ax, (3.3, 7.8), (4.0, 7.8), "trust scores / policy", "#1f77b4")
    _arrow(ax, (4.0, 4.0), (3.3, 4.0), "binding / control", "#7f7f7f", style="<|-|>")
    _arrow(ax, (1.9, 4.8), (1.9, 7.0), "evidence", "#2ca02c")
    _arrow(ax, (5.6, 4.8), (5.6, 7.0), "evidence / assessment", "#1f77b4", style="<|-|>")

    ax.text(
        5.0,
        1.8,
        "Radio / MEC / WAN / Cloud_Runtime are assessed resources,\n"
        "not competing trust authorities. WAN is included only when the\n"
        "service binding requires it.",
        ha="center",
        va="center",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
    )
    ax.set_title("(a) System model: one trustor, many assessed resources", fontsize=11, fontweight="bold")

    # Panel (b): service-scoped dependency DAG.
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    components = {
        "Radio c": (0.5, 8.0),
        "MEC c": (0.5, 6.2),
        "WAN c": (0.5, 4.4),
        "Cloud_Runtime c": (0.5, 2.6),
    }
    tasks = {
        "Device comm.": (3.6, 8.0),
        "Edge aggregation": (3.6, 6.2),
        "Remote transfer": (3.6, 4.4),
        "Cloud analytics": (3.6, 2.6),
    }
    for label, (x, y) in components.items():
        _box(ax, x, y, 1.9, 0.9, label, "#fff2cc", fontsize=8)
    for label, (x, y) in tasks.items():
        _box(ax, x, y, 2.1, 0.9, label, "#e8f5e9", fontsize=8)
    _box(ax, 7.1, 5.0, 2.0, 1.2, "Service outcome\nZ_s", "#dbe9f6", fontsize=9)
    _box(ax, 7.1, 7.5, 2.0, 1.0, "TMS\nassessment", "#f4cccc", fontsize=8)

    for component_label, task_label in (
        ("Radio c", "Device comm."),
        ("MEC c", "Edge aggregation"),
        ("WAN c", "Remote transfer"),
        ("Cloud_Runtime c", "Cloud analytics"),
    ):
        x0, y0 = components[component_label]
        x1, y1 = tasks[task_label]
        _arrow(ax, (x0 + 1.9, y0 + 0.45), (x1, y1 + 0.45), "", "#7f7f7f")
    for task_label in tasks:
        x1, y1 = tasks[task_label]
        _arrow(ax, (x1 + 2.1, y1 + 0.45), (7.1, 5.6), "", "#7f7f7f")
    _arrow(ax, (8.1, 7.5), (8.1, 6.2), "assess", "#d62728")
    ax.text(
        5.0,
        0.9,
        "Edge convention: component -> task means 'operation of task depends on component'.\n"
        "The TMS assesses the outcome; it is not a node in its own assessment graph.",
        ha="center",
        va="center",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
    )
    ax.set_title("(b) Service-scoped dependency graph G_V(s,r)", fontsize=11, fontweight="bold")

    # Panel (c): trust pipeline.
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    _box(ax, 0.3, 7.2, 2.0, 1.1, "X_d, G_H\nbehaviour", "#e8f5e9", fontsize=8)
    _box(ax, 2.8, 7.2, 1.8, 1.1, "CRF\nposterior", "#e8f5e9", fontsize=9)
    _box(ax, 5.2, 7.2, 1.4, 1.1, "T_H", "#e8f5e9", fontsize=10)
    _box(ax, 0.3, 3.2, 2.0, 1.1, "E, Q, G_V(s,r)\ninfrastructure", "#fff2cc", fontsize=8)
    _box(ax, 2.8, 3.2, 1.8, 1.1, "FG\nposterior", "#fff2cc", fontsize=9)
    _box(ax, 5.2, 3.2, 1.4, 1.1, "T_V", "#fff2cc", fontsize=10)
    _box(ax, 7.1, 5.2, 1.6, 1.0, "Fusion\nβT_H+(1−β)T_V", "#dbe9f6", fontsize=8)
    _box(ax, 7.1, 7.2, 1.6, 1.0, "T_J", "#dbe9f6", fontsize=10)
    _box(ax, 7.1, 3.0, 1.6, 1.0, "τ_H, τ_V, τ_J\npolicy", "#f4cccc", fontsize=8)

    _arrow(ax, (2.3, 7.75), (2.8, 7.75), "", "#2ca02c")
    _arrow(ax, (4.6, 7.75), (5.2, 7.75), "", "#2ca02c")
    _arrow(ax, (2.3, 3.75), (2.8, 3.75), "", "#ff7f0e")
    _arrow(ax, (4.6, 3.75), (5.2, 3.75), "", "#ff7f0e")
    _arrow(ax, (6.6, 7.75), (7.9, 6.2), "", "#1f77b4")
    _arrow(ax, (6.6, 3.75), (7.9, 5.2), "", "#1f77b4")
    _arrow(ax, (7.9, 5.2), (7.9, 7.2), "", "#1f77b4")
    _arrow(ax, (7.9, 3.0), (7.9, 2.2), "", "#d62728")
    ax.text(
        5.0,
        1.2,
        "T_H: behavioural trustworthiness (CRF)\n"
        "T_V: service reliability (FG posterior)\n"
        "T_J: operational composite; thresholds remain separate",
        ha="center",
        va="center",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
    )
    ax.set_title("(c) Two-channel trust computation", fontsize=11, fontweight="bold")

    figure.suptitle(
        "Service-scoped trust architecture and computation pipeline",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# Figure 2: exposure + component effects
# ---------------------------------------------------------------------------
def _draw_bipartite(ax, population, groups) -> None:
    lookup = _component_lookup(population)
    exposure = np.zeros((len(groups), population.n_components), dtype=float)
    for group_index, (_device_type, _infra_type, indices) in enumerate(groups):
        for device in indices:
            for layer, component, weight in population.path_components[device]:
                exposure[group_index, lookup[(layer, component)]] += float(weight)

    right_nodes: List[Tuple[str, int, str, int]] = []
    for layer in LAYERS:
        for position, (item_layer, item_index) in enumerate(population.ordered_components):
            if item_layer == layer:
                right_nodes.append((item_layer, item_index, layer, position))

    n_left = len(groups)
    n_right = len(right_nodes)
    left_y = np.linspace(1.0, 0.0, n_left) if n_left > 1 else np.array([0.5])
    right_y = np.linspace(1.0, 0.0, n_right) if n_right > 1 else np.array([0.5])

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.08, 1.08)
    ax.axis("off")

    for layer in LAYERS:
        positions = [
            position
            for _item_layer, _item_index, item_layer, position in right_nodes
            if item_layer == layer
        ]
        if not positions:
            continue
        y_values = [right_y[position] for position in positions]
        ax.axhspan(
            min(y_values) - 0.02,
            max(y_values) + 0.02,
            xmin=0.80,
            xmax=1.0,
            color=f"C{LAYERS.index(layer)}",
            alpha=0.08,
            zorder=0,
        )
        ax.text(
            1.02,
            float(np.mean(y_values)),
            LAYER_LABELS[layer],
            rotation=90,
            va="center",
            ha="left",
            fontsize=8,
            color=f"C{LAYERS.index(layer)}",
            fontweight="bold",
        )

    max_exposure = max(1.0, float(exposure.max()))
    for group_index, (device_type, infra_type, _indices) in enumerate(groups):
        y_left = left_y[group_index]
        ax.scatter(
            0.0,
            y_left,
            s=260,
            color=DEVICE_COLORS.get(device_type, "#666666"),
            edgecolor=INFRA_COLORS.get(infra_type, "black"),
            linewidth=1.3,
            zorder=3,
        )
        ax.text(
            -0.02,
            y_left,
            _group_label(device_type, infra_type),
            ha="right",
            va="center",
            fontsize=8,
        )
        for node_index, (_item_layer, _item_index, _layer, position) in enumerate(right_nodes):
            value = exposure[group_index, position]
            if value <= 0:
                continue
            width = 0.4 + 4.0 * (value / max_exposure)
            alpha = 0.15 + 0.55 * (value / max_exposure)
            state = population.component_states[position]
            color = (
                "#2ca02c"
                if state == "healthy"
                else "#ff7f0e"
                if state == "degraded"
                else "#d62728"
            )
            _bezier_edge(
                ax,
                (0.02, y_left),
                (0.80, right_y[position]),
                color,
                width,
                alpha,
            )

    for node_index, (item_layer, item_index, _layer, position) in enumerate(right_nodes):
        state = population.component_states[position]
        color = (
            "#2ca02c"
            if state == "healthy"
            else "#ff7f0e"
            if state == "degraded"
            else "#d62728"
        )
        ax.scatter(
            0.82,
            right_y[node_index],
            s=90,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ax.text(
            0.84,
            right_y[node_index],
            f"{item_layer[:3].upper()}{item_index}",
            ha="left",
            va="center",
            fontsize=7,
        )

    ax.text(0.0, 1.06, "Device / path groups", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(0.82, 1.06, "Components by layer", ha="center", va="bottom", fontsize=9, fontweight="bold")


def _bezier_edge(ax, start, end, color, width, alpha):
    x0, y0 = start
    x1, y1 = end
    control = ((x0 + x1) / 2.0, y0)
    control2 = ((x0 + x1) / 2.0, y1)
    path = MplPath(
        [(x0, y0), control, control2, (x1, y1)],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(
        PathPatch(
            path,
            facecolor="none",
            edgecolor=color,
            linewidth=width,
            alpha=alpha,
            zorder=1,
        )
    )


def plot_exposure_and_component_effects(
    population,
    path_rows: Sequence[Dict],
    save_path: Path,
    healthy_utility: Optional[float] = None,
) -> None:
    groups = _groups(population)
    effect_component_J = _component_single_effects(population, healthy_utility)
    matrix, component_labels, component_positions = _component_effect_matrix(
        population, effect_component_J, groups
    )
    group_labels = [_group_label(d, i) for d, i, _ in groups] + ["All"]

    figure = plt.figure(figsize=(18, 11))
    grid = figure.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    ax1 = figure.add_subplot(grid[0, :])
    _draw_bipartite(ax1, population, groups)
    ax1.set_title(
        "(a) Infrastructure health and service-path exposure\n"
        "Edge width = exposed dependency; node color = component state",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )

    ax2 = figure.add_subplot(grid[1, 0])
    if len(component_labels) == 0:
        ax2.text(
            0.5,
            0.5,
            "No component has a non-zero effect:\nall path components healthy",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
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
        ax2.set_yticklabels(component_labels, fontsize=7)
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
                        fontsize=6,
                        color="white" if value > 0.55 * max_value else "black",
                    )
        for row in range(1, len(component_positions)):
            if (
                population.ordered_components[component_positions[row]][0]
                != population.ordered_components[component_positions[row - 1]][0]
            ):
                ax2.axhline(row - 0.5, color="black", linewidth=0.8)
    ax2.set_title(
        "(b) Component-level effect on final trust\n"
        "Rows: components with an effect or non-healthy state",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_xlabel("Device / path group", fontsize=9)
    ax2.set_ylabel("Infrastructure component", fontsize=9)

    ax3 = figure.add_subplot(grid[1, 1])
    rows = [row for row in path_rows if row["count"] > 0]
    labels = [f"{row['label']}\n(n={row['count']})" for row in rows]
    values = [row["total_effect_J"] for row in rows]
    positions = np.arange(len(rows))
    bars = ax3.bar(positions, values, color="#4c72b0", width=0.65)
    for bar, value in zip(bars, values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.002,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )
    ax3.set_xticks(positions)
    ax3.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax3.set_ylabel("Mean ΔT_J if all failed components\non the path are restored", fontsize=9)
    ax3.set_title(
        "(c) Path-signature total effect\n"
        "Combinations of failed/degraded components",
        fontsize=10,
        fontweight="bold",
    )
    ax3.grid(axis="y", alpha=0.25)
    ax3.set_axisbelow(True)
    if len(rows) and max(values) < 1e-6:
        ax3.text(
            0.5,
            0.55,
            "No infrastructure effect:\nall path components healthy",
            transform=ax3.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
        )

    figure.suptitle(
        "Infrastructure health, path exposure, and component-level effects",
        fontsize=13,
        fontweight="bold",
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {save_path}")
    plt.close(figure)


# ---------------------------------------------------------------------------
# Figure 3: path-signature trust composition, distribution, effects
# ---------------------------------------------------------------------------
def plot_path_signature_trust(
    population,
    path_rows: Sequence[Dict],
    save_path: Path,
) -> None:
    rows = [row for row in path_rows if row["count"] > 0]
    labels = [f"{row['label']}\n(n={row['count']})" for row in rows]
    positions = np.arange(len(rows))
    beta = ModelParams().beta

    figure, axes = plt.subplots(1, 3, figsize=(18, 6.2))

    # (a) Stacked composition.
    ax = axes[0]
    horizontal = [beta * row["T_H"] for row in rows]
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
    ax.set_title("(a) Trust composition by path signature", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="lower right")

    # (b) Distribution of T_J.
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
        ax.scatter(
            index,
            row["T_J"],
            color="#d62728",
            s=18,
            zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("T_J distribution", fontsize=9)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(
        "(b) T_J distribution by path signature\n"
        "Box = IQR; red dot = mean",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    # (c) Tornado of single-component effects.
    ax = axes[2]
    y_labels = []
    y_values = []
    y_positions = []
    cursor = 0.0
    for row in rows:
        if not row["single_effects"]:
            continue
        for (layer, component), value in sorted(row["single_effects"].items()):
            y_labels.append(f"{row['label']}: {layer[:3].upper()}{component}")
            y_values.append(value)
            y_positions.append(cursor)
            cursor += 1.0
        cursor += 0.6
    if y_positions:
        ax.barh(y_positions, y_values, color="#4c72b0", height=0.65)
        for y, value in zip(y_positions, y_values):
            ax.text(
                value + 0.001,
                y,
                f"{value:.3f}",
                va="center",
                ha="left",
                fontsize=7,
            )
        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Mean ΔT_J if that component alone is restored", fontsize=9)
        ax.set_xlim(0.0, max(0.001, max(y_values) * 1.25))
    else:
        ax.text(
            0.5,
            0.5,
            "No failed/degraded components\non any service path",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
        )
    ax.set_title(
        "(c) Single-component restoration effect\n"
        "Concurrent effects within each signature",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    figure.suptitle(
        "Path-signature trust composition, distribution, and component effects",
        fontsize=13,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close(figure)


def main() -> None:
    global OUTPUT_DPI

    parser = argparse.ArgumentParser(
        description="Generate publication-oriented trust figures for Manuscript #3."
    )
    parser.add_argument("--output-root", default=None)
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
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    OUTPUT_DPI = int(args.dpi)

    root = (
        Path(args.output_root)
        if args.output_root
        else Path(__file__).resolve().parent.parent / "docs" / "images"
    )
    params = ModelParams()

    # Figure 1 is scenario-independent.
    figure_dir = root / "figures"
    plot_model_architecture(figure_dir / "fig1_model_and_service_scoped_trust_architecture.png")

    for scenario in args.scenarios:
        population = build_model_population(
            scenario=scenario,
            n_devices=args.n_devices,
            n_components=args.n_components,
            params=params,
            seed=args.seed,
            n_steps=args.n_steps,
        )
        path_rows = _path_table(population)
        output_dir = root / scenario / "manuscript"

        print(f"\n[{scenario}]")
        for row in path_rows:
            print(
                f"  {row['label']:28s} n={row['count']:4d}  "
                f"T_H={row['T_H']:.3f}  T_V={row['T_V']:.3f}  "
                f"T_J={row['T_J']:.3f}  totalΔT_J={row['total_effect_J']:.4f}"
            )

        plot_exposure_and_component_effects(
            population,
            path_rows,
            output_dir / "fig2_infrastructure_exposure_and_component_effects.png",
        )
        plot_path_signature_trust(
            population,
            path_rows,
            output_dir / "fig3_path_signature_trust_composition.png",
        )

    print("\nAll publication-oriented trust figures generated.")


if __name__ == "__main__":
    main()