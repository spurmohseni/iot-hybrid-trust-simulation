"""Hierarchical trust views for Manuscript #3.

The device-by-device heatmap is useful for a quick similarity scan, but it is
not a good model diagram: it is symmetric, it hides the infrastructure layer
that produced a score, and it does not show which layer limits final trust.

This script provides complementary, non-symmetric views that preserve the
model's hierarchy:

    devices -> service paths -> infrastructure layers -> T_V -> T_J

and the separate horizontal channel T_H.

Views generated
===============
1. ``layer_effect_on_final_trust.png``
   Single-layer bottleneck attribution: how much T_J would increase if the
   bottleneck layer(s) on each device's service path were restored.

2. ``layer_group_effect_heatmap.png``
   Compact, non-symmetric matrix: rows are infrastructure layers, columns are
   device/path groups.  Left panel: mean component trust per layer.  Right
   panel: mean bottleneck effect on T_J.  There is no diagonal redundancy.

3. ``layer_profiles_parallel.png``
   Parallel coordinates: each line is a device (sample) or group mean across
   Radio, MEC, WAN, Cloud, T_V, T_H, T_J.  The bottleneck layer is marked.
   This shows the per-node layer profile and the final trust in one view.

4. ``exposure_bipartite.png``
   Bipartite graph: device groups on the left, infrastructure components on
   the right.  Edge width is the number of exposed devices; node color is the
   component state.  This shows which layer/component affects which group.

5. ``trust_composition_stack.png``
   Stacked bars per device group: horizontal contribution beta*T_H and
   vertical contribution (1-beta)*T_V.  The bar height is T_J.

All views reuse the formal model population from
``visualization/generate_reference_diagrams.py``; they do not introduce a
second model.  The counterfactual attribution is defined as follows.

For a device d with path components c in C_d and component trust z_c:

    T_V(d) = min_{c in C_d} z_c

Let B_d be the set of bottleneck components (those attaining the minimum).
If all bottleneck components were restored to the healthy utility u_H = 0.95,
the maximum achievable vertical trust would be u_H.  The total improvement is

    Delta_V(d) = u_H - T_V(d)

and it is shared equally among the bottleneck components:

    effect_d(c) = Delta_V(d) / |B_d|   if c in B_d, else 0.

The effect on final trust is

    effect_J(d, c) = (1 - beta) * effect_d(c).

This is a bottleneck attribution, not a Shapley value.  It is appropriate for
the AND/bottleneck requirement factor used by the ideal reference model; if
the final model uses OR/k-of-n/weighted factors, the attribution must be
recomputed for that factor.

Usage
=====
    python visualization/generate_hierarchical_trust_views.py
    python visualization/generate_hierarchical_trust_views.py --n-devices 200 --scenarios S3_JointTrust --dpi 150

Default output: docs/images/<scenario>/hierarchical/
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath

try:
    from visualization.generate_reference_diagrams import (
        DEVICE_COLORS,
        INFRA_COLORS,
        LAYER_ORDER,
        ModelParams,
        SCENARIO_PROFILES,
        build_model_population,
    )
except ImportError:  # running from inside visualization/
    from generate_reference_diagrams import (  # type: ignore
        DEVICE_COLORS,
        INFRA_COLORS,
        LAYER_ORDER,
        ModelParams,
        SCENARIO_PROFILES,
        build_model_population,
    )


LAYERS = ("radio", "mec", "wan", "cloud")
LAYER_LABELS = {
    "radio": "Radio",
    "mec": "MEC",
    "wan": "WAN",
    "cloud": "Cloud",
}
GROUP_LABELS = {
    ("normal", "normal"): "N-dev / N-inf",
    ("normal", "failed"): "N-dev / F-inf",
    ("malfunctioning", "normal"): "M-dev / N-inf",
    ("malfunctioning", "failed"): "M-dev / F-inf",
    ("adversary", "normal"): "A-dev / N-inf",
    ("adversary", "failed"): "A-dev / F-inf",
}
OUTPUT_DPI = 300


# ---------------------------------------------------------------------------
# Model-derived tables
# ---------------------------------------------------------------------------
def _component_lookup(population) -> Dict[Tuple[str, int], int]:
    return {
        (layer, index): position
        for position, (layer, index) in enumerate(population.ordered_components)
    }


def _layer_values(population) -> np.ndarray:
    """Per-device, per-layer minimum component trust on the service path.

    Not-applicable layers are NaN.  The minimum over a device's row equals the
    population's T_V (the AND/bottleneck requirement factor).
    """
    lookup = _component_lookup(population)
    values = np.full((population.n_devices, len(LAYERS)), np.nan, dtype=float)

    for device, path in enumerate(population.path_components):
        for layer_position, layer in enumerate(LAYERS):
            component_values = [
                float(population.component_trust[lookup[(item_layer, item_index)]])
                for item_layer, item_index, _weight in path
                if item_layer == layer
            ]
            if component_values:
                values[device, layer_position] = min(component_values)
    return values


def _layer_effects(population, layer_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bottleneck attribution of the vertical trust.

    Returns ``(effect, T_V)`` where ``effect[d, l]`` is the share of
    ``u_H - T_V(d)`` attributed to layer ``l`` and ``T_V(d)`` is the observed
    bottleneck value.
    """
    n_devices = population.n_devices
    n_layers = len(LAYERS)
    effect = np.zeros((n_devices, n_layers), dtype=float)
    vertical = np.zeros(n_devices, dtype=float)
    healthy_utility = ModelParams().component_healthy

    for device, path in enumerate(population.path_components):
        if not path:
            vertical[device] = 1.0
            continue

        values = layer_values[device]
        valid = ~np.isnan(values)
        if not valid.any():
            vertical[device] = 1.0
            continue

        minimum = float(np.min(values[valid]))
        vertical[device] = minimum

        bottleneck = valid & np.isclose(values, minimum, atol=1e-9)
        n_bottleneck = int(bottleneck.sum())
        if n_bottleneck == 0:
            continue

        total_improvement = max(0.0, healthy_utility - minimum)
        effect[device, bottleneck] = total_improvement / n_bottleneck

    return effect, vertical


def _single_layer_effects(
    population, layer_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Immediate effect of restoring one layer at a time.

    ``effect_single[d, l] = T_V(if layer l is healthy, others fixed) - T_V(d)``.

    This is the causal effect of repairing layer ``l`` alone.  It can be zero
    for a non-bottleneck layer because another layer still limits the path.
    The bottleneck attribution in :func:`_layer_effects` distributes the total
    improvement across the limiting layers instead.
    """
    lookup = _component_lookup(population)
    n_devices = population.n_devices
    n_layers = len(LAYERS)
    effect = np.zeros((n_devices, n_layers), dtype=float)
    vertical = np.zeros(n_devices, dtype=float)
    healthy_utility = ModelParams().component_healthy

    for device, path in enumerate(population.path_components):
        if not path:
            vertical[device] = 1.0
            continue

        values = layer_values[device]
        valid = ~np.isnan(values)
        if not valid.any():
            vertical[device] = 1.0
            continue

        observed = float(np.min(values[valid]))
        vertical[device] = observed

        for layer_index, layer in enumerate(LAYERS):
            if not valid[layer_index]:
                continue
            counterfactual = [
                healthy_utility
                if item_layer == layer
                else float(population.component_trust[lookup[(item_layer, item_index)]])
                for item_layer, item_index, _weight in path
            ]
            effect[device, layer_index] = max(
                0.0, float(min(counterfactual)) - observed
            )

    return effect, vertical


def _groups(population) -> List[Tuple[str, str, np.ndarray]]:
    """Contiguous device groups in presentation order."""
    groups: List[Tuple[str, str, np.ndarray]] = []
    for start, end, device_type, infra_type in population.group_bounds:
        groups.append(
            (
                device_type,
                infra_type,
                np.arange(start, end, dtype=int),
            )
        )
    return groups


def _group_label(device_type: str, infra_type: str) -> str:
    return GROUP_LABELS.get(
        (device_type, infra_type), f"{device_type}/{infra_type}"
    )


def _safe_nanmean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=OUTPUT_DPI, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close(figure)


# ---------------------------------------------------------------------------
# 1. Layer effect bars
# ---------------------------------------------------------------------------
def plot_layer_effect_bars(
    population,
    effect_J: np.ndarray,
    groups: Sequence[Tuple[str, str, np.ndarray]],
    save_path: Path,
) -> None:
    n_groups = len(groups)
    n_layers = len(LAYERS)
    x = np.arange(n_layers, dtype=float)
    width = 0.72 / max(1, n_groups)

    # Wider figure for more groups to prevent bar/text overlap
    fig_width = max(10, 2.2 * n_groups)
    figure, ax = plt.subplots(figsize=(fig_width, 6.2))
    for group_index, (device_type, infra_type, indices) in enumerate(groups):
        means = [
            float(effect_J[indices, layer_index].mean())
            for layer_index in range(n_layers)
        ]
        positions = x + (group_index - (n_groups - 1) / 2.0) * width
        bars = ax.bar(
            positions,
            means,
            width=width,
            label=_group_label(device_type, infra_type),
            color=DEVICE_COLORS.get(device_type, "#666666"),
            edgecolor=INFRA_COLORS.get(infra_type, "black"),
            linewidth=0.8,
            alpha=0.9,
            zorder=3,
        )
        for bar, value in zip(bars, means):
            if value > 0.001:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    value + 0.004,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                    zorder=4,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([LAYER_LABELS[layer] for layer in LAYERS], fontsize=10)
    ax.set_ylabel("Mean ΔT_J if bottleneck layer restored", fontsize=10)
    ax.set_xlabel("Infrastructure layer on the device's service path", fontsize=10)
    ax.set_title(
        "Immediate single-layer effect on final trust\n"
        "Repair one layer at a time, other layers fixed; "
        "bottleneck-share attribution is in the heatmap",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(
        title="Device / path group",
        fontsize=7.5,
        title_fontsize=8.5,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
    )

    # Annotate groups with no infrastructure effect (e.g., S1).
    finite = effect_J[np.isfinite(effect_J)]
    if finite.size and float(np.max(finite)) < 1e-6:
        ax.text(
            0.5,
            0.42,
            "No infrastructure effect: all path components are healthy\n"
            "(S1 behaviour-only ideal)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
        )

    figure.tight_layout(rect=(0, 0, 0.97, 1.0))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# 2. Layer x group heatmap (non-symmetric)
# ---------------------------------------------------------------------------
def plot_layer_group_heatmap(
    population,
    layer_values: np.ndarray,
    effect_single_J: np.ndarray,
    effect_bottleneck_J: np.ndarray,
    groups: Sequence[Tuple[str, str, np.ndarray]],
    save_path: Path,
) -> None:
    n_groups = len(groups)
    n_layers = len(LAYERS)

    mean_trust = np.full((n_layers, n_groups), np.nan, dtype=float)
    mean_single = np.zeros((n_layers, n_groups), dtype=float)
    mean_bottleneck = np.zeros((n_layers, n_groups), dtype=float)
    for group_index, (_device_type, _infra_type, indices) in enumerate(groups):
        for layer_index in range(n_layers):
            values = layer_values[indices, layer_index]
            if np.isfinite(values).any():
                mean_trust[layer_index, group_index] = float(np.nanmean(values))
            mean_single[layer_index, group_index] = float(
                effect_single_J[indices, layer_index].mean()
            )
            mean_bottleneck[layer_index, group_index] = float(
                effect_bottleneck_J[indices, layer_index].mean()
            )

    labels = [
        _group_label(device_type, infra_type)
        for device_type, infra_type, _ in groups
    ]

    figure, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    panels = (
        (
            axes[0],
            mean_trust,
            "Mean layer trust",
            "RdYlGn",
            0.0,
            1.0,
            "Mean component trust",
        ),
        (
            axes[1],
            mean_single,
            "Immediate single-layer effect",
            "RdBu_r",
            0.0,
            max(0.001, float(np.max(mean_single))),
            "Mean ΔT_J (repair one layer)",
        ),
        (
            axes[2],
            mean_bottleneck,
            "Bottleneck-share effect",
            "Blues",
            0.0,
            max(0.001, float(np.max(mean_bottleneck))),
            "Mean ΔT_J (share of total drop)",
        ),
    )

    for ax, matrix, title, cmap, vmin, vmax, label in panels:
        masked = np.ma.masked_invalid(matrix)
        image = ax.imshow(
            masked,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            interpolation="nearest",
        )
        cbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(label, fontsize=9)
        cbar.ax.tick_params(labelsize=8)

        ax.set_xticks(range(n_groups))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
        ax.set_yticks(range(n_layers))
        ax.set_yticklabels([LAYER_LABELS[layer] for layer in LAYERS], fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        for row in range(n_layers):
            for column in range(n_groups):
                value = matrix[row, column]
                if np.isfinite(value):
                    ax.text(
                        column,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if value > 0.6 * vmax else "black",
                    )
                else:
                    ax.text(
                        column,
                        row,
                        "n/a",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="gray",
                    )

    figure.suptitle(
        "Layer-resolved infrastructure effect (non-symmetric)\n"
        "Rows: infrastructure layers; columns: device/path groups",
        fontsize=11.5,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# 3. Parallel coordinates
# ---------------------------------------------------------------------------
def plot_layer_profiles_parallel(
    population,
    layer_values: np.ndarray,
    groups: Sequence[Tuple[str, str, np.ndarray]],
    save_path: Path,
    max_sample: int = 250,
) -> None:
    axes_labels = [LAYER_LABELS[layer] for layer in LAYERS] + ["T_V", "T_H", "T_J"]
    x = np.arange(len(axes_labels), dtype=float)
    boundary = len(LAYERS) - 0.5

    figure, ax = plt.subplots(figsize=(14, 7))
    rng = np.random.RandomState(20261112)

    # Light sample of individual devices.
    for device in range(population.n_devices):
        if rng.random() > max_sample / max(1, population.n_devices):
            continue
        row = np.concatenate(
            [
                layer_values[device],
                [population.T_V[device], population.T_H[device], population.T_J[device]],
            ]
        )
        ax.plot(
            x,
            row,
            color=DEVICE_COLORS.get(population.device_classes[device], "#666666"),
            alpha=0.05,
            linewidth=0.6,
            zorder=1,
        )

    # Group means, thicker and labelled.
    for group_index, (device_type, infra_type, indices) in enumerate(groups):
        row = np.concatenate(
            [
                _safe_nanmean(layer_values[indices], axis=0),
                [
                    float(population.T_V[indices].mean()),
                    float(population.T_H[indices].mean()),
                    float(population.T_J[indices].mean()),
                ],
            ]
        )
        ax.plot(
            x,
            row,
            color=DEVICE_COLORS.get(device_type, "#666666"),
            linewidth=2.4,
            marker="o",
            markersize=4,
            label=_group_label(device_type, infra_type),
            zorder=3,
        )
        # Mark the bottleneck layer for the group mean.
        layer_means = row[: len(LAYERS)]
        if np.isfinite(layer_means).any():
            bottleneck = int(np.nanargmin(layer_means))
            ax.scatter(
                x[bottleneck],
                layer_means[bottleneck],
                s=100,
                facecolors="none",
                edgecolors="black",
                linewidths=1.5,
                zorder=4,
            )

    ax.axvline(boundary, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(axes_labels, fontsize=9)
    ax.set_xlim(-0.35, len(axes_labels) - 0.65)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Trust / component utility", fontsize=10.5)
    ax.set_title(
        "Layer profiles and final trust\n"
        "Each line: one device sample or group mean; circle marks the bottleneck layer",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(
        title="Device / path group",
        fontsize=7.5,
        title_fontsize=8.5,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )

    figure.tight_layout(rect=(0, 0, 0.88, 1.0))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# 4. Bipartite exposure
# ---------------------------------------------------------------------------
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


def plot_exposure_bipartite(
    population,
    save_path: Path,
) -> None:
    groups = _groups(population)
    lookup = _component_lookup(population)

    # Exposure count: group x component.
    exposure = np.zeros((len(groups), population.n_components), dtype=float)
    for group_index, (_device_type, _infra_type, indices) in enumerate(groups):
        for device in indices:
            for layer, component, weight in population.path_components[device]:
                column = lookup[(layer, component)]
                exposure[group_index, column] += float(weight)

    # Right nodes grouped by layer.
    right_nodes: List[Tuple[str, int, str, int]] = []
    for layer in LAYERS:
        for position, (item_layer, item_index) in enumerate(
            population.ordered_components
        ):
            if item_layer == layer:
                right_nodes.append((item_layer, item_index, layer, position))

    n_left = len(groups)
    n_right = len(right_nodes)
    left_y = np.linspace(1.0, 0.0, n_left) if n_left > 1 else np.array([0.5])
    right_y = np.linspace(1.0, 0.0, n_right) if n_right > 1 else np.array([0.5])

    figure, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(-0.10, 1.12)
    ax.set_ylim(-0.10, 1.10)
    ax.axis("off")

    # Layer bands on the right.
    for layer in LAYERS:
        positions = [
            pos
            for node_index, (_item_layer, _item_index, item_layer, pos) in enumerate(
                right_nodes
            )
            if item_layer == layer
        ]
        if not positions:
            continue
        y_values = [right_y[pos] for pos in positions]
        ax.axhspan(
            min(y_values) - 0.02,
            max(y_values) + 0.02,
            xmin=0.76,
            xmax=1.0,
            color=f"C{LAYERS.index(layer)}",
            alpha=0.08,
            zorder=0,
        )
        ax.text(
            1.055,
            float(np.mean(y_values)),
            LAYER_LABELS[layer],
            rotation=90,
            va="center",
            ha="left",
            fontsize=9,
            color=f"C{LAYERS.index(layer)}",
            fontweight="bold",
        )

    max_exposure = max(1.0, float(exposure.max()))
    for group_index, (device_type, infra_type, _indices) in enumerate(groups):
        y_left = left_y[group_index]
        ax.scatter(
            0.0,
            y_left,
            s=300,
            color=DEVICE_COLORS.get(device_type, "#666666"),
            edgecolor=INFRA_COLORS.get(infra_type, "black"),
            linewidth=1.5,
            zorder=3,
        )
        ax.text(
            -0.045,
            y_left,
            _group_label(device_type, infra_type),
            ha="right",
            va="center",
            fontsize=8.5,
        )

        for node_index, (_item_layer, _item_index, item_layer, position) in enumerate(
            right_nodes
        ):
            value = exposure[group_index, position]
            if value <= 0:
                continue
            width = 0.5 + 5.0 * (value / max_exposure)
            alpha = 0.18 + 0.55 * (value / max_exposure)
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
                (0.76, right_y[position]),
                color=color,
                width=width,
                alpha=alpha,
            )

    for node_index, (item_layer, item_index, layer, position) in enumerate(
        right_nodes
    ):
        state = population.component_states[position]
        color = (
            "#2ca02c"
            if state == "healthy"
            else "#ff7f0e"
            if state == "degraded"
            else "#d62728"
        )
        ax.scatter(
            0.78,
            right_y[node_index],
            s=120,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )
        ax.text(
            0.80,
            right_y[node_index],
            f"{item_layer[:3]}{item_index}",
            ha="left",
            va="center",
            fontsize=6.5,
        )

    ax.text(
        0.0,
        1.065,
        "Device / path groups",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        0.78,
        1.065,
        "Infrastructure components (grouped by layer)",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_title(
        "Service-path exposure: which components affect which device groups\n"
        "Edge width = exposed dependency weight; node color = component state",
        fontsize=11.5,
        fontweight="bold",
        pad=20,
    )

    legend_elements = [
        Patch(facecolor="#2ca02c", edgecolor="black", label="Healthy"),
        Patch(facecolor="#ff7f0e", edgecolor="black", label="Degraded"),
        Patch(facecolor="#d62728", edgecolor="black", label="Failed"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="lower left",
        frameon=False,
        fontsize=8,
        title="Component state",
        title_fontsize=9,
    )

    figure.tight_layout(rect=(0, 0, 0.94, 1.0))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# 5. Trust composition stack
# ---------------------------------------------------------------------------
def plot_trust_composition_stack(
    population,
    groups: Sequence[Tuple[str, str, np.ndarray]],
    save_path: Path,
) -> None:
    beta = ModelParams().beta
    labels = [_group_label(device_type, infra_type) for device_type, infra_type, _ in groups]
    horizontal = [
        float(beta * population.T_H[indices].mean()) for _, _, indices in groups
    ]
    vertical = [
        float((1.0 - beta) * population.T_V[indices].mean())
        for _, _, indices in groups
    ]
    totals = [h + v for h, v in zip(horizontal, vertical)]

    x = np.arange(len(groups), dtype=float)
    figure, ax = plt.subplots(figsize=(max(9, 1.6 * len(groups)), 6))
    ax.bar(
        x,
        horizontal,
        width=0.62,
        color="#1f77b4",
        label=f"Horizontal contribution  β·T_H  (β={beta:.4f})",
    )
    ax.bar(
        x,
        vertical,
        width=0.62,
        bottom=horizontal,
        color="#ff7f0e",
        label="Vertical contribution  (1−β)·T_V",
    )
    for index, total in enumerate(totals):
        ax.text(
            index,
            total + 0.015,
            f"T_J={total:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean trust contribution", fontsize=10.5)
    ax.set_xlabel("Device / path group", fontsize=10.5)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(
        "Final trust composition by device/path group\n"
        "Horizontal behavioural trust vs vertical service-trust contribution",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    figure.tight_layout(rect=(0, 0, 0.98, 1.0))
    _save(figure, save_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    global OUTPUT_DPI

    parser = argparse.ArgumentParser(
        description=(
            "Generate hierarchical, non-symmetric trust views from the formal "
            "model population."
        )
    )
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--n-devices", type=int, default=1000)
    parser.add_argument("--n-components", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    OUTPUT_DPI = int(args.dpi)

    root = (
        Path(args.output_root)
        if args.output_root
        else Path(__file__).resolve().parent.parent / "docs" / "images"
    )
    params = ModelParams()

    scenarios = list(SCENARIO_PROFILES.keys())

    for scenario in scenarios:
        scenario_params = (
            replace(params, component_noise=0.0)
            if scenario == "S1_HorizontalOnly"
            else params
        )
        population = build_model_population(
            scenario=scenario,
            n_devices=args.n_devices,
            n_components=args.n_components,
            params=scenario_params,
            seed=args.seed,
            n_steps=args.n_steps,
        )

        layer_values = _layer_values(population)
        effect_bottleneck, vertical = _layer_effects(population, layer_values)
        effect_single, _ = _single_layer_effects(population, layer_values)

        # Verify that the layer table matches the population's vertical trust.
        max_difference = float(np.max(np.abs(vertical - population.T_V)))
        if max_difference > 1e-8:
            warnings.warn(
                f"{scenario}: layer-table T_V differs from population T_V by "
                f"{max_difference:.3e}"
            )
        effect_single_J = (1.0 - params.beta) * effect_single
        effect_bottleneck_J = (1.0 - params.beta) * effect_bottleneck
        groups = _groups(population)
        output_dir = root / scenario / "hierarchical"

        print(f"\n[{scenario}]")
        print(
            f"  groups: {[_group_label(d, i) for d, i, _ in groups]}; "
            f"max |T_V(layer table) - T_V(population)| = {max_difference:.2e}"
        )
        for layer_index, layer in enumerate(LAYERS):
            print(
                f"  {LAYER_LABELS[layer]:6s}: "
                f"single-layer ΔT_J = {float(effect_single_J[:, layer_index].mean()):.4f}; "
                f"bottleneck ΔT_J = {float(effect_bottleneck_J[:, layer_index].mean()):.4f}"
            )

        plot_layer_effect_bars(
            population,
            effect_single_J,
            groups,
            output_dir / "layer_effect_on_final_trust.png",
        )
        plot_layer_group_heatmap(
            population,
            layer_values,
            effect_single_J,
            effect_bottleneck_J,
            groups,
            output_dir / "layer_group_effect_heatmap.png",
        )
        plot_layer_profiles_parallel(
            population,
            layer_values,
            groups,
            output_dir / "layer_profiles_parallel.png",
        )
        plot_exposure_bipartite(population, output_dir / "exposure_bipartite.png")
        plot_trust_composition_stack(
            population,
            groups,
            output_dir / "trust_composition_stack.png",
        )

    print("\nAll hierarchical trust views generated.")


if __name__ == "__main__":
    main()