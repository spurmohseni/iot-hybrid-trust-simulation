"""Generate an actual-data S2 trust-correlation figure from saved run outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def _numeric_seed(path: Path) -> int:
    return int(path.stem.split("-")[-1])


def _load_matching_seed(version_dir: Path, trust: np.ndarray) -> Tuple[int, dict, dict]:
    candidates = []
    for seed_path in version_dir.glob("seed-*.json"):
        seed_data = _read_json(seed_path)
        metrics = seed_data.get("metrics", {})
        final_mean = metrics.get("final_avg_device_trust")
        if final_mean is not None and np.isclose(
            float(final_mean), float(np.mean(trust[-1])), rtol=0.0, atol=1e-10
        ):
            candidates.append((_numeric_seed(seed_path), seed_data))

    if len(candidates) != 1:
        raise ValueError(
            "Could not uniquely match the saved trust trajectory to a seed "
            f"summary (matched {len(candidates)} summaries)."
        )

    seed, seed_data = candidates[0]
    analysis_path = version_dir / f"analysis_seed-{seed}.json"
    if not analysis_path.is_file():
        raise FileNotFoundError(f"Matching S2 analysis file not found: {analysis_path}")
    analysis = _read_json(analysis_path)
    if int(analysis.get("seed", -1)) != seed:
        raise ValueError(f"Analysis seed does not match trajectory seed {seed}.")
    return seed, seed_data, analysis


def _block_means(correlation: np.ndarray, exposed: np.ndarray) -> np.ndarray:
    groups = [np.flatnonzero(~exposed), np.flatnonzero(exposed)]
    if any(len(group) < 2 for group in groups):
        raise ValueError("Both S2 exposure groups need at least two devices.")

    means = np.empty((2, 2), dtype=float)
    for row, row_group in enumerate(groups):
        for column, column_group in enumerate(groups):
            block = correlation[np.ix_(row_group, column_group)]
            if row == column:
                block = block[~np.eye(len(row_group), dtype=bool)]
            means[row, column] = float(np.mean(block))
    return means


def generate_actual_s2_trust_correlation(
    version_tag: str, repository_root: Path
) -> Path:
    """Create the representative-seed S2 correlation and exposure figure."""
    version_dir = (
        repository_root / "results" / "S2_VerticalOnly" / version_tag
    )
    trace_path = version_dir / "device_trust_evolution.csv"
    if not trace_path.is_file():
        raise FileNotFoundError(f"S2 device-trust trace not found: {trace_path}")

    trust = np.loadtxt(trace_path, delimiter=",", skiprows=1, dtype=float)
    if trust.ndim != 2 or trust.shape[0] < 2 or trust.shape[1] < 2:
        raise ValueError(f"Invalid S2 device-trust trace shape: {trust.shape}")
    if not np.isfinite(trust).all():
        raise ValueError("S2 device-trust trace contains non-finite values.")
    if np.any((trust < 0.0) | (trust > 1.0)):
        raise ValueError("S2 device-trust values fall outside the [0, 1] range.")

    seed, seed_data, analysis = _load_matching_seed(version_dir, trust)
    if seed_data.get("scenario") != "S2_VerticalOnly":
        raise ValueError("Matched seed summary is not an S2 result.")
    if seed_data.get("version") != version_tag:
        raise ValueError("Matched seed summary has a different version tag.")
    num_devices = int(seed_data["metrics"]["num_devices"])
    normal_indices = seed_data.get("normal_indices", [])
    malfunctioning_indices = seed_data.get("malfunctioning_indices", [])
    adversary_indices = seed_data.get("adversary_indices", [])
    if trust.shape[1] != num_devices:
        raise ValueError(
            f"Trace has {trust.shape[1]} devices; seed summary declares {num_devices}."
        )
    if (
        len(normal_indices) != num_devices
        or malfunctioning_indices
        or adversary_indices
    ):
        raise ValueError("S2 actual figure requires an all-normal, non-adversarial seed.")

    exposure_records = analysis.get("failure_exposure")
    if not isinstance(exposure_records, dict):
        raise ValueError("S2 analysis is missing its per-device failure_exposure map.")
    if len(exposure_records) != num_devices:
        raise ValueError(
            f"S2 analysis has {len(exposure_records)} exposure records; "
            f"expected {num_devices}."
        )
    if analysis.get("scenario") != "S2_VerticalOnly":
        raise ValueError("Matched S2 analysis metadata has the wrong scenario.")
    analysis_version = analysis.get("version", "missing")
    if analysis_version not in (version_tag, "unknown", None):
        raise ValueError("Matched S2 analysis metadata has a different version tag.")
    analysis_version_note = ""
    if analysis_version in ("unknown", None, "missing"):
        analysis_version_note = (
            f" The analysis record's embedded version is {analysis_version!r}."
        )
        print(
            "Warning: analysis_seed metadata does not identify version "
            f"{version_tag!r}; matched by scenario, seed, and exact final-trust mean."
        )
    try:
        exposed = np.asarray(
            [bool(exposure_records[str(device)]) for device in range(num_devices)],
            dtype=bool,
        )
    except KeyError as exc:
        raise ValueError(
            f"S2 failure_exposure is missing device {exc.args[0]}."
        ) from exc

    correlation = np.corrcoef(trust.T)
    if not np.isfinite(correlation).all():
        raise ValueError("S2 device correlations are undefined for one or more devices.")
    means = _block_means(correlation, exposed)

    labels = [
        f"No scheduled failure exposure\n(n={int((~exposed).sum())})",
        f">=1 scheduled failure exposure\n(n={int(exposed.sum())})",
    ]
    output_path = (
        repository_root
        / "docs"
        / "images"
        / version_tag
        / "S2_VerticalOnly"
        / "heatmap"
        / "trust_correlation_block_mean.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, (correlation_ax, trajectory_ax) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.35]}
    )
    image = correlation_ax.imshow(
        means, cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest"
    )
    correlation_ax.set_xticks(range(2))
    correlation_ax.set_xticklabels(labels, fontsize=8)
    correlation_ax.set_yticks(range(2))
    correlation_ax.set_yticklabels(labels, fontsize=8)
    correlation_ax.set_title("Mean pairwise trust correlation")
    correlation_ax.set_xlabel("Device path exposure group")
    correlation_ax.set_ylabel("Device path exposure group")
    for row in range(2):
        for column in range(2):
            correlation_ax.text(
                column,
                row,
                f"{means[row, column]:.4f}",
                ha="center",
                va="center",
                color="black",
                fontsize=11,
            )
    colorbar = figure.colorbar(image, ax=correlation_ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Pearson correlation across saved time points")

    time_points = np.arange(trust.shape[0])
    colors = ("#4c72b0", "#c44e52")
    for indices, label, color in zip(
        [np.flatnonzero(~exposed), np.flatnonzero(exposed)], labels, colors
    ):
        group_trust = trust[:, indices]
        mean = group_trust.mean(axis=1)
        std = group_trust.std(axis=1)
        trajectory_ax.plot(time_points, mean, color=color, label=label.replace("\n", " "))
        trajectory_ax.fill_between(
            time_points, mean - std, mean + std, color=color, alpha=0.16
        )

    failure_events = analysis.get("failure_events", [])
    event_steps = sorted(
        {
            int(event["step"])
            for event in failure_events
            if isinstance(event, dict) and "step" in event
        }
    )
    for event_index, step in enumerate(event_steps):
        trajectory_ax.axvline(
            step,
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.3,
            label="Scheduled failure event" if event_index == 0 else None,
        )
    trajectory_ax.set_ylim(0.0, 1.0)
    trajectory_ax.set_xlabel("Saved time point")
    trajectory_ax.set_ylabel("Mean device trust (shading: +/- 1 SD across devices)")
    trajectory_ax.set_title("Observed device trust by path exposure")
    trajectory_ax.grid(True, alpha=0.25)
    trajectory_ax.legend(fontsize=8, frameon=False)

    figure.suptitle(
        f"S2 VerticalOnly actual output ({version_tag}, representative seed {seed})",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.015,
        "All devices are normal. Correlation is descriptive across "
        f"{trust.shape[0]} saved time points; the trajectory is one representative "
        "seed, not a 30-seed device-level estimate. Failure markers show the "
        "saved schedule. Its two exposure groups differ from the ideal figure's "
        f"six device/path-class groups; cell values are not directly comparable."
        f"{analysis_version_note}",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.93))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the actual-data S2 trust-correlation figure."
    )
    parser.add_argument("--version", required=True, help="Results version tag")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root (defaults to the parent of visualization/)",
    )
    args = parser.parse_args()
    print(generate_actual_s2_trust_correlation(args.version, args.root))


if __name__ == "__main__":
    main()
