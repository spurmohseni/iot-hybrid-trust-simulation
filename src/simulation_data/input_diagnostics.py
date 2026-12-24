"""Generate reproducible diagnostics for the existing S2 input generators."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import scipy
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import SimulationConfig
from simulation_data.copula_data_generator import TrueCopulaDataGenerator
from simulation_scenarios.vertical_only import VerticalOnlySimulation


DEVICE_FEATURES = {
    "trust_level": "Device trust",
    "latency_ms": "Latency (ms)",
    "reliability": "Reliability",
    "signal_strength_dbm": "Signal strength (dBm)",
}
LAYER_ORDER = ["MEC", "Cloud", "Radio", "WAN"]
LAYER_COLORS = {
    "MEC": "#4c78a8",
    "Cloud": "#f58518",
    "Radio": "#54a24b",
    "WAN": "#b279a2",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _device_reference_samples(
    generator: TrueCopulaDataGenerator, count: int = 20_000
) -> pd.DataFrame:
    """Apply the generator's configured marginal transforms to uniform quantiles."""
    config = generator.copula_config
    uniform = (np.arange(count, dtype=float) + 0.5) / count
    return pd.DataFrame(
        {
            "trust_level": generator._transform_to_beta(
                uniform,
                config["device_trust"]["alpha"],
                config["device_trust"]["beta"],
                config["device_trust"]["scale_min"],
                config["device_trust"]["scale_max"],
            ),
            "latency_ms": generator._transform_to_lognormal(
                uniform,
                config["device_latency"]["mu"],
                config["device_latency"]["sigma"],
                config["device_latency"]["clip_min"],
                config["device_latency"]["clip_max"],
            ),
            "reliability": generator._transform_to_normal(
                uniform,
                config["device_reliability"]["mu"],
                config["device_reliability"]["sigma"],
                config["device_reliability"]["clip_min"],
                config["device_reliability"]["clip_max"],
            ),
            "signal_strength_dbm": generator._transform_to_normal(
                uniform,
                config["device_signal_strength"]["mu"],
                config["device_signal_strength"]["sigma"],
                config["device_signal_strength"]["clip_min"],
                config["device_signal_strength"]["clip_max"],
            ),
        }
    )


def _flatten_infrastructure(
    infrastructure: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    layer_keys = {
        "MEC": "mec_servers",
        "Cloud": "cloud_servers",
        "Radio": "radio_nodes",
        "WAN": "wan_nodes",
    }
    rows = []
    for layer, key in layer_keys.items():
        rows.extend({"layer": layer, **component} for component in infrastructure[key])
    return pd.DataFrame(rows)


def _draw_device_pairplot(device_data: pd.DataFrame, output_path: Path) -> None:
    features = device_data[list(DEVICE_FEATURES)].rename(columns=DEVICE_FEATURES)
    grid = sns.pairplot(
        features,
        corner=False,
        diag_kind="hist",
        plot_kws={"alpha": 0.35, "s": 12, "edgecolor": "none"},
        diag_kws={"bins": 30, "color": "#4c78a8"},
    )
    grid.fig.suptitle(
        "S2 generated device inputs: pairwise feature diagnostics\n"
        "(copula-generated sample; no device-class labels)",
        y=1.02,
        fontsize=14,
    )
    grid.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(grid.fig)


def _draw_marginal_diagnostics(
    actual: pd.DataFrame, reference: pd.DataFrame, output_path: Path
) -> dict[str, dict[str, float]]:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    summaries: dict[str, dict[str, float]] = {}
    for ax, (field, label) in zip(axes.flat, DEVICE_FEATURES.items()):
        observed = actual[field].to_numpy(dtype=float)
        expected = reference[field].to_numpy(dtype=float)
        sns.histplot(
            observed,
            stat="density",
            bins=30,
            color="#4c78a8",
            alpha=0.45,
            ax=ax,
            label="Generated sample",
        )
        sns.kdeplot(
            expected,
            color="#e45756",
            linewidth=2,
            ax=ax,
            label="Configured marginal transform",
        )
        ks_distance = float(stats.ks_2samp(observed, expected).statistic)
        bounds = _feature_bounds(field)
        boundary_mass = {
            "lower_pct": float(np.mean(np.isclose(observed, bounds[0])) * 100),
            "upper_pct": float(np.mean(np.isclose(observed, bounds[1])) * 100),
        }
        summaries[field] = {
            "count": int(observed.size),
            "mean": float(np.mean(observed)),
            "std": float(np.std(observed)),
            "min": float(np.min(observed)),
            "median": float(np.median(observed)),
            "max": float(np.max(observed)),
            "ks_distance_vs_configured_transform": ks_distance,
            **boundary_mass,
        }
        ax.set_title(
            f"{label}\nKS distance={ks_distance:.3f}; "
            f"at limits={boundary_mass['lower_pct'] + boundary_mass['upper_pct']:.2f}%"
        )
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "Generated device marginals vs configured generator transforms",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return summaries


def _feature_bounds(field: str) -> tuple[float, float]:
    if field == "trust_level":
        return 0.3, 0.9
    if field == "latency_ms":
        return 10.0, 200.0
    if field == "reliability":
        return 0.5, 1.0
    return -90.0, -40.0


def _draw_rank_correlations(
    observed: pd.DataFrame,
    generator: TrueCopulaDataGenerator,
    output_path: Path,
) -> tuple[pd.DataFrame, float]:
    latent_target = generator._create_correlation_matrix()
    implied_target = (6 / np.pi) * np.arcsin(latent_target / 2)
    observed_rank = observed[list(DEVICE_FEATURES)].corr(method="spearman").to_numpy()
    residual = observed_rank - implied_target
    labels = [DEVICE_FEATURES[key] for key in DEVICE_FEATURES]
    target_frame = pd.DataFrame(implied_target, index=labels, columns=labels)
    observed_frame = pd.DataFrame(observed_rank, index=labels, columns=labels)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, matrix, title in (
        (axes[0], target_frame, "Implied Gaussian-copula Spearman target"),
        (axes[1], observed_frame, "Observed sample Spearman correlation"),
    ):
        sns.heatmap(
            matrix,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            cbar_kws={"label": "Spearman correlation"},
        )
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(
        "Copula dependence check (latent Gaussian targets converted to rank scale)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for i, row_key in enumerate(DEVICE_FEATURES):
        for j in range(i + 1, len(DEVICE_FEATURES)):
            col_key = list(DEVICE_FEATURES)[j]
            rows.append(
                {
                    "variable_1": row_key,
                    "variable_2": col_key,
                    "latent_gaussian_rho": float(latent_target[i, j]),
                    "implied_spearman_target": float(implied_target[i, j]),
                    "observed_spearman": float(observed_rank[i, j]),
                    "residual_observed_minus_target": float(residual[i, j]),
                }
            )
    return pd.DataFrame(rows), float(np.max(np.abs(residual)))


def _draw_infrastructure_figures(
    infrastructure: pd.DataFrame, image_dir: Path
) -> dict[str, Any]:
    trust = infrastructure[["layer", "trust_level"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=trust,
        x="layer",
        y="trust_level",
        order=LAYER_ORDER,
        hue="layer",
        palette=LAYER_COLORS,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=trust,
        x="layer",
        y="trust_level",
        order=LAYER_ORDER,
        color="#222222",
        alpha=0.55,
        size=3,
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_title("Infrastructure trust values from the actual S2 generator")
    ax.set_xlabel("Infrastructure layer")
    ax.set_ylabel("Generated component trust")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(image_dir / "infrastructure_trust_by_layer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    numeric_fields = [
        column
        for column in infrastructure.select_dtypes(include=[np.number]).columns
        if column != "device_index"
    ]
    columns = 3
    rows = int(np.ceil(len(numeric_fields) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows), squeeze=False)
    for ax, field in zip(axes.flat, numeric_fields):
        values = infrastructure[["layer", field]].dropna()
        present_layers = [layer for layer in LAYER_ORDER if layer in values["layer"].unique()]
        sns.boxplot(
            data=values,
            x="layer",
            y=field,
            order=present_layers,
            hue="layer",
            palette=LAYER_COLORS,
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=values,
            x="layer",
            y=field,
            order=present_layers,
            color="#222222",
            alpha=0.55,
            size=3,
            ax=ax,
        )
        ax.set_title(f"{field} (observed components={len(values)})")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
    for ax in axes.flat[len(numeric_fields):]:
        ax.set_visible(False)
    fig.suptitle(
        "Actual S2 infrastructure-generator attributes\n"
        "(independent uniform marginals; panels use native units)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(
        image_dir / "infrastructure_attribute_distributions.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    summaries = {}
    for field in numeric_fields:
        summaries[field] = {}
        for layer in LAYER_ORDER:
            values = infrastructure.loc[
                infrastructure["layer"] == layer, field
            ].dropna()
            if values.empty:
                continue
            summaries[field][layer] = {
                "count": int(values.size),
                "min": float(values.min()),
                "median": float(values.median()),
                "max": float(values.max()),
            }
    return summaries


def _draw_service_quality(
    service_quality: pd.DataFrame, image_dir: Path
) -> dict[str, Any]:
    fields = {
        "latency": ("Latency (ms)", stats.expon(loc=10, scale=50)),
        "availability": ("Availability", stats.beta(a=2, b=0.5)),
        "throughput": ("Throughput", stats.gamma(a=2, scale=50)),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    summary = {}
    for ax, (field, (label, distribution)) in zip(axes, fields.items()):
        values = service_quality[field].to_numpy(dtype=float)
        sns.histplot(
            values,
            stat="density",
            bins=30,
            color="#4c78a8",
            alpha=0.45,
            ax=ax,
        )
        probabilities = (np.arange(20_000, dtype=float) + 0.5) / 20_000
        reference = distribution.ppf(probabilities)
        sns.kdeplot(
            reference,
            color="#e45756",
            linewidth=2,
            ax=ax,
            label="Configured base distribution (quantile reference)",
        )
        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
        summary[field] = {
            "count": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "median": float(np.median(values)),
            "max": float(values.max()),
        }
    fig.suptitle(
        "S2 baseline service-quality inputs after the scenario's bounds",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        image_dir / "service_quality_baseline_distributions.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    return summary


def generate_input_diagnostics(
    data_dir: Path,
    image_dir: Path,
    seed: int = 113231,
) -> dict[str, Any]:
    """Run the existing S2 input generators and write data, diagnostics, and provenance."""
    data_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    config = SimulationConfig(quick_mode=False, config_profile="manuscript3")
    # Run only the existing S2 input-generation method; no trust computation or simulation loop.
    simulation = VerticalOnlySimulation(config, seed=seed)
    simulation.generate_synthetic_data()
    device_records = simulation.device_data
    infrastructure_records = simulation.infrastructure_data
    service_quality_records = simulation.service_quality_data

    # Reuse the existing copula's transforms and matrix for independent diagnostics.
    generator = TrueCopulaDataGenerator(config, seed=seed)
    malfunctioning_ratio = config.malfunctioning_device_config.get(
        "scenario_overrides", {}
    ).get("S2", {}).get("malfunctioning_ratio", 0.0)
    if int(config.num_devices * malfunctioning_ratio) != 0:
        raise ValueError(
            "This diagnostic reconstructs S2's normal-device input population; "
            f"the active S2 malfunction ratio is {malfunctioning_ratio}."
        )
    num_radio_nodes = simulation.num_radio_nodes

    device_frame = pd.DataFrame(device_records)
    device_frame.to_csv(data_dir / "s2_device_inputs.csv", index=False)
    infrastructure_frame = _flatten_infrastructure(infrastructure_records)
    infrastructure_frame.to_csv(
        data_dir / "s2_infrastructure_inputs.csv", index=False
    )
    service_quality_frame = pd.DataFrame(service_quality_records)
    service_quality_frame.to_csv(
        data_dir / "s2_service_quality_baseline.csv", index=False
    )
    with (data_dir / "s2_infrastructure_inputs.json").open(
        "w", encoding="utf-8"
    ) as file:
        def _json_default(o):
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            return str(o)

        json.dump(infrastructure_records, file, indent=2, default=_json_default)

    features = device_frame[list(DEVICE_FEATURES)].copy()
    reference = _device_reference_samples(generator)
    _draw_device_pairplot(device_frame, image_dir / "trust_factor_pairplot.png")
    marginal_summary = _draw_marginal_diagnostics(
        features, reference, image_dir / "device_marginal_diagnostics.png"
    )
    correlation_summary, max_corr_residual = _draw_rank_correlations(
        features,
        generator,
        image_dir / "device_rank_correlation_diagnostics.png",
    )
    correlation_summary.to_csv(
        data_dir / "device_rank_correlation_comparison.csv", index=False
    )
    infrastructure_summary = _draw_infrastructure_figures(
        infrastructure_frame, image_dir
    )
    service_quality_summary = _draw_service_quality(
        service_quality_frame, image_dir
    )

    config_dir = ROOT_DIR / "conf" / config.config_profile
    config_hashes = {
        name: _sha256(config_dir / name)
        for name in (
            "model_parameters.yaml",
            "deployment_config.yaml",
            "research_parameters.yaml",
        )
    }
    generator_files = {
        name: _sha256(ROOT_DIR / "simulation_data" / name)
        for name in (
            "copula_data_generator.py",
            "infrastructure.py",
            "service_quality.py",
        )
    }
    scenario_source_hash = _sha256(
        ROOT_DIR / "simulation_scenarios" / "vertical_only.py"
    )
    try:
        source_commit = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        source_commit = "unavailable"

    data_files = (
        "s2_device_inputs.csv",
        "s2_infrastructure_inputs.csv",
        "s2_infrastructure_inputs.json",
        "s2_service_quality_baseline.csv",
        "device_rank_correlation_comparison.csv",
    )
    figure_files = sorted(path.name for path in image_dir.glob("*.png"))
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_call_path": "S2 input generation only; no simulation executed",
        "scenario_entry_point": (
            "VerticalOnlySimulation.generate_synthetic_data(); compute_vertical_trust() "
            "and all time-step processing were not called."
        ),
        "reconstruction_status": (
            "Retrospective deterministic reconstruction from current Manuscript 3 "
            "code/configuration; the historical run did not archive these raw inputs."
        ),
        "seed": seed,
        "config_profile": config.config_profile,
        "device_count": config.num_devices,
        "malfunctioning_device_ratio": malfunctioning_ratio,
        "normal_device_count": int(len(simulation.normal_indices)),
        "malfunctioning_device_count": int(len(simulation.malfunctioning_indices)),
        "time_steps_not_generated": config.num_time_steps,
        "infrastructure_counts": {
            "MEC": config.num_mec_servers,
            "Cloud": config.num_cloud_servers,
            "Radio": num_radio_nodes,
            "WAN": config.num_wan_networks,
        },
        "copula_available": bool(generator.copula is not None),
        "device_generation_methods": sorted(
            set(device_frame["generation_method"].astype(str))
        ),
        "class_labels": (
            "Not used in copula plots. S2 has a normal-device population; "
            "device_type is a generated hardware category, not a behavior class."
        ),
        "copula_dependence": {
            "config_scalar_copula_rank_correlation": config.copula_config[
                "copula_rank_correlation"
            ],
            "note": (
                "The active generator uses its hard-coded pairwise latent Gaussian "
                "matrix; the scalar config field is not read when constructing it."
            ),
            "max_abs_observed_spearman_residual_vs_implied_target": max_corr_residual,
        },
        "marginal_summary": marginal_summary,
        "infrastructure_summary": infrastructure_summary,
        "service_quality_baseline_summary": service_quality_summary,
        "service_quality_processing": (
            "Current S2 generation creates baseline QoS, skips malfunction-specific "
            "degradation for its zero-malfunction cohort, then clips latency to "
            "[10, 200], availability to [0.5, 1.0], and throughput to [10, 500]."
        ),
        "source_commit": source_commit,
        "config_sha256": config_hashes,
        "generator_source_sha256": generator_files,
        "scenario_source_sha256": scenario_source_hash,
        "diagnostic_workflow_sha256": _sha256(Path(__file__)),
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
            "synthia": _package_version("synthia"),
        },
        "data_sha256": {
            name: _sha256(data_dir / name) for name in data_files
        },
        "figure_sha256": {
            name: _sha256(image_dir / name) for name in figure_files
        },
    }
    with (data_dir / "input_diagnostics_manifest.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=113231)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT_DIR / "results" / "input_diagnostics" / "M3-14050811-full",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=ROOT_DIR
        / "docs"
        / "images"
        / "simulation"
        / "input_diagnostics"
    )
    args = parser.parse_args()
    result = generate_input_diagnostics(args.data_dir, args.image_dir, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
