"""
Helper utilities for managing simulation result artifacts.

This module centralizes logic for version tag handling, summary CSV updates,
JSON result emission, manifest generation, and image copying so that
`run_simulation.py` can focus on orchestration.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - pandas is optional
    pd = None  # type: ignore

from config import SimulationConfig

LOGGER = logging.getLogger(__name__)

SCENARIO_DIR = {
    'S1': 'S1_HorizontalOnly',
    'S2': 'S2_VerticalOnly',
    'S3': 'S3_JointTrust',
    'S4': 'S4_Adversarial',
}


def get_version_tag() -> str:
    """Return the active results version tag."""
    return os.environ.get('SIM_VERSION', os.environ.get('FIG_VERSION', '5.7.04'))


def derive_version_from_export_path(export_results: str) -> Optional[str]:
    """
    Derive a version tag from the --export-results argument.

    Accepts either a bare version string (e.g., "5.8.01") or a path whose last
    component is the version identifier (e.g., "results/tables/5.8.01").
    Returns None when a version cannot be inferred (e.g., empty string or
    root-only paths like "results").
    """
    if not export_results:
        return None
    export_results = export_results.strip()
    if not export_results:
        return None

    candidate = Path(export_results).name
    if candidate.lower() in {'', 'results', 'tables', 'table', 'macros'}:
        return None
    return candidate


def apply_version_overrides(
    export_results: str,
    export_version: Optional[str],
    logger: Optional[logging.Logger] = None,
) -> Optional[str]:
    """
    Update environment variables based on CLI overrides.

    Priority order:
      1. --export-version / --version
      2. --export-results (if it encodes a version)

    Returns the version that ended up being applied, or None if no override
    was detected.
    """
    log = logger or LOGGER

    applied_version = None

    # First consider the --export-results argument.
    version_from_export = derive_version_from_export_path(export_results)
    if version_from_export:
        os.environ['SIM_VERSION'] = version_from_export
        os.environ['FIG_VERSION'] = version_from_export
        log.debug("Derived version tag '%s' from --export-results", version_from_export)
        applied_version = version_from_export
    elif 'SIM_VERSION' not in os.environ and 'FIG_VERSION' not in os.environ:
        log.debug("Using default version tag (no --export-results override detected)")

    # Explicit export version takes priority.
    if export_version:
        os.environ['SIM_VERSION'] = export_version
        os.environ['FIG_VERSION'] = export_version
        log.debug("Using explicit export version '%s'", export_version)
        applied_version = export_version

    return applied_version


def update_summary_csvs(scenario_code: str, logger: Optional[logging.Logger] = None) -> None:
    """Automatically update summary CSVs after each simulation run."""
    log = logger or LOGGER
    try:
        version = get_version_tag()
        log.info("Updating summary CSVs for %s (version %s)...", scenario_code, version)

        subprocess.run(
            [sys.executable, 'analysis/export_latex_tables.py', '--version', version],
            check=False,
            capture_output=True,
        )
        log.debug("Summary CSVs updated for %s", scenario_code)
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Failed to update summary CSVs for %s: %s", scenario_code, exc)


def _safe_float(value, default=0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _joint_alpha_component() -> str:
    """Format the JOINT_ALPHA environment value for JSON emission."""
    raw = os.environ.get('JOINT_ALPHA')
    try:
        value = float(raw) if raw is not None else 0.6
    except Exception:
        value = 0.6
    return f"joint_alpha_{value:.2f}"


def emit_run_json(scenario_code: str, config: SimulationConfig, logger: Optional[logging.Logger] = None) -> None:
    """Emit a per-run JSON file with key metrics."""
    log = logger or LOGGER
    try:
        version = get_version_tag()
        scenario_dir = SCENARIO_DIR.get(scenario_code)
        if not scenario_dir:
            log.warning("Unknown scenario code for JSON emit: %s", scenario_code)
            return
        res_dir = Path('results') / scenario_dir
        summary_csv = res_dir / 'simulation_summary.csv'
        metrics = {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'detection_rate': 0.0,
            'final_trust_mean': 0.0,
            'final_trust_ci95': [0.0, 0.0],
            'time_to_detection_mean': 0.0,
            'auc_pr': 0.0,
            'auc_roc': 0.0,
        }
        if pd is not None and summary_csv.exists():
            try:
                df = pd.read_csv(summary_csv)
                row = df.iloc[0]
                if 'final_avg_joint' in df.columns:
                    metrics['final_trust_mean'] = _safe_float(row.get('final_avg_joint'), 0.0)
                elif 'final_avg_device_trust' in df.columns:
                    metrics['final_trust_mean'] = _safe_float(row.get('final_avg_device_trust'), 0.0)
                elif 'normal_trust_avg' in df.columns:
                    metrics['final_trust_mean'] = _safe_float(row.get('normal_trust_avg'), 0.0)
                elif 'final_trust' in df.columns:
                    metrics['final_trust_mean'] = _safe_float(row.get('final_trust'), 0.0)
                elif 'avg_trust_final' in df.columns:
                    metrics['final_trust_mean'] = _safe_float(row.get('avg_trust_final'), 0.0)
                if 'detection_rate' in df.columns:
                    metrics['detection_rate'] = _safe_float(row.get('detection_rate'), 0.0)
                if 'detection_precision' in df.columns:
                    metrics['precision'] = _safe_float(row.get('detection_precision'), 0.0)
                elif 'precision' in df.columns:
                    metrics['precision'] = _safe_float(row.get('precision'), 0.0)
                if 'detection_recall' in df.columns:
                    metrics['recall'] = _safe_float(row.get('detection_recall'), 0.0)
                elif 'recall' in df.columns:
                    metrics['recall'] = _safe_float(row.get('recall'), 0.0)
                if 'detection_f1_score' in df.columns:
                    metrics['f1'] = _safe_float(row.get('detection_f1_score'), 0.0)
                elif 'f1' in df.columns:
                    metrics['f1'] = _safe_float(row.get('f1'), 0.0)
                for key in ('time_to_detection_mean', 'auc_pr', 'auc_roc'):
                    if key in df.columns:
                        metrics[key] = _safe_float(row.get(key), 0.0)
                for key in ('vertical_trust_drop_pct', 'recovery_time_steps'):
                    if key in df.columns:
                        metrics[key] = _safe_float(row.get(key), 0.0)
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("Failed to parse %s: %s", summary_csv, exc)

        seed = int(time.time()) % 1_000_000
        output = {
            'scenario': scenario_code,
            'seed': seed,
            'version': version,
            'config': {
                'devices': config.num_devices,
                'time_steps': config.num_time_steps,
                'adversary_ratio': config.adversary_ratio,
                'mec': config.num_mec_servers,
                'cloud': config.num_cloud_servers,
                'radio': 15,
                'wan': config.num_wan_networks,
            },
            'metrics': metrics,
            'trust_stats': {
                'horizontal_var': 0.0,
                'vertical_var': 0.0,
                'joint_var': 0.0,
                'h_v_correlation_mean': 0.0,
                'h_v_correlation_std': 0.0,
            },
            'qos_correlations': {
                'latency': 0.0,
                'availability': 0.0,
                'throughput': 0.0,
            },
            'events': {
                'failures': [],
                'attacks': [],
            },
            'components': {
                'active': (
                    ['CRF_horizontal'] if scenario_code == 'S1' else
                    ['FG_vertical'] if scenario_code == 'S2' else
                    [
                        'CRF_horizontal',
                        'FG_vertical',
                        _joint_alpha_component(),
                    ] if scenario_code == 'S3' else
                    ['CRF_horizontal', 'FG_vertical', 'adversarial_scenarios']
                )
            },
            'artifacts': {
                'figures_dir': f"docs/images/{version}/{scenario_dir}/",
                'tables_dir': f"results/tables/{version}/",
            },
        }

        out_dir = res_dir / version
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"seed-{seed}.json"
        with out_path.open('w', encoding='utf-8') as handle:
            json.dump(output, handle, indent=2)
        log.info("Emitted JSON results: %s", out_path)
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Failed to emit JSON for %s: %s", scenario_code, exc)


def copy_images_to_version(version: str, logger: Optional[logging.Logger] = None) -> None:
    """Copy generated images into the versioned folder structure."""
    log = logger or LOGGER
    try:
        base_dir = Path('docs') / 'images'
        version_dir = base_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        for scenario_dir in SCENARIO_DIR.values():
            src = base_dir / scenario_dir
            if src.exists():
                dst = version_dir / scenario_dir
                dst.mkdir(parents=True, exist_ok=True)
                for root, _, files in os.walk(src):
                    rel = Path(root).relative_to(src)
                    cur_dst = dst / rel
                    cur_dst.mkdir(parents=True, exist_ok=True)
                    for filename in files:
                        src_file = Path(root) / filename
                        dst_file = cur_dst / filename
                        try:
                            # Scenario renderers write authoritative versioned images directly.
                            # Copy only missing assets from the compatibility folder.
                            if not dst_file.exists():
                                shutil.copy2(src_file, dst_file)
                                log.debug("Copied %s -> %s", src_file.name, dst_file)
                            else:
                                log.debug("Skipped %s (versioned image already exists)", src_file.name)
                        except Exception as exc:
                            log.debug("Skip copy %s -> %s: %s", src_file, dst_file, exc)

        simulation_src = base_dir / 'simulation'
        if simulation_src.exists():
            simulation_dst = version_dir / 'simulation'
            simulation_dst.mkdir(parents=True, exist_ok=True)
            for root, _, files in os.walk(simulation_src):
                rel = Path(root).relative_to(simulation_src)
                cur_dst = simulation_dst / rel
                cur_dst.mkdir(parents=True, exist_ok=True)
                for filename in files:
                    src_file = Path(root) / filename
                    dst_file = cur_dst / filename
                    try:
                        shutil.copy2(src_file, dst_file)
                    except Exception as exc:
                        log.debug("Skip copy %s -> %s: %s", src_file, dst_file, exc)

        realistic_src = base_dir / 'realistic_analysis'
        if realistic_src.exists():
            realistic_dst = version_dir / 'realistic_analysis'
            realistic_dst.mkdir(parents=True, exist_ok=True)
            for root, _, files in os.walk(realistic_src):
                rel = Path(root).relative_to(realistic_src)
                cur_dst = realistic_dst / rel
                cur_dst.mkdir(parents=True, exist_ok=True)
                for filename in files:
                    src_file = Path(root) / filename
                    dst_file = cur_dst / filename
                    try:
                        shutil.copy2(src_file, dst_file)
                    except Exception as exc:
                        log.debug("Skip copy %s -> %s: %s", src_file, dst_file, exc)

        for image_file in (
            *base_dir.glob('*.png'),
            *base_dir.glob('*.pdf'),
        ):
            if image_file.is_file():
                dst_file = version_dir / image_file.name
                try:
                    # Only copy if destination doesn't exist or source is newer
                    if not dst_file.exists() or image_file.stat().st_mtime > dst_file.stat().st_mtime:
                        shutil.copy2(image_file, dst_file)
                        log.debug("Copied root-level image: %s", image_file.name)
                    else:
                        log.debug("Skipped root-level image %s (destination is newer or same)", image_file.name)
                except Exception as exc:
                    log.debug("Skip copy %s -> %s: %s", image_file, dst_file, exc)

        for root, dirs, files in os.walk(base_dir):
            rel_path = Path(root).relative_to(base_dir)
            if not rel_path.parts:
                continue
            first = rel_path.parts[0]
            if first in SCENARIO_DIR.values():
                continue
            if first in {'simulation', 'realistic_analysis', version}:
                continue
            # Skip any other top-level directory (previous version tags like
            # fg-strong-v1, path-aware-v2, etc.) so they are not copied into
            # the new version folder.
            if (base_dir / first).is_dir():
                continue
            if re.match(r"^\d{2}\.\d{2}\.\d{2}(?:[_A-Za-z0-9-]+)?$", first):
                continue

            for filename in files:
                if filename.endswith(('.png', '.pdf')):
                    src_file = Path(root) / filename
                    rel_to_base = src_file.relative_to(base_dir)
                    dst_file = version_dir / rel_to_base
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        # Only copy if destination doesn't exist or source is newer
                        if not dst_file.exists() or src_file.stat().st_mtime > dst_file.stat().st_mtime:
                            shutil.copy2(src_file, dst_file)
                            log.debug("Copied subdirectory image: %s", rel_to_base)
                        else:
                            log.debug("Skipped subdirectory image %s (destination is newer or same)", rel_to_base)
                    except Exception as exc:
                        log.debug("Skip copy %s -> %s: %s", src_file, dst_file, exc)

        log.info("✅ Copied ALL images to self-contained folder docs/images/%s/", version)
        log.info("   - Scenario folders: S1, S2, S3, S4")
        log.info("   - simulation/ folder")
        log.info("   - realistic_analysis/ folder")
        log.info("   - Root-level images")
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Failed to copy images to versioned folder: %s", exc)


def mirror_version_to_flat(version: str, logger: Optional[logging.Logger] = None) -> None:
    """Mirror the authoritative versioned images back into the flat folders.

    Scenario renderers write the authoritative figures straight into
    ``docs/images/<version>/<scenario>/``; the flat ``docs/images/<scenario>/``
    folders are a compatibility fallback for ``\\graphicspath``. They must
    always reflect the most recent release, so they are overwritten from the
    version folder on every run. Without this the flat folders silently keep
    whatever an older version (or a partial manual re-render) left behind.
    """
    log = logger or LOGGER
    base_dir = Path('docs') / 'images'
    version_dir = base_dir / version
    if not version_dir.exists():
        log.warning("Cannot mirror images: version folder %s is missing", version_dir)
        return

    mirrored = 0
    for src in sorted(p for p in version_dir.iterdir() if p.is_dir()):
        dst = base_dir / src.name
        for root, _, files in os.walk(src):
            rel = Path(root).relative_to(src)
            cur_dst = dst / rel
            cur_dst.mkdir(parents=True, exist_ok=True)
            for filename in files:
                src_file = Path(root) / filename
                dst_file = cur_dst / filename
                try:
                    shutil.copy2(src_file, dst_file)
                    mirrored += 1
                except Exception as exc:
                    log.debug("Skip mirror %s -> %s: %s", src_file, dst_file, exc)

    for src_file in (*version_dir.glob('*.png'), *version_dir.glob('*.pdf')):
        if src_file.is_file():
            try:
                shutil.copy2(src_file, base_dir / src_file.name)
                mirrored += 1
            except Exception as exc:
                log.debug("Skip mirror %s: %s", src_file, exc)

    log.info("✅ Mirrored %d images from docs/images/%s/ into flat folders", mirrored, version)


def write_run_manifest(version: str, quick_mode: bool, logger: Optional[logging.Logger] = None) -> None:
    """Write a manifest JSON capturing configuration and artifact presence."""
    log = logger or LOGGER
    try:
        manifest: dict = {}
        cfg = SimulationConfig(quick_mode=quick_mode)
        manifest['version'] = version
        manifest['config'] = cfg.to_dict()
        manifest['env'] = {
            'JOINT_ALPHA': os.environ.get('JOINT_ALPHA'),
            'LEARN_ALPHA': os.environ.get('LEARN_ALPHA'),
            'LEARN_CRF': os.environ.get('LEARN_CRF'),
            'CALIBRATE_THRESHOLDS': os.environ.get('CALIBRATE_THRESHOLDS'),
        }

        img_root = Path('docs') / 'images' / version
        inventory = {}
        if img_root.exists():
            for sub in [
                'S1_HorizontalOnly',
                'S2_VerticalOnly',
                'S3_JointTrust',
                'S4_Adversarial',
                'simulation',
                'realistic_analysis',
            ]:
                path = img_root / sub
                inventory[sub] = len(list(path.rglob('*.png'))) if path.exists() else 0
            inventory['root_png'] = len(list(img_root.glob('*.png')))
        manifest['images'] = inventory

        out_dir = Path('results') / 'manifests' / version
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / 'manifest.json').open('w', encoding='utf-8') as handle:
            json.dump(manifest, handle, indent=2)
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Manifest write failed: %s", exc)
