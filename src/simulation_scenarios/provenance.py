"""T3.3: per-run provenance manifest.

Writes ``provenance.json`` describing, for every evidence field the run used,
whether it was measured or substituted, how many times, and which default was
applied. This is the artefact that makes the evidence claims auditable rather
than a matter of trust.

The manifest answers, mechanically:
  * Which evidence fields does this model actually consume?
  * Which of them were measured, and which were defaulted?
  * What config profile / evidence-defaults hash produced this run?
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Provenance")


def _git_sha() -> Optional[str]:
    """HEAD commit SHA of the current repository(s), if any."""
    for cwd in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd, stderr=subprocess.DEVNULL, check=True,
            )
            return out.decode().strip()
        except Exception:
            continue
    return None


def _sha256_file(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except Exception:
        return None


def _sha256_jsonable(obj: Any) -> Optional[str]:
    try:
        blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()
    except Exception:
        return None


def _package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for pkg in ("numpy", "pandas", "scipy", "synthia", "networkx", "pgmpy"):
        try:
            import importlib.metadata as md
            versions[pkg] = md.version(pkg)
        except Exception:
            versions[pkg] = None
    return versions


def _defaults_hash(config_profile: str) -> Optional[str]:
    """SHA-256 of the evidence_defaults.yaml that governed this run."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(
        os.path.dirname(here), "conf", config_profile, "evidence_defaults.yaml"
    )
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def build_manifest(
    scenario: str,
    seed: int,
    version: str,
    config_profile: str,
    evidence_defaults,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the provenance payload for one run."""
    counts = {}
    if evidence_defaults is not None:
        counts = evidence_defaults.get_missing_counts()

    total = sum(counts.values())
    manifest: Dict[str, Any] = {
        "schema": "provenance-v2-per-seed",
        "scenario": scenario,
        "seed": seed,
        "version": version,
        "config_profile": config_profile,
        "evidence_defaults_sha256_16": _defaults_hash(config_profile),
        "substitution_policy": getattr(evidence_defaults, "on_missing", None),
        "substitution_confidence": getattr(
            evidence_defaults, "substitution_confidence", None
        ),
        "total_substitutions": total,
        "fields_substituted": len(counts),
        "substitutions_by_field": counts,
        "python": platform.python_version(),
        "platform": platform.platform(),
        # --- provenance-v2 additions (reviewer §3.3) ---
        "simulator_commit_sha": _git_sha(),
        "package_versions": _package_versions(),
    }

    # Caller-supplied enrichment: effective config snapshot, input-data hashes,
    # failure schedule, output hash, and generator commit SHA.
    if extra:
        manifest["extra"] = extra
        if "generator_commit_sha" in extra:
            manifest["generator_commit_sha"] = extra["generator_commit_sha"]
        if "effective_config" in extra:
            manifest["effective_config"] = extra["effective_config"]
        if "input_data_sha256" in extra:
            manifest["input_data_sha256"] = extra["input_data_sha256"]
        if "failure_schedule" in extra:
            manifest["failure_schedule"] = extra["failure_schedule"]
        if "output_sha256" in extra:
            manifest["output_sha256"] = extra["output_sha256"]
        if "execution_environment" in extra:
            manifest["execution_environment"] = extra["execution_environment"]

    # Explicit statement of the fields the horizontal CRF reads, so a reader
    # can see at a glance which are measured vs defaulted. A field that was
    # never resolved is reported as "unused", not "measured".
    crf_fields = [
        "device.reliability",
        "device.protocol_compliance",
        "device.result_correctness",
        "device.task_success_given_delivery",
        "device.output_integrity",
    ]
    if evidence_defaults is not None and hasattr(evidence_defaults, "provenance_for"):
        manifest["crf_node_potential_fields"] = {
            f: evidence_defaults.provenance_for(f) for f in crf_fields
        }
    else:
        manifest["crf_node_potential_fields"] = {f: "unknown" for f in crf_fields}
    return manifest


def build_extra_from_run(
    *,
    config=None,
    device_data: Any = None,
    infrastructure_data: Any = None,
    failure_schedule: Any = None,
    output_paths: Optional[Dict[str, str]] = None,
    generator_commit_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the ``extra`` provenance payload for a completed run.

    Collects the effective configuration snapshot, hashes of the exact input
    data used, the effective failure schedule, hashes of the output files, and
    the generator commit SHA, so a per-seed manifest can fully audit the run.
    """
    extra: Dict[str, Any] = {}

    # Effective configuration snapshot (T1/T2/T3 as exposed by the config).
    cfg_dict = None
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        try:
            cfg_dict = to_dict()
        except Exception:
            cfg_dict = None
    if cfg_dict is None:
        cfg_dict = {k: getattr(config, k, None) for k in (
            "num_devices", "num_time_steps", "deployment_profile",
            "optimization_mode", "config_profile",
        ) if hasattr(config, k)}
    extra["effective_config"] = cfg_dict

    # Hashes of the exact input data used (device + infrastructure).
    input_hashes: Dict[str, Optional[str]] = {}
    if device_data is not None:
        input_hashes["device_data_sha256"] = _sha256_jsonable(device_data)
    if infrastructure_data is not None:
        input_hashes["infrastructure_data_sha256"] = _sha256_jsonable(infrastructure_data)
    if input_hashes:
        extra["input_data_sha256"] = input_hashes

    # Effective failure schedule.
    if failure_schedule is not None:
        extra["failure_schedule"] = failure_schedule

    # Hashes of the output files produced for this seed.
    if output_paths:
        extra["output_sha256"] = {
            p: _sha256_file(p) for p in output_paths if p and os.path.exists(p)
        }

    if generator_commit_sha:
        extra["generator_commit_sha"] = generator_commit_sha

    return extra


def write_manifest(
    output_dir: str,
    scenario: str,
    seed: int,
    version: str,
    config_profile: str,
    evidence_defaults,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Write ``provenance.json`` into ``output_dir``. Returns the path."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        manifest = build_manifest(
            scenario, seed, version, config_profile, evidence_defaults, extra
        )
        # Per-seed manifest (primary): one file per seed so multi-seed runs do
        # not overwrite each other's provenance. Also keep the aggregate
        # provenance.json for backward compatibility/quick inspection.
        per_seed_path = os.path.join(output_dir, f"provenance_seed-{seed}.json")
        agg_path = os.path.join(output_dir, "provenance.json")
        for path in (per_seed_path, agg_path):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2)
        logger.info(
            "Wrote provenance manifests: %s and %s (%d substitutions across %d fields)",
            per_seed_path, agg_path,
            manifest["total_substitutions"],
            manifest["fields_substituted"],
        )
        return per_seed_path
    except Exception as exc:  # pragma: no cover - must never break a run
        logger.warning("Could not write provenance manifest: %s", exc)
        return None