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
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Provenance")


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
    }

    if extra:
        manifest["extra"] = extra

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
        path = os.path.join(output_dir, "provenance.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        logger.info(
            "Wrote provenance manifest: %s (%d substitutions across %d fields)",
            path,
            manifest["total_substitutions"],
            manifest["fields_substituted"],
        )
        return path
    except Exception as exc:  # pragma: no cover - must never break a run
        logger.warning("Could not write provenance manifest: %s", exc)
        return None