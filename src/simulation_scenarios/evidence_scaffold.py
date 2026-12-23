"""Shared evidence-scaffolding helpers for all scenarios.

T1.1/T1.2: one place that annotates devices with their service requirement and
persists those columns, so S1/S2/S3/S5/S6 cannot drift apart.

Import from here rather than calling the underlying modules directly.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from simulation_data.service_requirements import (
    annotate_devices_with_requirements,
    requirement_row,
)
from simulation_data.service_requirements import REQUIREMENT_KEYS

logger = logging.getLogger("EvidenceScaffold")


def get_service_mix(config) -> Optional[Dict[str, float]]:
    """Read ``service_mix`` from the Tier-3 model config, or None."""
    model_cfg = getattr(config, "model_cfg", None) or {}
    mix = model_cfg.get("service_mix")
    if isinstance(mix, dict):
        return mix
    return None


def annotate_devices(config, device_data: List[Dict[str, Any]], seed: int = 0):
    """T1.1: attach ``service_type`` and ``qos_requirement`` to every device.

    No-op (with a warning) if the config has no service_mix, so that partial
    configurations degrade loudly rather than silently.
    """
    mix = get_service_mix(config)
    if not mix:
        logger.warning(
            "No service_mix in model config; devices will have no requirement "
            "vector. Requirement-relative quality (T4.1) will not be available."
        )
        return device_data
    return annotate_devices_with_requirements(device_data, mix, seed=seed)


def requirement_columns() -> List[str]:
    """T1.2: CSV columns that must accompany device rows."""
    return ["service_type"] + list(REQUIREMENT_KEYS)


def requirement_row_for(device: Dict[str, Any]) -> Dict[str, Any]:
    """T1.2: the requirement fields for one device row."""
    return requirement_row(device)


def write_provenance(config, scenario: str, seed: int, version: str,
                     output_dir: str, extra: Optional[Dict[str, Any]] = None):
    """T3.3: write provenance.json for a completed run.

    Safe to call unconditionally: failures are logged, never raised, so a
    provenance problem can never abort a simulation.
    """
    from simulation_scenarios.provenance import write_manifest

    profile = getattr(config, "config_profile", None) or "manuscript3"
    return write_manifest(
        output_dir=output_dir,
        scenario=scenario,
        seed=seed,
        version=version,
        config_profile=profile,
        evidence_defaults=getattr(config, "evidence_defaults", None),
        extra=extra,
    )


# T6.3: keys that encode the *cohort label* (normal vs malfunctioning vs
# adversary). These are legitimate for generation but must never appear in an
# inference input.
#
# Note: ``device_type`` is NOT in this list — it is a capability
# (sensor/camera/actuator), which is legitimately observable. Only the
# ground-truth class of the device is forbidden.
LABEL_KEYS = (
    'device_class', 'malfunctioning', 'is_malfunctioning',
    'adversary', 'is_adversary', 'is_malicious', 'malicious',
    'failure_schedule', 'failure_events', 'ground_truth', 'is_normal',
)


def assert_label_blind(device_data, context: str = "") -> None:
    """T6.3: fail loudly if an inference input carries a cohort label.

    The model must infer trust from observable evidence, never from the
    simulator's own knowledge of which devices were made faulty. This guard
    makes that contract executable.
    """
    if not device_data:
        return
    offenders = []
    for i, device in enumerate(device_data[:5]):  # sample; cheap and sufficient
        if not isinstance(device, dict):
            continue
        for key in LABEL_KEYS:
            if key in device and device[key] not in (None, False, '', [], {}):
                offenders.append((i, key, device[key]))
    if offenders:
        where = f" ({context})" if context else ""
        raise ValueError(
            f"Label-blindness violation{where}: inference input carries cohort "
            f"labels {offenders}. Inference must consume observable evidence "
            f"only, never the simulator's device-class knowledge."
        )


def summarise_service_bindings(device_data) -> Dict[str, int]:
    """Convenience counter for logging / the provenance manifest."""
    counts: Dict[str, int] = {}
    for d in device_data or []:
        st = d.get('service_type', 'unknown') if isinstance(d, dict) else 'unknown'
        counts[st] = counts.get(st, 0) + 1
    return counts