"""Service requirement assignment.

T1.1/T1.2: bind every device to a service template and persist the
requester's QoS requirement vector alongside the device record.

The requirement vector is the *expectation* against which a provider's
delivered service quality is later judged (T4.1). It is per service type,
not per device, and it is NOT the same thing as a device's static
reliability attribute.

Source of truth: ``simulation_data/service_model.py``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from simulation_data.service_model import (
    SERVICE_TEMPLATES,
    ServiceTemplate,
    get_service_template,
)

logger = logging.getLogger("ServiceRequirements")

# Canonical requirement keys. Every template is normalised into this shape so
# downstream code has one contract regardless of template.
REQUIREMENT_KEYS = (
    "max_latency_ms",
    "min_throughput_mbps",
    "min_reliability",
    "max_packet_loss",
    "max_data_age_ms",
)

# Fallbacks used only when a template omits a key. These are service-level
# defaults, not device evidence defaults; they live here so that the
# requirement vector is always complete.
_TEMPLATE_DEFAULTS: Dict[str, float] = {
    "max_latency_ms": 200.0,
    "min_throughput_mbps": 10.0,
    "min_reliability": 0.95,
    "max_packet_loss": 0.02,
    "max_data_age_ms": 1000.0,
}


def normalise_requirement(template: ServiceTemplate) -> Dict[str, float]:
    """Return a complete requirement vector for a template.

    Every key in REQUIREMENT_KEYS is present. Template-specific values win;
    missing keys fall back to the service-level default.
    """
    raw = dict(getattr(template, "qos_profile", {}) or {})
    out: Dict[str, float] = {}
    for key in REQUIREMENT_KEYS:
        value = raw.get(key, _TEMPLATE_DEFAULTS[key])
        out[key] = float(value)
    return out


def resolve_mix(service_mix: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Validate and return a service-type distribution.

    Raises if the mix is empty, names an unknown template, or does not sum to 1.
    """
    if not service_mix:
        # Uniform over the known templates is the only defensible default.
        names = list(SERVICE_TEMPLATES)
        return {n: 1.0 / len(names) for n in names}

    unknown = [k for k in service_mix if k not in SERVICE_TEMPLATES]
    if unknown:
        raise KeyError(
            f"service_mix names unknown template(s): {unknown}. "
            f"Known: {sorted(SERVICE_TEMPLATES)}"
        )

    total = float(sum(service_mix.values()))
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"service_mix must sum to 1.0, got {total}")

    return {k: float(v) for k, v in service_mix.items()}


def assign_service_types(
    num_devices: int,
    service_mix: Optional[Dict[str, float]] = None,
    seed: int = 0,
) -> List[str]:
    """Assign a service type to each of ``num_devices`` devices.

    Deterministic for a given (num_devices, service_mix, seed): the counts per
    type are exact (largest-remainder), then shuffled with a seeded RNG so the
    assignment is reproducible but not correlated with device index.

    Returns a list of service_type_id strings of length num_devices.
    """
    import numpy as np

    if num_devices <= 0:
        return []

    mix = resolve_mix(service_mix)
    names = list(mix)

    # Exact counts via largest-remainder so the realized mix matches the target.
    raw = {n: mix[n] * num_devices for n in names}
    counts = {n: int(np.floor(raw[n])) for n in names}
    remainder = num_devices - sum(counts.values())
    if remainder > 0:
        order = sorted(names, key=lambda n: (-(raw[n] - counts[n]), names.index(n)))
        for i in range(remainder):
            counts[order[i % len(order)]] += 1

    assignment: List[str] = []
    for n in names:
        assignment.extend([n] * counts[n])

    rng = np.random.default_rng(seed)
    rng.shuffle(assignment)
    return assignment


def annotate_devices_with_requirements(
    device_data: List[Dict[str, Any]],
    service_mix: Optional[Dict[str, float]] = None,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """T1.1: attach ``service_type`` and ``qos_requirement`` to each device.

    Mutates and returns the same list. Safe to call more than once: existing
    annotations are overwritten with an equivalently-derived value.
    """
    if not device_data:
        return device_data

    assignment = assign_service_types(len(device_data), service_mix, seed)

    for device, service_type in zip(device_data, assignment):
        template = get_service_template(service_type)
        if template is None:  # defensive; resolve_mix already rejects unknown names
            raise KeyError(f"unknown service template: {service_type}")
        device["service_type"] = service_type
        device["qos_requirement"] = normalise_requirement(template)

    logger.info(
        "Assigned service types to %d devices (mix=%s, seed=%d)",
        len(device_data),
        resolve_mix(service_mix),
        seed,
    )
    return device_data


def requirement_csv_columns() -> List[str]:
    """Column names to add when persisting devices to CSV (T1.2)."""
    return ["service_type"] + list(REQUIREMENT_KEYS)


def requirement_row(device: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the requirement columns for one device record (T1.2)."""
    req = device.get("qos_requirement") or {}
    row: Dict[str, Any] = {"service_type": device.get("service_type", "")}
    for key in REQUIREMENT_KEYS:
        row[key] = req.get(key, _TEMPLATE_DEFAULTS[key])
    return row