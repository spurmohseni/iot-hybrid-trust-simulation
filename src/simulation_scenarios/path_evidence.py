"""Path-scoped vertical evidence (doc 11 §4).

The vertical channel historically consumed **per-component telemetry** only:
each component reported its own metrics via ``{layer}_monitor``, with no notion
of a transaction, a requester, or the path a device's service actually used.
That makes it impossible to say "MEC-1 was unhealthy *for the transactions that
needed it*", and a component that fails only on one path is invisible.

This module supplies the missing artefact: a **path evidence record** per
service transaction, produced from data that already exists (device -> path
bindings, per-component QoS, the service's requirement vector).

Design constraints
------------------
* No ground truth. Only runtime-observable quantities are used.
* Evidence-once. A component's telemetry is emitted once per (component,
  timestamp); the path scope is attached as *provenance*, not as a duplicate
  measurement.
* Additive and non-breaking. Existing callers that ignore path evidence keep
  working unchanged; ``path_scope`` is optional everywhere.

The record is intentionally a plain dataclass with a ``to_dict`` so it can be
serialized into the provenance manifest without importing numpy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("PathEvidence")

# Metrics that describe "lower is better". Everything else is treated as
# "higher is better". Kept here (not in YAML) because it is a property of the
# metric's definition, not a tunable policy.
_LOWER_IS_BETTER = {
    "latency", "latency_ms", "processing_latency", "proc_latency",
    "packet_loss", "packet_loss_rate", "loss", "cpu_utilization", "cpu",
}


@dataclass
class PathEvidenceRecord:
    """One service transaction, resolved against the path it actually used.

    Attributes
    ----------
    transaction_id : identifies the transaction (time step + device is enough
        for the simulator; a real system would use a request id).
    device_id : the requester that initiated the transaction.
    service_id : the service whose requirement vector applies.
    requirement : the requester's QoS requirement vector (from the service
        template). Empty when unknown.
    delivered : the metrics actually observed for this transaction.
    path : ordered component ids traversed (supporter -> dependent order).
    per_component : component_id -> metric -> value, scoped to this path.
    success : whether the transaction met its requirement.
    quality : scalar in [0,1]; how well the delivery met the requirement.
    """

    transaction_id: str
    device_id: str
    service_id: str
    requirement: Dict[str, float] = field(default_factory=dict)
    delivered: Dict[str, float] = field(default_factory=dict)
    path: List[str] = field(default_factory=list)
    per_component: Dict[str, Dict[str, float]] = field(default_factory=dict)
    success: bool = False
    quality: float = 0.5
    timestamp: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "device_id": self.device_id,
            "service_id": self.service_id,
            "requirement": dict(self.requirement),
            "delivered": dict(self.delivered),
            "path": list(self.path),
            "per_component": {k: dict(v) for k, v in self.per_component.items()},
            "success": bool(self.success),
            "quality": float(self.quality),
            "timestamp": int(self.timestamp),
        }

    def component_ids(self) -> List[str]:
        return list(self.path)

    def summary(self) -> Dict[str, Any]:
        """Compact aggregate, suitable for the provenance manifest."""
        return {
            "transactions": 1,
            "success": int(self.success),
            "quality": round(float(self.quality), 6),
            "path_length": len(self.path),
            "components": list(self.path),
        }


# ---------------------------------------------------------------------------
# normalization (mirrors EvidenceDefaults/_normalize_health semantics)
# ---------------------------------------------------------------------------

def normalize_metric(name: str, value: float) -> float:
    """Map one raw metric to a [0,1] 'higher is healthier' score.

    Kept deliberately identical in spirit to
    ``ServiceScopedFactorGraph._normalize_health`` so path evidence and
    component evidence are on the same scale.
    """
    import math

    n = (name or "").lower()
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.5

    if "availability" in n or "success_rate" in n or "reliability" in n:
        return max(0.0, min(1.0, v))
    if "latency" in n:
        return math.exp(-max(0.0, v) / 100.0)
    if "packet_loss" in n or n == "loss":
        return max(0.0, 1.0 - 2.0 * max(0.0, v))
    if "cpu" in n:
        return max(0.0, 1.0 - max(0.0, min(1.0, v)))
    if "bandwidth" in n:
        return max(0.0, min(1.0, v / 100.0))
    if "signal" in n:
        return max(0.0, min(1.0, (v + 100.0) / 30.0))
    # Unknown metric: assume higher is better, bounded.
    return max(0.0, min(1.0, v))


def score_against_requirement(measured: Dict[str, float],
                              requirement: Dict[str, float]) -> float:
    """How well did ``measured`` meet ``requirement``? Returns [0,1].

    Ratio form, so meeting the requirement exactly scores 1.0:

    * ``max_latency_ms``  -> min(1, L_max / measured_latency)
    * ``min_throughput``  -> min(1, measured / B_min)
    * ``min_reliability`` -> min(1, measured / A_min)
    * ``max_packet_loss`` -> ratio, meeting = 1.0
    """
    if not requirement:
        return 0.5

    parts: List[float] = []

    l_max = requirement.get("max_latency_ms")
    lat = measured.get("latency", measured.get("latency_ms"))
    if l_max and lat is not None and l_max > 0:
        parts.append(min(1.0, float(l_max) / max(float(lat), 1e-6)))

    b_min = requirement.get("min_throughput_mbps")
    thr = measured.get("throughput")
    if b_min and thr is not None and b_min > 0:
        parts.append(min(1.0, max(0.0, float(thr)) / float(b_min)))

    a_min = requirement.get("min_reliability")
    av = measured.get("availability")
    if a_min is not None and av is not None:
        denom = float(a_min) if a_min > 0 else 1.0
        parts.append(min(1.0, max(0.0, min(1.0, float(av))) / denom))

    p_max = requirement.get("max_packet_loss")
    pl = measured.get("packet_loss", measured.get("packet_loss_rate"))
    if p_max is not None and pl is not None:
        p = max(0.0, float(pl))
        if p_max <= 0:
            parts.append(1.0 if p == 0 else 0.0)
        elif p <= p_max:
            parts.append(1.0)
        else:
            parts.append(max(0.0, float(p_max) / p))

    if not parts:
        return 0.5
    return float(sum(parts) / len(parts))


# ---------------------------------------------------------------------------
# record construction
# ---------------------------------------------------------------------------

# Which metric keys belong to which layer. Mirrors
# ``build_evidence_records`` so both paths agree.
_LAYER_METRICS = {
    "radio_nodes": [
        ("packet_loss", "packet_loss"),
        ("availability", "availability"),
        ("reliability", "reliability"),
        ("bandwidth", "bandwidth"),
        ("signal_strength", "signal_strength"),
    ],
    "mec_servers": [
        ("cpu_utilization", "cpu_utilization"),
        ("success_rate", "success_rate"),
        ("processing_latency", "proc_latency"),
        ("availability", "availability"),
    ],
    "wan_nodes": [
        ("packet_loss_rate", "packet_loss_rate"),
        ("latency", "latency"),
        ("bandwidth", "bandwidth"),
        ("availability", "availability"),
    ],
    "cloud_servers": [
        ("cpu_utilization", "cpu_utilization"),
        ("success_rate", "success_rate"),
        ("processing_latency", "proc_latency"),
        ("availability", "availability"),
    ],
}


def _index_components(infrastructure: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """component_id -> component record, across all layers.

    Defensive about malformed entries: some scenario paths store component ids
    as bare strings or nest them differently, so non-dict entries are skipped
    rather than raising.
    """
    index: Dict[str, Dict[str, Any]] = {}
    for layer, comps in (infrastructure or {}).items():
        if isinstance(comps, dict):
            comps = [comps]
        for comp in comps or []:
            if isinstance(comp, str):
                # Bare id with no metrics: still index it so the path resolves,
                # it simply contributes no per-component metrics.
                index[comp] = {"entity_id": comp}
                continue
            if not isinstance(comp, dict):
                continue
            cid = comp.get("entity_id") or comp.get("id")
            if cid:
                index[cid] = comp
    return index


def build_path_evidence(
    transaction_id: str,
    device_id: str,
    service_id: str,
    path: Sequence[str],
    infrastructure: Dict[str, List[Dict[str, Any]]],
    requirement: Optional[Dict[str, float]] = None,
    timestamp: int = 0,
) -> Optional[PathEvidenceRecord]:
    """Build one path-scoped evidence record for a transaction.

    Returns ``None`` when the path is empty or none of its components can be
    resolved, so callers can skip silently rather than emit a hollow record.

    The record's ``delivered`` is the *mean normalized health* across the
    components on the path, and ``per_component`` holds each component's own
    normalized metrics so the factor graph can consume path-scoped evidence
    directly.
    """
    path = [p for p in (path or []) if p]
    if not path:
        return None

    index = _index_components(infrastructure)
    per_component: Dict[str, Dict[str, float]] = {}
    all_scores: List[float] = []

    for cid in path:
        comp = index.get(cid)
        if comp is None:
            continue
        metrics: Dict[str, float] = {}
        for metric_name, field_name in _LAYER_METRICS.get(
                _layer_of(cid, index), []):
            if field_name in comp:
                try:
                    metrics[metric_name] = float(comp[field_name])
                except (TypeError, ValueError):
                    continue
        if metrics:
            per_component[cid] = metrics
            all_scores.extend(normalize_metric(k, v) for k, v in metrics.items())

    if not per_component:
        return None

    delivered = {"health": (sum(all_scores) / len(all_scores)) if all_scores else 0.5}
    req = dict(requirement or {})
    path_metrics = _path_metrics(per_component)
    quality = score_against_requirement(path_metrics, req) if req else delivered["health"]

    # Blend: requirement-relative quality when we know the requirement,
    # otherwise the path's own health.
    final_quality = float(min(1.0, max(0.0, quality)))

    return PathEvidenceRecord(
        transaction_id=transaction_id,
        device_id=device_id,
        service_id=service_id,
        requirement=req,
        delivered=delivered,
        path=list(path),
        per_component=per_component,
        success=bool(final_quality >= 0.6),
        quality=final_quality,
        timestamp=int(timestamp),
    )


def _layer_of(cid: str, index: Dict[str, Dict[str, Any]]) -> str:
    """Best-effort layer name for a component id (used only to pick metrics)."""
    comp = index.get(cid, {})
    for key in ("entity_type", "layer", "type"):
        val = comp.get(key)
        if isinstance(val, str):
            v = val.lower()
            if "radio" in v:
                return "radio_nodes"
            if "mec" in v:
                return "mec_servers"
            if "wan" in v:
                return "wan_nodes"
            if "cloud" in v:
                return "cloud_servers"
    # Fall back on the id prefix, which the generators set consistently.
    low = cid.lower()
    if low.startswith("radio"):
        return "radio_nodes"
    if low.startswith("mec"):
        return "mec_servers"
    if low.startswith("wan"):
        return "wan_nodes"
    if low.startswith("cloud"):
        return "cloud_servers"
    return ""


def _path_metrics(per_component: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Compose per-component metrics into a single **path-level** metric dict.

    Composition follows how a real path behaves, not a simple average:

    * **latency** — delays add along the path (sum)
    * **throughput / bandwidth** — the bottleneck limits the path (min)
    * **availability** — every hop must be up (product)
    * **packet loss** — losses compound; survival multiplies (1 - Π(1-p))
    * **cpu / success_rate** — worst hop governs (min)

    Averaging would dilute a single failed component, which is precisely the
    error this module exists to prevent.
    """
    latencies: List[float] = []
    throughputs: List[float] = []
    availabilities: List[float] = []
    losses: List[float] = []
    worst_cpu: List[float] = []
    worst_success: List[float] = []

    for metrics in per_component.values():
        if "processing_latency" in metrics:
            latencies.append(float(metrics["processing_latency"]))
        if "latency" in metrics:
            latencies.append(float(metrics["latency"]))
        for key in ("bandwidth", "throughput"):
            if key in metrics:
                throughputs.append(float(metrics[key]))
        if "availability" in metrics:
            availabilities.append(float(metrics["availability"]))
        for key in ("packet_loss", "packet_loss_rate"):
            if key in metrics:
                losses.append(float(metrics[key]))
        if "cpu_utilization" in metrics:
            worst_cpu.append(float(metrics["cpu_utilization"]))
        if "success_rate" in metrics:
            worst_success.append(float(metrics["success_rate"]))

    out: Dict[str, float] = {}
    if latencies:
        out["latency"] = float(sum(latencies))
    if throughputs:
        out["throughput"] = float(min(throughputs))
    if availabilities:
        p = 1.0
        for a in availabilities:
            p *= max(0.0, min(1.0, a))
        out["availability"] = p
    if losses:
        survive = 1.0
        for l in losses:
            survive *= (1.0 - max(0.0, min(1.0, l)))
        out["packet_loss"] = 1.0 - survive
    if worst_cpu:
        out["cpu_utilization"] = float(max(worst_cpu))
    if worst_success:
        out["success_rate"] = float(min(worst_success))
    return out


def build_path_evidence_batch(
    bindings: Sequence[Any],
    infrastructure: Dict[str, List[Dict[str, Any]]],
    timestamp: int,
    requirement: Optional[Dict[str, float]] = None,
) -> List[PathEvidenceRecord]:
    """One record per device binding, for a single time step.

    ``bindings`` are ``DeviceServiceBinding`` instances (or anything with
    ``device_id``, ``radio_id``, ``mec_id``, ``wan_id``, ``cloud_runtime_id``).
    """
    out: List[PathEvidenceRecord] = []
    for b in bindings or []:
        path = [
            getattr(b, "radio_id", None),
            getattr(b, "mec_id", None),
            getattr(b, "wan_id", None),
            getattr(b, "cloud_runtime_id", None),
        ]
        path = [p for p in path if p]
        rec = build_path_evidence(
            transaction_id=f"{getattr(b, 'device_id', '?')}@{timestamp}",
            device_id=str(getattr(b, "device_id", "?")),
            service_id=str(getattr(b, "service_id", "default_service")),
            path=path,
            infrastructure=infrastructure,
            requirement=requirement,
            timestamp=timestamp,
        )
        if rec is not None:
            out.append(rec)
    return out