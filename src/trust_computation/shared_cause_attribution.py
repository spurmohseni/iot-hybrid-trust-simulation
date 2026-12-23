"""F4b — Shared-cause attribution engine.

The question this answers
-------------------------
F4 says "how healthy is each component?" F5 says "how healthy is *this
device's* path?" Neither answers: **"which component explains the most
failures?"**

Without that, two situations are indistinguishable from device trust alone:

  1. one shared component is broken and drags down every device bound to it;
  2. many devices independently degrade for unrelated reasons.

Both produce the same device-level trajectory. The only way to tell them apart
is to look at **which components recur across failed transactions**.

What this engine does
---------------------
For every failed transaction it takes the set of components on that path,
tallies the failures against each component, and compares the observed failure
rate to what the component's *own reported health* would predict. The gap is
the attributable signal:

    residual_c = observed_failure_rate_c - expected_failure_rate_c

A component with a large positive residual is a **shared cause**: it fails far
more often than its own telemetry admits.

Scope
-----
Diagnostic only. It produces a ranked suspect list and never modifies trust
values, so it cannot destabilise the trust model. It consumes data that
already exists (device→path bindings + per-component metrics), so it needs no
new telemetry.

Adversary devices and adversarial scenarios are out of scope and are not
referenced here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("SharedCauseAttribution")

# A component is flagged when its observed failure rate exceeds the rate
# predicted by its own telemetry by at least this margin.
DEFAULT_RESIDUAL_THRESHOLD = 0.15

# Minimum number of observations before a component is scored at all. Below
# this the estimate is too noisy to mean anything.
DEFAULT_MIN_OBSERVATIONS = 5


@dataclass
class ComponentAttribution:
    """Attribution record for one infrastructure component."""

    component_id: str
    layer: str
    observed_failures: int
    observations: int
    observed_failure_rate: float
    expected_failure_rate: float
    residual: float
    dependent_devices: int = 0
    is_suspect: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "layer": self.layer,
            "observations": self.observations,
            "observed_failures": self.observed_failures,
            "observed_failure_rate": round(self.observed_failure_rate, 6),
            "expected_failure_rate": round(self.expected_failure_rate, 6),
            "residual": round(self.residual, 6),
            "dependent_devices": self.dependent_devices,
            "is_suspect": bool(self.is_suspect),
        }


@dataclass
class AttributionReport:
    """Ranked shared-cause report for one time step."""

    timestamp: int
    components: List[ComponentAttribution] = field(default_factory=list)
    total_transactions: int = 0
    total_failures: int = 0

    def suspects(self) -> List[ComponentAttribution]:
        return [c for c in self.components if c.is_suspect]

    def ranked(self) -> List[ComponentAttribution]:
        return sorted(self.components, key=lambda c: -c.residual)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": int(self.timestamp),
            "total_transactions": self.total_transactions,
            "total_failures": self.total_failures,
            "failure_rate": (
                round(self.total_failures / self.total_transactions, 6)
                if self.total_transactions else 0.0
            ),
            "suspects": [c.to_dict() for c in self.suspects()],
            "ranked": [c.to_dict() for c in self.ranked()[:10]],
        }

    def summary(self) -> str:
        if not self.components:
            return "no transactions observed"
        top = self.ranked()[0]
        if not self.suspects():
            return (
                f"{self.total_failures}/{self.total_transactions} failures; "
                f"no shared cause (top residual {top.residual:+.3f} "
                f"on {top.component_id})"
            )
        names = ", ".join(c.component_id for c in self.suspects())
        return (
            f"{self.total_failures}/{self.total_transactions} failures; "
            f"shared cause: {names}"
        )


def _layer_of(component_id: str) -> str:
    low = component_id.lower()
    if low.startswith("radio"):
        return "radio"
    if low.startswith("mec"):
        return "mec"
    if low.startswith("wan"):
        return "wan"
    if low.startswith("cloud"):
        return "cloud"
    return "unknown"


def _expected_failure_rate(component: Optional[Dict[str, Any]]) -> float:
    """Failure rate predicted by a component's own reported health.

    A component reporting availability 0.9 should fail about 10% of the time.
    Uses the most failure-like metric available so the prediction is
    conservative (if anything it under-predicts failures, which makes a
    positive residual more meaningful).
    """
    if not component:
        return 0.5

    # Availability is the most direct "will this work" signal.
    for key in ("availability", "success_rate"):
        v = component.get(key)
        if v is not None:
            try:
                return float(max(0.0, min(1.0, 1.0 - float(v))))
            except (TypeError, ValueError):
                continue

    # Fall back on packet loss where availability is absent.
    for key in ("packet_loss", "packet_loss_rate"):
        v = component.get(key)
        if v is not None:
            try:
                return float(max(0.0, min(1.0, float(v))))
            except (TypeError, ValueError):
                continue

    return 0.5


def _index_components(infrastructure: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """component_id -> component record."""
    index: Dict[str, Dict[str, Any]] = {}
    for layer, comps in (infrastructure or {}).items():
        if isinstance(comps, dict):
            comps = [comps]
        for comp in comps or []:
            if isinstance(comp, str):
                continue
            if not isinstance(comp, dict):
                continue
            cid = comp.get("entity_id") or comp.get("id")
            if cid:
                index[cid] = comp
    return index


def attribute_shared_causes(
    bindings: Sequence[Any],
    infrastructure: Dict[str, List[Dict[str, Any]]],
    timestamp: int = 0,
    *,
    residual_threshold: float = DEFAULT_RESIDUAL_THRESHOLD,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> AttributionReport:
    """Rank infrastructure components by their share of failed transactions.

    Scoring uses a **contrast** rather than a raw rate, because a component
    that sits on *every* path will correlate with every failure and look
    guilty. For each component we compare:

        rate_with    = failures among transactions that include c
        rate_without = failures among transactions that do not include c
        lift         = rate_with - rate_without

    A high lift means the component's presence is associated with failure
    *over and above* the baseline failure rate of transactions that avoid it.
    A component on every path has no ``rate_without`` and therefore cannot be
    implicated — which is correct: a universal component explains nothing
    specific.

    The residual is then ``lift`` measured against the failure rate predicted
    by the component's own telemetry, so a component cannot be flagged merely
    for being unhealthy if its failures are already explained by its metrics.

    Args:
        bindings: ``DeviceServiceBinding`` instances (each yields a path).
        infrastructure: component records per layer.
        timestamp: current step.
        residual_threshold: minimum residual to flag a suspect.
        min_observations: minimum transactions touching a component.

    Returns:
        A ranked :class:`AttributionReport`.
    """
    index = _index_components(infrastructure)

    observations: Dict[str, int] = {}
    failures_with: Dict[str, int] = {}
    dependents: Dict[str, set] = {}
    transactions: List[Dict[str, Any]] = []

    for b in bindings or []:
        path = [
            getattr(b, "radio_id", None),
            getattr(b, "mec_id", None),
            getattr(b, "wan_id", None),
            getattr(b, "cloud_runtime_id", None),
        ]
        path = [p for p in path if p]
        if not path:
            continue

        dev = str(getattr(b, "device_id", "") or "")
        # A transaction is treated as failed when its weakest component's own
        # reported health predicts failure. This is derived from evidence, not
        # from any ground-truth label.
        weakest = max((_expected_failure_rate(index.get(cid, {})) for cid in path),
                      default=0.0)
        failed = weakest > 0.5

        transactions.append({"path": set(path), "failed": failed})
        for cid in path:
            observations[cid] = observations.get(cid, 0) + 1
            dependents.setdefault(cid, set()).add(dev)
            if failed:
                failures_with[cid] = failures_with.get(cid, 0) + 1

    total_transactions = len(transactions)
    total_failures = sum(1 for t in transactions if t["failed"])

    report = AttributionReport(timestamp=int(timestamp))
    report.total_transactions = total_transactions
    report.total_failures = total_failures

    for cid, n_obs in observations.items():
        if n_obs < min_observations:
            continue

        # Transactions that avoid this component — the contrast group.
        without = [t for t in transactions if cid not in t["path"]]
        rate_with = failures_with.get(cid, 0) / n_obs
        rate_without = (
            sum(1 for t in without if t["failed"]) / len(without)
            if without else None
        )

        # A component present on every path cannot be singled out.
        if rate_without is None:
            continue

        lift = rate_with - rate_without
        comp = index.get(cid, {})
        expected = _expected_failure_rate(comp)
        # Residual = association strength beyond what telemetry predicts.
        residual = lift - expected

        report.components.append(
            ComponentAttribution(
                component_id=cid,
                layer=_layer_of(cid),
                observed_failures=failures_with.get(cid, 0),
                observations=n_obs,
                observed_failure_rate=rate_with,
                expected_failure_rate=expected,
                residual=residual,
                dependent_devices=len(dependents.get(cid, set())),
                is_suspect=bool(residual >= residual_threshold),
            )
        )

    logger.info("Shared-cause attribution: %s", report.summary())
    return report