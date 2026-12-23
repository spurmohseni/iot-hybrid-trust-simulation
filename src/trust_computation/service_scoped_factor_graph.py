#!/usr/bin/env python3
"""
Service-Scoped Factor Graph — Vertical Trust Engine.

Implements the reconciled vertical trust model:

* The IoT platform Trust Management System (TMS) is the single trustor and
  assessment authority for both horizontal and vertical trust.
* Infrastructure resources (Radio, MEC, WAN, Cloud_Runtime) are *trustees* /
  assessed resources; they produce evidence but never compute trust.
* The Factor Graph represents a service-specific infrastructure dependency
  DAG (functional dependencies), NOT a hierarchy of trustor/trustee nodes.
* Component trustworthiness states Z_c and a service-assurance variable Z_s
  are inferred from component-local QoS evidence E_c via an explicit
  factorization:

      P(Z, Z_s | E, G_D^s) ∝ prod_c phi_c(Z_c, E_c)
                              prod_{(u,v)} psi_uv(Z_u, Z_v, Q_uv)
                              phi_s(Z_s, {Z_c : c in Dep(s)}, E_s)

* T_V(s,t) = E[ Z_s | E(t), G_D^s(t) ].
* Failure injection changes a component's evidence-generating state; the
  posterior propagates the effect only through bound service dependencies.
* There is NO external per-device failure penalty, and no cap/clipping of
  device-level scores beyond documented probability bounds [eps, 1-eps].

The model is generic (application-independent). Smart Parking is an
illustrative case study, not a system boundary.
"""

from __future__ import annotations

import math
import os
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Iterable, Any
import numpy as np

logger = logging.getLogger("ServiceScopedFactorGraph")

# Numerical safeguard for probability bounds.
EPS = 1e-4


# ---------------------------------------------------------------------------
# Data contracts (generic, application-independent)
# ---------------------------------------------------------------------------

@dataclass
class ServiceDependency:
    """A single functional dependency edge in a service-specific DAG.

    u -> v means: dependent entity/resource v requires supporting resource u
    for service s.  This is a functional dependency, NOT packet direction,
    management authority, or trust delegation.
    """

    service_id: str
    dependent_entity_id: str   # v (the consumer / dependent service/function)
    supporting_resource_id: str  # u (the prerequisite resource)
    dependency_type: str = "functional"   # e.g. 'connectivity', 'compute', 'storage'
    required: bool = True          # whether failure of u is fatal for v
    active: bool = True            # whether this edge is active in the current binding
    weight: float = 1.0            # influence weight of u on v (>= 0)


@dataclass
class EvidenceRecord:
    """A normalized observation about a resource, separate from inferred trust."""

    timestamp: int            # time step / window
    component_id: str         # the assessed resource (trustee)
    service_id: str           # service context (optional; "" if global)
    metric_name: str          # e.g. 'cpu_utilization', 'packet_loss', 'latency'
    metric_value: float       # raw measured value
    metric_unit: str          # e.g. 'ratio', 'ms', 'Mbps'
    source_id: str            # evidence producer (monitoring agent, gateway, ...)
    provenance: str = "telemetry"
    confidence: float = 1.0   # in [0, 1]; quality of the measurement
    freshness: float = 1.0    # in [0, 1]; recency weight


@dataclass
class ServiceBinding:
    """The resource assignment for a service transaction / window."""

    transaction_id: str
    service_id: str
    device_id: str
    provider_id: Optional[str] = None
    selected_radio: Optional[str] = None
    selected_mec: Optional[str] = None
    selected_wan: Optional[str] = None   # None if the service does not use WAN
    selected_cloud_runtime: Optional[str] = None
    graph_version: str = "v1"


@dataclass
class VerticalAssessment:
    """Platform-produced vertical trust result consumed by policy/reporting."""

    transaction_id: str
    service_id: str
    timestamp: int
    posterior_service_trust: float   # T_V(s,t) = E[Z_s | E, G_D^s]
    component_marginals: Dict[str, float]   # resource_id -> E[Z_c | E, G_D^s]
    factor_graph_version: str = "v1"
    convergence_status: str = "converged"
    exposure_cohort: Optional[str] = None   # 'exposed' | 'not-exposed' | None


@dataclass
class DecisionRecord:
    """Optional trust-consumption record (kept separate from inference)."""

    assessment_id: str
    policy_version: str
    threshold_horizontal: Optional[float] = None
    threshold_vertical: Optional[float] = None
    action: Optional[str] = None   # e.g. 'accept', 'defer', 'alternate-service'
    outcome: Optional[str] = None  # observed result if available


# ---------------------------------------------------------------------------
# Factor-graph engine
# ---------------------------------------------------------------------------

class ServiceScopedFactorGraph:
    """Minimal, service-scoped Factor Graph for vertical trust inference.

    Variable nodes:
        Z_c  : latent trustworthiness state of each infrastructure component c.
        Z_s  : latent infrastructure-supported assurance of service s.

    Factor nodes:
        phi_c(Z_c, E_c)          unary evidence factor per component.
        psi_uv(Z_u, Z_v, Q_uv)   dependency factor per resource->service edge.
        phi_s(Z_s, {Z_c}, E_s)   service-level unary factor.

    Topology: the dependency edges are resource->service (a STAR), not a
    physical chain. See ``_psi_uv`` for the full explanation.

    Inference: exact enumeration when the graph is small; otherwise loopy
    belief propagation (or sum-product on a tree).  The result reported to
    the platform is the marginal/posterior of Z_s.
    """

    def __init__(
        self,
        service_id: str,
        dependencies: Iterable[ServiceDependency],
        evidence: Optional[Iterable[EvidenceRecord]] = None,
        state_domain: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
        convergence_tolerance: float = 1e-4,
        max_iterations: int = 50,
        verbose: bool = False,
    ):
        self.service_id = service_id
        self.state_domain = tuple(state_domain)
        self.convergence_tolerance = convergence_tolerance
        self.max_iterations = max_iterations
        self.verbose = verbose

        # Resources and services participating in this service's DAG.
        self.resources: List[str] = []          # trustee component ids
        self.dependent_entities: List[str] = [] # v nodes (services/functions)
        self.dependencies: List[ServiceDependency] = []
        self.dependency_edges: List[Tuple[str, str]] = []  # (u, v)

        # QoS evidence per component: component_id -> metric_name -> value (normalized [0,1])
        self.evidence: Dict[str, Dict[str, float]] = {}

        # Service-level evidence: metric_name -> value (normalized [0,1]).
        # Feeds the unary service factor phi_s. Populated from records whose
        # component_id addresses the service, or explicitly via
        # set_service_evidence() for path-composed quality.
        self.service_evidence: Dict[str, float] = {}

        # Component ids that should be read as "the service itself" rather than
        # a trustee. Defaults cover the obvious spellings; callers may extend.
        self.service_ids: set = {"service", "self", "e_s", "z_s", service_id}

        # Inference outputs.
        self.component_marginals: Dict[str, float] = {}
        self.posterior_service_trust: float = 0.5
        self.convergence_status: str = "not_run"

        self._add_dependencies(dependencies)
        if evidence:
            self.ingest_evidence(evidence)

    # -- graph construction -------------------------------------------------

    def _add_dependencies(self, dependencies: Iterable[ServiceDependency]) -> None:
        resource_set = set()
        dependent_set = set()
        for dep in dependencies:
            if not dep.active:
                continue
            self.dependencies.append(dep)
            self.dependency_edges.append((dep.supporting_resource_id, dep.dependent_entity_id))
            resource_set.add(dep.supporting_resource_id)
            dependent_set.add(dep.dependent_entity_id)
        self.resources = sorted(resource_set)
        self.dependent_entities = sorted(dependent_set)
        logger.info(
            "Service %s: %d resources, %d dependents, %d active dependencies",
            self.service_id, len(self.resources), len(self.dependent_entities), len(self.dependencies),
        )

    def ingest_evidence(self, evidence: Iterable[EvidenceRecord]) -> None:
        """Store component-level QoS evidence, normalized to [0,1].

        Records addressed to the service itself (``component_id`` in
        ``self.service_ids`` or equal to ``"service"``) are stored separately
        as ``self.service_evidence`` and feed the unary service factor
        ``phi_s``. Component records feed ``phi_c``.

        Previously every record was stored under ``component_id`` and the
        service evidence dict was never populated, so ``phi_s`` was called with
        an empty dict and returned 1.0 — a silent no-op. That is fixed here.
        """
        for rec in evidence:
            if rec.service_id and rec.service_id != self.service_id:
                continue

            # Normalize raw metric to a [0,1] health score where higher =
            # healthier. Callers may pass already-normalized metrics; we clip
            # and keep the engine metric-agnostic.
            raw = float(rec.metric_value)
            health = float(np.clip(self._normalize_health(rec.metric_name, raw), 0.0, 1.0))

            if self._is_service_record(rec):
                self.service_evidence[rec.metric_name] = health
                continue

            comp = rec.component_id
            if comp not in self.evidence:
                self.evidence[comp] = {}
            self.evidence[comp][rec.metric_name] = health

    def _is_service_record(self, rec: "EvidenceRecord") -> bool:
        """True when a record describes the service itself, not a component."""
        cid = (rec.component_id or "").strip().lower()
        if cid in ("service", "self", "e_s", "z_s"):
            return True
        return cid in self.service_ids

    def set_service_evidence(self, values: Dict[str, float]) -> None:
        """Replace the service-level evidence (used by path-composed quality).

        Path-scoped callers compute an end-to-end quality for the service and
        push it here so ``phi_s`` can constrain ``Z_s`` directly. This is the
        "option C" fix: service assurance should reflect *path* quality, not
        the mean of component metrics.
        """
        cleaned = {
            str(k): float(np.clip(float(v), 0.0, 1.0))
            for k, v in (values or {}).items()
        }
        self.service_evidence = cleaned

    @staticmethod
    def _normalize_health(metric_name: str, value: float) -> float:
        """Convert a raw QoS metric to a [0,1] health score (higher = better).

        Scale-aware normalization so degraded values are clearly distinguished
        from normal ones instead of being clipped to a neutral constant.
        """
        name = metric_name.lower()
        # Higher-is-better ratios.
        for key in ("availability", "success_rate", "reliability"):
            if key in name:
                return float(np.clip(value, 0.0, 1.0))
        # Lower-is-better metrics (exponential decay).
        for key in ("latency", "processing_latency", "proc_latency"):
            if key in name:
                return float(np.exp(-value / 100.0))
        for key in ("packet_loss", "loss"):
            if key in name:
                return float(max(0.0, 1.0 - value * 2.0))
        for key in ("cpu_utilization", "cpu"):
            if key in name:
                return float(max(0.0, 1.0 - value))
        # Bandwidth: higher-is-better, nominal 100 Mbps reference.
        if "bandwidth" in name:
            return float(np.clip(value / 100.0, 0.0, 1.0))
        # Signal strength (dBm): higher-is-better; -100 dBm -> 0, -70 dBm -> 1.
        if "signal" in name:
            return float(np.clip((value + 100.0) / 30.0, 0.0, 1.0))
        # Unknown -> neutral.
        return 0.5

    # -- factor evaluation ---------------------------------------------------

    def _phi_c(self, z: float, comp_evidence: Dict[str, float]) -> float:
        """Unary evidence factor: likelihood P(E_c | Z_c).

        Peaks when the component's trustworthiness state matches its observed
        health.  No evidence => uniform (neutral) factor.
        """
        if not comp_evidence:
            return 1.0
        health = float(np.mean(list(comp_evidence.values())))
        return float(np.clip(1.0 - abs(z - health), EPS, 1.0 - EPS))

    def _psi_uv(self, z_u: float, z_v: float) -> float:
        """Dependency factor: couples a resource state to its service state.

        Both arguments are the two endpoints of one ``ServiceDependency`` edge,
        which by construction is ``supporting_resource -> service`` (see
        ``build_service_dependencies``: ``dependent_entity_id="service"``).

        The factor is *symmetric in form* (``1 - |z_u - z_v|``) but **not** a
        trustor/trustee relation and **not** a physical packet path: it encodes
        a *functional prerequisite* — "this service cannot be trusted if a
        required resource is not." It peaks when the two states match, so a
        degraded resource drags the service estimate toward it.

        IMPORTANT — topology: every component links to the service, so the
        factor graph is a **star** (many resources -> one service), NOT a
        physical chain (cloud->wan->mec->radio->device). A chain-only topology
        has no path to the service node and therefore cannot move Z_s at all.
        The physical chain is a *placement / connectivity* fact consumed by the
        binding builder and by F5 path aggregation, not a set of psi edges.
        """
        return float(np.clip(1.0 - abs(z_u - z_v), EPS, 1.0 - EPS))

    def _phi_s(self, z_s: float, component_states: Dict[str, float], service_evidence: Dict[str, float]) -> float:
        """Service-level UNARY evidence factor: likelihood P(E_s | Z_s).

        Uses only the service's own evidence. The service's dependence on its
        resources is expressed exclusively by the psi edges, so component
        states are deliberately discarded here — one factor, one job.
        """
        del component_states  # support coupling is handled by psi edges
        if not service_evidence:
            return 1.0
        sev = float(np.mean(list(service_evidence.values())))
        return float(np.clip(1.0 - abs(z_s - sev), EPS, 1.0 - EPS))

    # -- inference -----------------------------------------------------------

    def _joint_weight(self, assignment: Dict[str, float]) -> float:
        """Unnormalized joint weight for a full assignment."""
        weight = 1.0
        # Unary evidence factors.
        for comp in self.resources:
            z_c = assignment.get(comp, 0.5)
            weight *= self._phi_c(z_c, self.evidence.get(comp, {}))
        # Dependency factors.
        for u, v in self.dependency_edges:
            z_u = assignment.get(u, 0.5)
            z_v = assignment.get(v, 0.5)
            weight *= self._psi_uv(z_u, z_v)
        # Service factor. Uses self.service_evidence (service-level unary
        # evidence), which may be empty when no service evidence exists — in
        # that case phi_s returns 1.0 and the service is constrained only by
        # the psi edges, which is the correct behaviour.
        z_s = assignment.get("service", 0.5)
        comp_states = {c: assignment.get(c, 0.5) for c in self.resources}
        weight *= self._phi_s(z_s, comp_states, self.service_evidence)
        return weight

    def infer(self) -> Dict[str, Any]:
        """Run inference and return marginals + service posterior."""
        if not self.resources:
            self.component_marginals = {}
            self.posterior_service_trust = 0.5
            self.convergence_status = "no_resources"
            return self._report()

        variables = list(self.resources) + ["service"]
        domain = self.state_domain

        # Exact enumeration is feasible for small graphs; fall back to loopy BP.
        total_states = len(domain) ** len(variables)
        if total_states <= 20000:
            marginals, posterior = self._exact_enumeration(variables, domain)
        else:
            marginals, posterior = self._loopy_belief_propagation(variables, domain)

        self.component_marginals = {c: float(marginals.get(c, 0.5)) for c in self.resources}
        self.posterior_service_trust = float(posterior)
        self.convergence_status = "converged"
        return self._report()

    def _exact_enumeration(
        self, variables: List[str], domain: Tuple[float, ...]
    ) -> Tuple[Dict[str, float], float]:
        import itertools

        # Compute unnormalized marginals via enumeration over all assignments.
        var_index = {v: i for i, v in enumerate(variables)}
        sums = {v: 0.0 for v in variables}
        service_weight_sum = 0.0
        total = 0.0

        for combo in itertools.product(domain, repeat=len(variables)):
            assignment = dict(zip(variables, combo))
            w = self._joint_weight(assignment)
            total += w
            for v in variables:
                sums[v] += w * combo[var_index[v]]
            service_weight_sum += w * combo[var_index["service"]]

        if total <= 0:
            total = 1.0
        marginals = {v: sums[v] / total for v in variables}
        posterior = service_weight_sum / total
        return marginals, posterior

    def _loopy_belief_propagation(
        self, variables: List[str], domain: Tuple[float, ...]
    ) -> Tuple[Dict[str, float], float]:
        """Fallback loopy belief propagation for larger graphs.

        Mean-field updates:
          * component c: belief[c] prop phi_c(Z_c, E_c) * prod_psi_edges E_{Z_n}[psi(Z_c, Z_n)]
          * service s:   belief[s] prop phi_s(Z_s) * prod_c E_{Z_c}[psi(Z_c, Z_s)]
        """
        # Build adjacency: variable -> list of neighboring variables (via psi edges).
        neighbors = {v: [] for v in variables}
        for u, v in self.dependency_edges:
            if u in neighbors and v in neighbors:
                neighbors[u].append(v)
                neighbors[v].append(u)

        # Initialize beliefs from local evidence (not uniform) so inference moves.
        beliefs = {}
        for v in variables:
            if v == "service":
                beliefs[v] = {d: 1.0 / len(domain) for d in domain}
            else:
                comp_evidence = self.evidence.get(v, {})
                raw = {d: self._phi_c(d, comp_evidence) for d in domain}
                z = sum(raw.values()) or 1.0
                beliefs[v] = {d: raw[d] / z for d in domain}

        for _ in range(self.max_iterations):
            new_beliefs = {v: {d: 0.0 for d in domain} for v in variables}
            for v in variables:
                acc = {d: 1.0 for d in domain}
                if v == "service":
                    # Service unary evidence from self.service_evidence.
                    acc = {
                        d: self._phi_s(d, {}, self.service_evidence)
                        for d in domain
                    }
                    # Couple to every supporting component via psi.
                    for c in self.resources:
                        if c not in beliefs:
                            continue
                        nb = beliefs[c]
                        for d in domain:
                            exp_psi = sum(
                                nb[zc] * self._psi_uv(zc, d) for zc in domain
                            )
                            acc[d] *= exp_psi
                else:
                    comp_evidence = self.evidence.get(v, {})
                    acc = {d: self._phi_c(d, comp_evidence) for d in domain}
                    # Couple to each dependency neighbor via psi.
                    for nbr in neighbors[v]:
                        nb = beliefs[nbr]
                        for d in domain:
                            exp_psi = sum(
                                nb[zn] * self._psi_uv(d, zn) for zn in domain
                            )
                            acc[d] *= exp_psi
                # Normalize.
                z = sum(acc.values()) or 1.0
                for d in domain:
                    new_beliefs[v][d] = acc[d] / z
            beliefs = new_beliefs

        marginals = {
            v: sum(d * beliefs[v][d] for d in domain) for v in variables
        }
        posterior = marginals["service"]
        return marginals, posterior

    def _report(self) -> Dict[str, Any]:
        return {
            "service_id": self.service_id,
            "posterior_service_trust": self.posterior_service_trust,
            "component_marginals": dict(self.component_marginals),
            "convergence_status": self.convergence_status,
            "resources": list(self.resources),
            "dependencies": len(self.dependencies),
        }

    # -- public API ----------------------------------------------------------

    def assess(self, binding: Optional[Any] = None) -> VerticalAssessment:
        """Produce a VerticalAssessment from current evidence."""
        report = self.infer()
        return VerticalAssessment(
            transaction_id=getattr(binding, "transaction_id", self.service_id),
            service_id=self.service_id,
            timestamp=int(os.environ.get("TIME_STEP", "0")),
            posterior_service_trust=report["posterior_service_trust"],
            component_marginals=report["component_marginals"],
            factor_graph_version="v1",
            convergence_status=report["convergence_status"],
        )


def build_service_dependency_dag(
    dependencies: Iterable[ServiceDependency],
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Utility: extract resources and dependency edges from a list of dependencies.

    Returns (resources, edges) where edges are (supporting, dependent).
    """
    resources = set()
    edges = []
    for dep in dependencies:
        if not dep.active:
            continue
        resources.add(dep.supporting_resource_id)
        edges.append((dep.supporting_resource_id, dep.dependent_entity_id))
    return sorted(resources), edges
