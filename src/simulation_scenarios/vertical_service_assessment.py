#!/usr/bin/env python3
"""
Shared vertical trust assessment for S2/S3 scenarios.

Implements the reconciled single-engine vertical model:

* One shared ServiceScopedFactorGraph engine computes vertical trust for both
  S2 (infrastructure-only) and S3 (joint) scenarios.
* Vertical trust = infrastructure-supported service assurance T_V(s,t) =
  E[Z_s | E(t), G_D^s], derived from a service-specific dependency DAG and
  component-level QoS evidence.
* NO external per-device failure penalty (apply_failure_to_path is retired as
  a final scorer; kept only as a named baseline).
* NO per-step cap or [0.2, 0.9] clipping of device-level vertical scores.
* WAN is included only when a service binding actually requires it.
* Cloud execution resources are assessed as Cloud_Runtime trustees; the TMS
  (trust authority) is never an assessed node.
* Failure injection changes a component's evidence-generating state; the
  posterior propagates only through bound service dependencies.

Generic (application-independent). Smart Parking is an illustrative case study.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from trust_computation.service_scoped_factor_graph import (
    ServiceScopedFactorGraph,
    ServiceDependency,
    EvidenceRecord,
    ServiceBinding,
    VerticalAssessment,
    EPS,
)

logger = logging.getLogger("VerticalServiceAssessment")


@dataclass
class DeviceServiceBinding:
    """A device's binding to the infrastructure resources serving one service."""

    device_id: str
    service_id: str
    radio_id: Optional[str] = None
    mec_id: Optional[str] = None
    wan_id: Optional[str] = None      # None if service does not use WAN
    cloud_runtime_id: Optional[str] = None
    # QoS requirement vector of the service this device is bound to
    # (from the service template, see simulation_data/service_model.py).
    # Used by the path-aggregation engine to score end-to-end quality.
    qos_requirement: Optional[Dict[str, float]] = None

    def path(self) -> List[str]:
        """Ordered component ids this device's service traverses."""
        return [
            p for p in (self.radio_id, self.mec_id, self.wan_id, self.cloud_runtime_id)
            if p
        ]


def build_deterministic_bindings(
    device_ids: List[str],
    radio_nodes: List[Dict[str, Any]],
    mec_servers: List[Dict[str, Any]],
    wan_nodes: List[Dict[str, Any]],
    cloud_servers: List[Dict[str, Any]],
    wan_required: bool = False,
    seed: int = 0,
    requirements: Optional[Dict[str, Dict[str, float]]] = None,
    device_paths: Optional[Dict[str, Any]] = None,
) -> List[DeviceServiceBinding]:
    """Bind each device to a deterministic infrastructure path.

    Args:
        requirements: optional ``device_id -> qos_requirement``. When supplied,
            each binding carries the requester's requirement vector so the
            path-aggregation engine can score end-to-end quality against it.
        device_paths: optional canonical per-device path arrays from the data
            generator (keys radio/mec/wan/cloud, and optional uses_wan/uses_cloud
            boolean flags). Optional WAN/Cloud use -1 as the ABSENCE sentinel (and
            0 is a valid component index); bindings set wan_id/cloud_runtime_id to
            None when absent. When supplied, these generator paths are the single
            canonical source (instead of the region-based fallback below).
    """
    # Canonical path from the generator, if provided: single source of truth.
    if device_paths is not None:
        def _idx(layer: str) -> List[int]:
            arr = device_paths.get(layer)
            if arr is None:
                return []
            return [int(x) for x in np.asarray(arr).ravel()]

        r_idx = _idx("radio")
        m_idx = _idx("mec")
        c_idx = _idx("cloud")
        w_idx = _idx("wan")
        uses_wan = device_paths.get("uses_wan")
        uses_cloud = device_paths.get("uses_cloud")
        if uses_wan is None:
            uses_wan = [x >= 0 for x in w_idx] if w_idx else []
        if uses_cloud is None:
            uses_cloud = [x >= 0 for x in c_idx] if c_idx else []

        def _entity(layer: str, idx: int, nodes: List[Dict[str, Any]]) -> Optional[str]:
            if idx is None or idx < 0 or idx >= len(nodes):
                return None
            return nodes[idx].get("entity_id")

        bindings: List[DeviceServiceBinding] = []
        for di, device_id in enumerate(device_ids):
            radio_id = _entity("radio", r_idx[di], radio_nodes) if di < len(r_idx) else None
            mec_id = _entity("mec", m_idx[di], mec_servers) if di < len(m_idx) else None
            wan_id = _entity("wan", w_idx[di], wan_nodes) if (di < len(w_idx) and uses_wan[di]) else None
            cloud_id = _entity("cloud", c_idx[di], cloud_servers) if (di < len(c_idx) and uses_cloud[di]) else None
            bindings.append(
                DeviceServiceBinding(
                    device_id=device_id,
                    service_id="default_service",
                    radio_id=radio_id,
                    mec_id=mec_id,
                    wan_id=wan_id,
                    cloud_runtime_id=cloud_id,
                    qos_requirement=(requirements or {}).get(device_id),
                )
            )
        return bindings

    rng = np.random.default_rng(seed)
    n_radio = max(1, len(radio_nodes))
    n_mec = max(1, len(mec_servers))
    n_wan = max(1, len(wan_nodes)) if wan_nodes else 0
    n_cloud = max(1, len(cloud_servers))

    # Deterministic region count: one region per ~ceil(devices / max(1, radio_nodes))
    devices_per_region = max(1, int(np.ceil(len(device_ids) / max(1, n_radio))))
    num_regions = max(1, int(np.ceil(len(device_ids) / devices_per_region)))

    # Partition radio/mec among regions (sparse, many-to-many at full scale).
    radio_region = [i % n_radio for i in range(num_regions)]
    mec_region = [i % n_mec for i in range(num_regions)]

    bindings: List[DeviceServiceBinding] = []
    for di, device_id in enumerate(device_ids):
        region = di // devices_per_region
        region = min(region, num_regions - 1)
        radio_id = radio_nodes[radio_region[region % len(radio_region)]]["entity_id"]
        mec_id = mec_servers[mec_region[region % len(mec_region)]]["entity_id"]
        wan_id = (
            wan_nodes[int(rng.integers(0, n_wan))]["entity_id"]
            if (wan_required and n_wan > 0)
            else None
        )
        cloud_runtime_id = cloud_servers[int(rng.integers(0, n_cloud))]["entity_id"]
        bindings.append(
            DeviceServiceBinding(
                device_id=device_id,
                service_id="default_service",
                radio_id=radio_id,
                mec_id=mec_id,
                wan_id=wan_id,
                cloud_runtime_id=cloud_runtime_id,
                qos_requirement=(requirements or {}).get(device_id),
            )
        )
    return bindings


def build_service_dependencies(
    bindings: List[DeviceServiceBinding],
    service_id: str = "default_service",
    wan_required: bool = False,
) -> List[ServiceDependency]:
    """Build the service-specific dependency DAG.

    Edges (supporting_resource -> service) express functional prerequisites:
    the service's assurance depends on the health of its supporting resources.
    This is a functional dependency, NOT a trustor/trustee relationship and
    NOT packet direction.

    WAN is included only when the service actually requires it
    (wan_required).  All resources are retained; only the mapping changes.
    """
    deps: List[ServiceDependency] = []
    seen_resources = set()

    for b in bindings:
        for rid in (b.radio_id, b.mec_id, b.cloud_runtime_id):
            if rid and rid not in seen_resources:
                seen_resources.add(rid)
                deps.append(
                    ServiceDependency(
                        service_id=service_id,
                        dependent_entity_id="service",
                        supporting_resource_id=rid,
                        dependency_type="functional",
                        required=True,
                        weight=1.0,
                    )
                )
        if wan_required and b.wan_id and b.wan_id not in seen_resources:
            seen_resources.add(b.wan_id)
            deps.append(
                ServiceDependency(
                    service_id=service_id,
                    dependent_entity_id="service",
                    supporting_resource_id=b.wan_id,
                    dependency_type="connectivity",
                    required=False,
                    weight=0.7,
                )
            )
    return deps


def build_interlayer_dependencies(
    bindings: List[DeviceServiceBinding],
    service_id: str = "default_service",
) -> List[ServiceDependency]:
    """Build inter-layer (component -> component) dependency edges.

    These make the factor graph a layered DAG (radio -> mec -> wan -> cloud)
    rather than a star, so that a component's trust can be conditioned on the
    infrastructure above/below it (e.g. an MEC conditioned on its WAN/cloud
    support), using the telemetry/measurements those upstream nodes provide.

    Edges are derived from each device's ordered path (radio, mec, wan?, cloud?),
    linked so that the **upstream** (cloud-ward) node supports the **downstream**
    (device-ward) node: cloud->wan, wan->mec, mec->radio. This is a *functional
    layer* dependency (supporting resource -> dependent resource), consistent
    with the rest of the model — NOT a trustor/trustee or packet-direction
    relation. It lets the factor graph condition a component (e.g. MEC) on the
    infrastructure above it (WAN/cloud), i.e. inter-layer/upstream factorization.
    """
    deps: List[ServiceDependency] = []
    seen_edges = set()
    for b in bindings:
        path = b.path()  # device-ward -> cloud-ward: [radio, mec, wan?, cloud?]
        # upstream -> downstream: reversed path consecutive pairs
        up = list(reversed(path))  # [cloud?, wan?, mec, radio]
        for u, v in zip(up, up[1:]):
            if u == v:
                continue
            key = (u, v)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            deps.append(
                ServiceDependency(
                    service_id=service_id,
                    dependent_entity_id=v,      # v (downstream) depends on u (upstream)
                    supporting_resource_id=u,  # u (upstream) supports v
                    dependency_type="interlayer",
                    required=True,
                    weight=1.0,
                )
            )
    return deps


def build_evidence_records(
    infrastructure: Dict[str, List[Dict[str, Any]]],
    timestamp: int,
    service_id: str = "default_service",
    path_scope: Optional[Dict[str, set]] = None,
    include_telemetry: bool = False,
) -> List[EvidenceRecord]:
    """Convert infrastructure component QoS into normalized EvidenceRecords.

    Maps component fields to health-normalized [0,1] metrics so that higher
    always means healthier.  This keeps the factor engine metric-agnostic.

    Evidence scope (important)
    --------------------------
    By default this emits **per-component, per-time-step** records sourced from
    ``{layer}_monitor``. That answers "what does each component's own monitor
    report?" — it is *not* path-scoped and carries no transaction identity.

    When ``path_scope`` is supplied — ``{component_id: {"device_id", ...}}`` —
    the same metrics are additionally emitted as **path-scoped** records whose
    ``provenance`` names the devices whose service paths traverse that
    component. That is what makes a component's evidence attributable to the
    service transactions that depend on it (see doc 11 §4, PathEvidenceRecord).

    When ``include_telemetry`` is True, each component's self-reported
    ``trust_level`` is additionally emitted as a ``{layer}_self_report`` record,
    so the factor graph uses the node's own telemetry **beside** the calculated
    QoS indicators (dual evidence).

    Args:
        infrastructure: component lists per layer.
        timestamp: simulation time step.
        service_id: service the evidence belongs to.
        path_scope: optional component -> dependent device ids. When given,
            path-scoped duplicate records are emitted with
            ``provenance="path:device:..."``.
        include_telemetry: also emit each component's self-reported
            ``trust_level`` as a ``{layer}_self_report`` record.
    """
    records: List[EvidenceRecord] = []
    path_scope = path_scope or {}

    def emit(comp: Dict[str, Any], layer: str, metric_map: List[Tuple[str, str]]) -> None:
        cid = comp.get("entity_id") or comp.get("id") or layer
        dependents = path_scope.get(cid)
        for metric_name, field_name in metric_map:
            if field_name in comp:
                records.append(
                    EvidenceRecord(
                        timestamp=timestamp,
                        component_id=cid,
                        service_id=service_id,
                        metric_name=metric_name,
                        metric_value=float(comp[field_name]),
                        metric_unit="ratio",
                        source_id=f"{layer}_monitor",
                        provenance=(
                            f"path:{cid}:" + ",".join(sorted(dependents))
                            if dependents else f"{layer}_monitor"
                        ),
                    )
                )
        if include_telemetry and "trust_level" in comp:
            # Self-reported telemetry (the node's own trust_level), kept BESIDE
            # the calculated QoS indicators above (dual evidence).
            records.append(
                EvidenceRecord(
                    timestamp=timestamp,
                    component_id=cid,
                    service_id=service_id,
                    metric_name="trust_level",
                    metric_value=float(comp["trust_level"]),
                    metric_unit="ratio",
                    source_id=f"{layer}_self_report",
                    provenance=(
                        f"path:{cid}:" + ",".join(sorted(dependents))
                        if dependents else f"{layer}_self_report"
                    ),
                )
            )

    for mec in infrastructure.get("mec_servers", []):
        emit(
            mec,
            "MEC",
            [
                ("cpu_utilization", "cpu_utilization"),
                ("success_rate", "success_rate"),
                ("processing_latency", "proc_latency"),
                ("availability", "availability"),
            ],
        )
    for cloud in infrastructure.get("cloud_servers", []):
        emit(
            cloud,
            "Cloud_Runtime",
            [
                ("cpu_utilization", "cpu_utilization"),
                ("success_rate", "success_rate"),
                ("processing_latency", "processing_latency"),
                ("availability", "availability"),
            ],
        )
    for radio in infrastructure.get("radio_nodes", []):
        emit(
            radio,
            "Radio",
            [
                ("packet_loss", "packet_loss"),
                ("availability", "availability"),
                ("reliability", "reliability"),
                # Bandwidth is higher-is-better; normalize against a nominal 100 Mbps so a
                # degraded radio (e.g. 30 Mbps) is clearly distinguished from normal (100 Mbps).
                ("bandwidth", "bandwidth"),
                # Signal strength (dBm) is higher-is-better (less negative = better); map to [0,1].
                ("signal_strength", "signal_strength"),
            ],
        )
    for wan in infrastructure.get("wan_nodes", []):
        emit(
            wan,
            "WAN",
            [
                ("packet_loss", "packet_loss_rate"),
                ("latency", "latency"),
                ("bandwidth", "bandwidth"),
                ("availability", "availability"),
            ],
        )
    return records


def assess_vertical_trust(
    engine: ServiceScopedFactorGraph,
    bindings: List[DeviceServiceBinding],
    device_id: str,
) -> float:
    """Return T_V for the service that a device is bound to.

    All devices bound to the same service receive the same service-level
    vertical trust (infrastructure-supported service assurance).  This is the
    shared, single-engine result used by both S2 and S3.
    """
    # Find the binding(s) for this device.
    device_bindings = [b for b in bindings if b.device_id == device_id]
    if not device_bindings:
        return 0.5
    # Use the first binding's service (services are per-device in this scope).
    svc = device_bindings[0].service_id
    # Re-run inference scoped to this service if needed; here we trust the
    # engine's current posterior_service_trust.
    return float(engine.posterior_service_trust)


class SharedVerticalAssessor:
    """Builds and runs one shared vertical engine for a scenario.

    S2 and S3 both instantiate this class; because they use the same engine
    class and the same evidence/dependency inputs under matched conditions,
    their vertical trust trajectories are identical (S2/E2 and S3/E3
    vertical invariance).
    """

    def __init__(
        self,
        service_id: str = "default_service",
        seed: int = 0,
        wan_required: bool = False,
        state_domain: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
        config=None,
    ):
        self.service_id = service_id
        self.seed = seed
        self.wan_required = wan_required
        self.state_domain = state_domain
        self.config = config
        # Inter-layer/upstream factorization + dual (telemetry + QoS) evidence,
        # both config-gated (default OFF = current star/own-QoS-only behavior).
        self.enable_interlayer_factorization = self._flag(
            "interlayer_factorization", default=False
        )
        self._layered_component_marginals = {}
        # Self-reported telemetry (trust_level): configurable. Default
        # "report_only" = the self-reported KPI is emitted/reported as evidence
        # (for analysis/reporting) but NOT used in the factor-graph computation
        # (it is excluded from the engine evidence and would be neutralized to 0.5
        # anyway). "include" = use it in the computation (legacy behavior).
        self.self_report_telemetry_mode = self._flag_str(
            "self_report_telemetry_mode", default="report_only"
        )
        # Back-compat bool: True only when the mode includes it in computation.
        self.use_self_report_telemetry = (
            self.self_report_telemetry_mode == "include"
        )
        self.engine: Optional[ServiceScopedFactorGraph] = None
        self.bindings: List[DeviceServiceBinding] = []
        self.dependencies: List[ServiceDependency] = []
        self.last_assessment: Optional[VerticalAssessment] = None
        self.last_path_scope: Dict[str, set] = {}
        self.last_path_quality_detail: List[Dict[str, Any]] = []
        self.last_timestamp: int = 0
        # F4b shared-cause attribution (diagnostic, P4).
        self.last_attribution = None

    def _flag(self, key: str, default: bool = False) -> bool:
        """Read a boolean sub-flag under joint_trust_scenario.infrastructure.

        Looks in joint_trust_scenario.infrastructure.<key> and, as a fallback,
        vertical_trust.<key> on the loaded config. Absent -> default.
        """
        if self.config is None:
            return default
        jt = getattr(self.config, "joint_trust_scenario_config", None) or {}
        infra = jt.get("infrastructure", {}) if isinstance(jt, dict) else {}
        if isinstance(infra, dict) and key in infra:
            return bool(infra[key])
        try:
            vt = self.config.get_vertical_trust_config()
        except Exception:
            vt = None
        if isinstance(vt, dict) and key in vt:
            return bool(vt[key])
        return default

    def _flag_str(self, key: str, default: str = "report_only") -> str:
        """Read a string sub-flag under joint_trust_scenario.infrastructure."""
        if self.config is None:
            return default
        jt = getattr(self.config, "joint_trust_scenario_config", None) or {}
        infra = jt.get("infrastructure", {}) if isinstance(jt, dict) else {}
        if isinstance(infra, dict) and key in infra:
            return str(infra[key])
        try:
            vt = self.config.get_vertical_trust_config()
        except Exception:
            vt = None
        if isinstance(vt, dict) and key in vt:
            return str(vt[key])
        return default

    @staticmethod
    def _is_self_report_record(rec: "EvidenceRecord") -> bool:
        """True if the record is a node's self-reported trust (telemetry)."""
        return rec.metric_name == "trust_level" or (
            rec.source_id or ""
        ).endswith("_self_report")

    def _engine_evidence(self, evidence: List["EvidenceRecord"]) -> List["EvidenceRecord"]:
        """Filter self-reported telemetry out of the engine evidence unless the mode
        is 'include' (default 'report_only' reports it but does not compute with it)."""
        if self.self_report_telemetry_mode == "include":
            return evidence
        return [r for r in evidence if not self._is_self_report_record(r)]

    def setup(
        self,
        device_ids: List[str],
        infrastructure: Dict[str, List[Dict[str, Any]]],
        timestamp: int,
        device_requirements: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        """Bind devices to paths and build the shared vertical engine.

        Args:
            device_requirements: optional ``device_id -> qos_requirement``. When
                given, bindings carry the requester's requirement vector, which
                the path-aggregation engine scores end-to-end quality against.
        """
        radio_nodes = infrastructure.get("radio_nodes", [])
        mec_servers = infrastructure.get("mec_servers", [])
        wan_nodes = infrastructure.get("wan_nodes", [])
        cloud_servers = infrastructure.get("cloud_servers", [])

        # Resolve each device's service requirement from its record, so the
        # path-aggregation engine can score end-to-end quality against what the
        # requester actually needed (service template QoS profile). Use the
        # resolved requirements as the source of truth; fall back to the caller's
        # device_requirements only if resolution yielded none (e.g., no records).
        requirements = self._resolve_requirements(device_ids)
        if not requirements and device_requirements:
            requirements = dict(device_requirements)
        if requirements:
            logger.info(
                "SharedVerticalAssessor: %d/%d devices carry a QoS requirement",
                len(requirements), len(device_ids),
            )

        self.bindings = build_deterministic_bindings(
            device_ids, radio_nodes, mec_servers, wan_nodes, cloud_servers,
            wan_required=self.wan_required, seed=self.seed,
            requirements=requirements,
            device_paths=infrastructure.get("device_paths"),
        )
        self.dependencies = build_service_dependencies(
            self.bindings, service_id=self.service_id, wan_required=self.wan_required
        )
        if self.enable_interlayer_factorization:
            # Extend the star into a layered DAG (radio->mec->wan->cloud) so the
            # factor graph factorizes inter-layer/upstream factors (a component
            # conditioned on the infrastructure above it).
            self.dependencies = self.dependencies + build_interlayer_dependencies(
                self.bindings, service_id=self.service_id
            )
            logger.info(
                "SharedVerticalAssessor: inter-layer factorization ON "
                "(%d interlayer edges added)", len(build_interlayer_dependencies(self.bindings, service_id=self.service_id)),
            )

        # Path-scoped evidence (doc 11 §4 / file 14 §3 option C).
        #
        # Two things happen here:
        #   1. the component evidence is annotated with the devices whose paths
        #      traverse each component (provenance only — same values);
        #   2. a **path-composed end-to-end quality** is computed per device
        #      path and pushed into the engine as SERVICE evidence, so phi_s
        #      constrains Z_s by real end-to-end quality rather than by the
        #      mean of component metrics.
        #
        # Without (2) the path scope is recorded but never consumed, and the
        # results are identical to the pre-path implementation.
        try:
            self.last_path_scope = self._build_path_scope()
        except Exception as exc:  # pragma: no cover
            logger.debug("Path scope unavailable: %s", exc)
            self.last_path_scope = {}

        evidence = build_evidence_records(
            infrastructure, timestamp, service_id=self.service_id,
            include_telemetry=True,
        )
        if self.last_path_scope:
            evidence.extend(build_evidence_records(
                infrastructure, timestamp,
                service_id=self.service_id,
                path_scope=self.last_path_scope,
                include_telemetry=True,
            ))

        # Path-composed service quality -> phi_s evidence.
        path_quality = self._compute_path_quality(infrastructure)
        if path_quality:
            logger.info(
                "SharedVerticalAssessor: path-composed service quality = %.4f "
                "(from %d device paths)",
                path_quality, len(path_quality_meta := self.last_path_quality_detail),
            )

        # Inter-layer factorization adds upstream edges for the factorized analysis,
        # but those marginals are compressed by the layered mean-field BP and do
        # NOT reflect per-component failures. Trust/per-layer values therefore use
        # the star (failure-aware) marginals; layered marginals are kept separately
        # for diagnostics and never feed the reported trust.
        star_dependencies = build_service_dependencies(
            self.bindings, service_id=self.service_id, wan_required=self.wan_required
        )
        self.engine = ServiceScopedFactorGraph(
            service_id=self.service_id,
            dependencies=star_dependencies,
            evidence=self._engine_evidence(evidence),
            state_domain=self.state_domain,
        )
        self._layered_component_marginals = {}
        if self.enable_interlayer_factorization:
            layered_engine = ServiceScopedFactorGraph(
                service_id=self.service_id,
                dependencies=self.dependencies,
                evidence=self._engine_evidence(evidence),
                state_domain=self.state_domain,
            )
            self._layered_component_marginals = dict(
                layered_engine.assess().component_marginals
            )
            logger.info(
                "SharedVerticalAssessor: inter-layer factorization ON "
                "(%d interlayer edges); trust uses star marginals, layered "
                "marginals retained for diagnostics only",
                len(build_interlayer_dependencies(self.bindings, service_id=self.service_id)),
            )
        if path_quality:
            self.engine.set_service_evidence({"path_quality": path_quality})
        self.last_assessment = self.engine.assess()

        # F4b: shared-cause attribution. Runs after inference and never feeds
        # back into it, so it cannot destabilise trust.
        try:
            self.attribute_shared_causes(infrastructure, timestamp)
        except Exception as exc:  # pragma: no cover
            logger.debug("Shared-cause attribution unavailable: %s", exc)
        logger.info(
            "SharedVerticalAssessor: %d bindings, %d dependencies, T_V=%.4f",
            len(self.bindings), len(self.dependencies), self.last_assessment.posterior_service_trust,
        )

    def _compute_path_quality(
        self, infrastructure: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[float]:
        """End-to-end quality of the service, composed over the device paths.

        For each device binding, ``path_evidence.build_path_evidence`` produces
        a path-scoped record whose ``quality`` is the requirement-relative
        delivery quality. This method aggregates those into one service-level
        scalar, which becomes the unary evidence for ``phi_s``.

        Aggregation is the **mean of per-path quality**, so a service is judged
    by how well it served its devices overall. (F5 later applies the
    weakest-link geometric mean per device — this is the service-level view,
    not the per-device one.)

    Returns ``None`` when no path evidence can be built, so callers keep the
    previous behaviour rather than injecting a hollow value.
    """
        try:
            from simulation_scenarios.path_evidence import build_path_evidence
        except Exception as exc:  # pragma: no cover
            logger.debug("path_evidence unavailable: %s", exc)
            return None

        # Requirement vector: take it from the first device that has one.
        requirement: Dict[str, float] = {}
        for b in self.bindings or []:
            dev = getattr(b, "device_id", None)
            if dev is None:
                continue
            req = getattr(b, "qos_requirement", None)
            if req:
                requirement = dict(req)
                break

        qualities: List[float] = []
        detail: List[Dict[str, Any]] = []
        for b in self.bindings or []:
            path = [
                getattr(b, "radio_id", None),
                getattr(b, "mec_id", None),
                getattr(b, "wan_id", None),
                getattr(b, "cloud_runtime_id", None),
            ]
            path = [p for p in path if p]
            if not path:
                continue
            rec = build_path_evidence(
                transaction_id=f"{getattr(b, 'device_id', '?')}@PATH",
                device_id=str(getattr(b, "device_id", "?")),
                service_id=self.service_id,
                path=path,
                infrastructure=infrastructure,
                requirement=requirement,
                timestamp=getattr(self, "last_timestamp", 0),
            )
            if rec is None:
                continue
            qualities.append(float(rec.quality))
            detail.append({"device_id": rec.device_id, "quality": rec.quality})

        self.last_path_quality_detail = detail
        if not qualities:
            return None
        return float(sum(qualities) / len(qualities))

    def refresh_evidence(
        self,
        infrastructure: Dict[str, List[Dict[str, Any]]],
        timestamp: int,
    ) -> None:
        """Update component evidence (e.g. after a failure) and re-run inference.

        The failure has changed a component's evidence-generating state; the
        posterior propagates through bound service dependencies only.
        """
        if self.engine is None:
            raise RuntimeError("Assessor not set up; call setup() first.")
        self.last_timestamp = timestamp
        evidence = build_evidence_records(
            infrastructure, timestamp, service_id=self.service_id,
            include_telemetry=True,
        )
        if getattr(self, "last_path_scope", None):
            evidence.extend(build_evidence_records(
                infrastructure, timestamp,
                service_id=self.service_id,
                path_scope=self.last_path_scope,
                include_telemetry=True,
            ))
        # Self-reported telemetry is reported (in the evidence/analysis) but,
        # by default ("report_only"), excluded from the engine computation.
        self.engine.ingest_evidence(self._engine_evidence(evidence))

        # Re-derive path-composed service quality so phi_s tracks the new state.
        path_quality = self._compute_path_quality(infrastructure)
        if path_quality is not None:
            self.engine.set_service_evidence({"path_quality": path_quality})

        self.last_assessment = self.engine.assess()

        # F4b: refresh shared-cause attribution on the new evidence.
        try:
            self.attribute_shared_causes(infrastructure, timestamp)
        except Exception as exc:  # pragma: no cover
            logger.debug("Shared-cause attribution unavailable: %s", exc)

    def _resolve_requirements(self, device_ids: List[str]) -> Dict[str, Dict[str, float]]:
        """Read each device's QoS requirement from its device record.

        Devices are annotated at generation time (T1.1) with ``service_type``
        and ``qos_requirement``. This resolves the same data onto the binding,
        so the path engine scores against the requester's real expectation.
        """
        out: Dict[str, Dict[str, float]] = {}
        device_data = getattr(self, "device_data", None)
        if not device_data:
            return out
        index = {d.get("device_id"): d for d in device_data if isinstance(d, dict)}
        for dev_id in device_ids or []:
            rec = index.get(dev_id)
            if not rec:
                continue
            req = rec.get("qos_requirement")
            if isinstance(req, dict) and req:
                out[dev_id] = {k: float(v) for k, v in req.items()}
        return out

    def attribute_shared_causes(
        self,
        infrastructure: Dict[str, List[Dict[str, Any]]],
        timestamp: int = 0,
    ):
        """F4b: rank components by their share of failed transactions.

        Diagnostic only — never modifies trust values. See
        ``trust_computation/shared_cause_attribution.py``.
        """
        from trust_computation.shared_cause_attribution import (
            attribute_shared_causes as _attribute,
        )
        report = _attribute(self.bindings, infrastructure, timestamp=timestamp)
        self.last_attribution = report
        return report

    def _build_path_scope(self) -> Dict[str, set]:
        """component_id -> set of device_ids whose service path uses it.

        This is the provenance that turns global component telemetry into
        path-scoped evidence (doc 11 §4). Built from the bindings the assessor
   already computed, so it costs nothing extra and cannot disagree with F5.
        """
        scope: Dict[str, set] = {}
        for b in getattr(self, "bindings", []) or []:
            dev = str(getattr(b, "device_id", "") or "")
            if not dev:
                continue
            for attr in ("radio_id", "mec_id", "wan_id", "cloud_runtime_id"):
                cid = getattr(b, attr, None)
                if cid:
                    scope.setdefault(cid, set()).add(dev)
        return scope

    def device_vertical_trust(self, device_id: str) -> float:
        if self.last_assessment is None:
            return 0.5
        return float(self.last_assessment.posterior_service_trust)

    def all_device_vertical_trust(self, device_ids: List[str]) -> np.ndarray:
        tv = self.last_assessment.posterior_service_trust if self.last_assessment else 0.5
        return np.full(len(device_ids), float(tv), dtype=float)

    @property
    def component_marginals(self) -> Dict[str, float]:
        if self.last_assessment is None:
            return {}
        return dict(self.last_assessment.component_marginals)
