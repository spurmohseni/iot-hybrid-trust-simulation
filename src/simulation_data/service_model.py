"""
Service-specific system model for the hybrid IoT trust framework.

Implements the three-level model from the reconciled architectural decision:

Level 1 — Service template (G_A^s): task graph, device roles, QoS profile,
         placement constraints, dependency logic.
Level 2 — Service request instance (G_H^{s,r}): actual device bindings for
         a particular request invocation.
Level 3 — Resource binding (G_V^{s,r}): mapping tasks to actual radio/MEC/WAN/
         cloud resources.

The three derived graphs:
- G_A^s: Application task composition (service template level)
- G_H^{s,r}: Device interaction graph (behavioral/horizontal, per request)
- G_V^{s,r}: Infrastructure dependency DAG (vertical, per request)

Generic (application-independent). Smart Parking is an explanatory case study,
not a system boundary.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Set, Tuple
from enum import Enum


class DependencyLogic(str, Enum):
    """Semantics of a dependency edge in the infrastructure DAG."""
    AND = "and"                    # every listed dependency is required
    OR = "or"                      # any one of the alternatives is sufficient
    K_OF_N = "k_of_n"              # at least k of n resources required
    CONDITIONAL = "conditional"    # required only when a task/mode is active


class DeviceRole(str, Enum):
    """Generic functional role of a device in a service request."""
    SENSOR = "sensor"              # generates observations or data
    AGGREGATOR = "aggregator"      # collects/combines device outputs
    CONTROLLER = "controller"      # makes application-level decisions
    ACTUATOR = "actuator"          # performs a physical action
    GATEWAY = "gateway"            # application/connectivity gateway


@dataclass
class ServiceTemplate:
    """Service template — defines a type of service, not one execution.

    Level 1 of the three-level model. Independent of specific device IDs
    and infrastructure nodes. Reusable across many request instances.
    """
    service_type_id: str
    task_graph: Dict[str, List[str]]            # task_id -> [dependent_task_ids]
    device_roles: List[DeviceRole]              # required capabilities
    qos_profile: Dict[str, float]               # {max_latency_ms, min_reliability, ...}
    placement_constraints: List[str]            # where tasks can execute (device/edge/cloud)
    dependency_logic: DependencyLogic           # AND / OR / k_of_n / conditional
    security_profile: List[str]                 # e.g. ["authenticated_devices"]
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "service_type_id": self.service_type_id,
            "task_graph": self.task_graph,
            "device_roles": [r.value for r in self.device_roles],
            "qos_profile": self.qos_profile,
            "placement_constraints": self.placement_constraints,
            "dependency_logic": self.dependency_logic.value,
            "security_profile": self.security_profile,
            "description": self.description,
        }


@dataclass
class DeviceRoleBinding:
    """Binding of a device to a role within a service request."""
    role: DeviceRole
    device_ids: List[str]


@dataclass
class ServiceRequest:
    """Service request instance — a concrete execution of a template.

    Level 2 of the three-level model. Binds abstract roles/tasks to actual
    devices for one execution window.
    """
    request_id: str
    service_type_id: str
    created_at: float
    device_bindings: List[DeviceRoleBinding]      # role -> devices
    qos_requirements: Dict[str, float]            # per-request override of template
    task_instances: List[str]                     # active tasks from template graph

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "service_type_id": self.service_type_id,
            "created_at": self.created_at,
            "device_bindings": [
                {"role": b.role.value, "device_ids": b.device_ids}
                for b in self.device_bindings
            ],
            "qos_requirements": self.qos_requirements,
            "task_instances": self.task_instances,
        }


@dataclass
class InfrastructureBinding:
    """Binding of a service task to an actual infrastructure resource."""
    task_id: str
    resource_id: str
    resource_type: str          # "radio", "mec", "wan", "cloud_runtime"
    required: bool              # mandatory vs optional dependency


@dataclass
class ServiceBinding:
    """Level 3 binding: service request mapped to actual infrastructure.

    Maps each service request to the radio/MEC/WAN/cloud resources that
    actually serve it. This is the service-specific path association that
    replaces random all-layer assignment.
    """
    request_id: str
    service_type_id: str
    dependencies: List[InfrastructureBinding]   # task -> resource factors
    wan_required: bool = False                   # whether WAN is in the path


@dataclass
class DeviceCapability:
    """Device capabilities and domain assignment."""
    device_id: str
    capabilities: List[str]                  # e.g. ["sensing", "aggregation"]
    deployment_zone: str                     # physical/logical zone
    radio_attachment: Optional[str]          # serving radio node id
    supported_service_roles: List[DeviceRole]  # roles this device can perform
    behavioural_state: str = "normal"        # normal / malfunctioning / adversary


# ---------------------------------------------------------------------------
# Canonical service templates (generic, application-independent)
# ---------------------------------------------------------------------------

def build_periodic_monitoring_template() -> ServiceTemplate:
    """Periodic monitoring service: collect -> aggregate -> analyse -> report.

    Devices: sensor -> aggregator.
    Infrastructure: radio + MEC (edge), optional WAN/cloud for remote reporting.
    """
    return ServiceTemplate(
        service_type_id="periodic_monitoring",
        task_graph={
            "collect_measurements": [],
            "aggregate_measurements": ["collect_measurements"],
            "analyse_results": ["aggregate_measurements"],
            "report_results": ["analyse_results"],
        },
        device_roles=[DeviceRole.SENSOR, DeviceRole.AGGREGATOR],
        qos_profile={
            "max_latency_ms": 150.0,
            "min_reliability": 0.99,
            "max_packet_loss": 0.01,
            "max_data_age_ms": 500.0,
        },
        placement_constraints=["device", "edge", "cloud"],
        dependency_logic=DependencyLogic.AND,
        security_profile=["authenticated_devices"],
        description="Periodic IoT monitoring: collect sensor data, aggregate at edge, "
                    "analyse, and report. Local path can skip WAN/cloud.",
    )


def build_edge_analytics_template() -> ServiceTemplate:
    """Edge analytics: collect -> aggregate -> analyse at edge only.

    Devices: sensor + aggregator (edge).
    Infrastructure: radio + MEC required; WAN/cloud optional/conditional.
    """
    return ServiceTemplate(
        service_type_id="edge_analytics",
        task_graph={
            "collect_measurements": [],
            "aggregate_measurements": ["collect_measurements"],
            "analyse_results": ["aggregate_measurements"],
        },
        device_roles=[DeviceRole.SENSOR, DeviceRole.AGGREGATOR, DeviceRole.CONTROLLER],
        qos_profile={
            "max_latency_ms": 100.0,
            "min_reliability": 0.95,
            "max_packet_loss": 0.02,
            "max_data_age_ms": 300.0,
        },
        placement_constraints=["device", "edge"],
        dependency_logic=DependencyLogic.AND,
        security_profile=["authenticated_devices"],
        description="Edge analytics: all processing at MEC/edge; WAN only for "
                    "optional cloud reporting.",
    )


def build_cloud_coordinated_control_template() -> ServiceTemplate:
    """Cloud-coordinated device control: collect -> aggregate -> analyse ->
    report with full cloud orchestration.

    Devices: sensor + aggregator + controller.
    Infrastructure: radio + MEC + WAN + cloud (full path).
    """
    return ServiceTemplate(
        service_type_id="cloud_coordinated_control",
        task_graph={
            "collect_measurements": [],
            "aggregate_measurements": ["collect_measurements"],
            "analyse_results": ["aggregate_measurements"],
            "report_results": ["analyse_results"],
        },
        device_roles=[DeviceRole.SENSOR, DeviceRole.AGGREGATOR,
                      DeviceRole.CONTROLLER, DeviceRole.ACTUATOR],
        qos_profile={
            "max_latency_ms": 200.0,
            "min_reliability": 0.97,
            "max_packet_loss": 0.005,
            "max_data_age_ms": 1000.0,
        },
        placement_constraints=["device", "edge", "cloud"],
        dependency_logic=DependencyLogic.AND,
        security_profile=["authenticated_devices", "encrypted_transfer"],
        description="Cloud-coordinated control: full path radio->MEC->WAN->cloud "
                    "for applications requiring central orchestration.",
    )


# Registry of all service templates
SERVICE_TEMPLATES: Dict[str, ServiceTemplate] = {
    "periodic_monitoring": build_periodic_monitoring_template(),
    "edge_analytics": build_edge_analytics_template(),
    "cloud_coordinated_control": build_cloud_coordinated_control_template(),
}


def get_service_template(service_type_id: str) -> Optional[ServiceTemplate]:
    """Retrieve a service template by ID."""
    return SERVICE_TEMPLATES.get(service_type_id)


# ---------------------------------------------------------------------------
# QoS requirement vector (vector form, not a single scalar)
# ---------------------------------------------------------------------------

def default_qos_vector() -> Dict[str, float]:
    """Default QoS requirement vector R_s = [L_max, B_min, A_min, P_max, F_max]."""
    return {
        "max_latency_ms": 200.0,
        "min_throughput_mbps": 10.0,
        "min_reliability": 0.95,
        "max_packet_loss": 0.02,
        "max_data_age_ms": 1000.0,
    }
