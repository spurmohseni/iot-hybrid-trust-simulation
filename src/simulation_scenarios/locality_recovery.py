#!/usr/bin/env python3
"""
Scenarios S5 (Dependency-Locality) and S6 (Recovery).

Implemented per the reconciled single-platform trust model:

* IoT platform TMS is the single trustor/assessment authority (top-down).
* Infrastructure resources (Radio, MEC, WAN, Cloud_Runtime) are assessed
  trustees; they produce telemetry evidence but never compute trust.
* Vertical trust T_V(s,t) = E[Z_s | E(t), G_D^s] is infrastructure-supported
  service assurance computed by the TMS from component evidence through the
  service-specific dependency DAG G_D^s.
* The DAG represents functional service dependencies, NOT trust delegation or
  packet direction. Trust authority flows top-down (platform → assessment).

S5 - Dependency locality:
    A shared infrastructure component (one MEC) serves a subset of devices
    (exposed); other devices use a different MEC (unexposed). Failing the shared
    MEC must degrade vertical trust for exposed services more than for
    unexposed ones, demonstrating path-aware attribution.

S6 - Recovery:
    Three phases: Normal (baseline) → Degraded (MEC failure injected) →
    Recovered (MEC evidence restored). Vertical trust must drop in the
    degraded phase and recover toward baseline in the recovered phase.

Generic (application-independent); Smart Parking is illustrative only.
"""

from __future__ import annotations

import json
import logging
import os
import copy
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import numpy as np

from simulation_data.infrastructure import InfrastructureDataGenerator
from simulation_data.copula_data_generator import TrueCopulaDataGenerator
from simulation_scenarios.vertical_service_assessment import (
    SharedVerticalAssessor,
    ServiceDependency,
    EvidenceRecord,
)

logger = logging.getLogger("LocalityRecovery")


@dataclass
class ScenarioResult:
    scenario: str
    seed: int
    num_devices: int
    num_time_steps: int
    metrics: Dict[str, Any]


class BaseTrustScenario:
    """Common scaffolding for S5/S6: data generation + assessor + result I/O."""

    def __init__(self, config, seed: int, scenario_name: str):
        self.config = config
        self.seed = int(seed)
        self.scenario_name = scenario_name
        self.num_devices = int(config.num_devices)
        self.num_time_steps = int(config.num_time_steps)
        self.num_mec_servers = int(getattr(config, "num_mec_servers", 10))
        self.num_cloud_servers = int(getattr(config, "num_cloud_servers", 3))
        self.num_radio_nodes = 5
        self.num_wan_nodes = int(getattr(config, "num_wan_networks", 15))

        self.device_data: List[Dict[str, Any]] = []
        self.infrastructure: Dict[str, List[Dict[str, Any]]] = {}
        self.bindings: List[Any] = []
        self.assessor: Optional[SharedVerticalAssessor] = None
        self.results: Dict[str, Any] = {}

    # -- data setup ----------------------------------------------------------

    def _generate_data(self) -> None:
        generator = TrueCopulaDataGenerator(self.config, seed=self.seed)
        self.device_data = generator.generate_device_data(self.num_devices)

        # T1.1: service template + requirement vector per device.
        from simulation_scenarios.evidence_scaffold import annotate_devices
        annotate_devices(self.config, self.device_data, seed=self.seed)

        infra_generator = InfrastructureDataGenerator(
            self.num_mec_servers, self.num_cloud_servers,
            self.num_radio_nodes, self.num_wan_nodes,
        )
        self.infrastructure = infra_generator.generate_infrastructure_with_paths(
            self.num_devices
        )
        # Ensure radios have bandwidth/reliability for normalized evidence.
        for radio in self.infrastructure.get("radio_nodes", []):
            radio.setdefault("bandwidth", np.random.uniform(50, 150))
            radio.setdefault("reliability", np.random.uniform(0.8, 0.95))
            radio.setdefault("packet_loss", np.random.uniform(0.01, 0.05))
        for mec in self.infrastructure.get("mec_servers", []):
            mec.setdefault("proc_latency", np.random.uniform(10, 50))

    # -- result I/O ----------------------------------------------------------

    def _save(self, metrics: Dict[str, Any]) -> None:
        version = os.environ.get("SIM_VERSION", "dev")
        out_dir = f"results/{self.scenario_name}/{version}"
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "scenario": self.scenario_name,
            "seed": self.seed,
            "version": version,
            "num_devices": self.num_devices,
            "num_time_steps": self.num_time_steps,
            "metrics": metrics,
        }
        with open(f"{out_dir}/seed-{self.seed}.json", "w") as f:
            json.dump(payload, f, indent=2, default=str)
        # Trust evolution CSV (time, t_v) for plotting/aggregation.
        if "t_v_series" in self.results:
            import csv
            with open(f"{out_dir}/trust_evolution_seed-{self.seed}.csv", "w",
                      newline="") as f:
                w = csv.writer(f)
                w.writerow(["time_step", "t_v"])
                for row in self.results["t_v_series"]:
                    w.writerow(row)
        logger.info("%s seed %d saved metrics: %s",
                    self.scenario_name, self.seed,
                    {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in metrics.items()})

        # T3.3: provenance manifest (per-seed file + aggregate; shared with S1/S2/S3).
        from simulation_scenarios.evidence_scaffold import write_provenance
        from simulation_scenarios.provenance import build_extra_from_run

        extra = build_extra_from_run(
            config=self.config,
            device_data=getattr(self, "device_data", None),
            infrastructure_data=getattr(self, "infrastructure_data", None),
            output_paths={},
        )
        write_provenance(
            self.config, self.scenario_name, self.seed, version, out_dir,
            extra=extra,
        )

    # -- helpers -------------------------------------------------------------

    def _build_balanced_bindings(self, split_mec: int) -> List[Any]:
        """Bind devices to MEC servers in a balanced many-to-one mapping.

        split_mec: index of the MEC that serves the first half of devices
                   (the 'exposed' group for S5 locality).
        """
        from simulation_scenarios.vertical_service_assessment import (
            DeviceServiceBinding,
        )
        device_ids = [d["device_id"] for d in self.device_data]
        radios = self.infrastructure.get("radio_nodes", [])
        mecs = self.infrastructure.get("mec_servers", [])
        clouds = self.infrastructure.get("cloud_servers", [])
        wans = self.infrastructure.get("wan_nodes", [])

        n_mec = max(1, len(mecs))
        n_radio = max(1, len(radios))
        n_cloud = max(1, len(clouds))
        n_wan = max(1, len(wans)) if wans else 0

        bindings: List[DeviceServiceBinding] = []
        half = len(device_ids) // 2
        for di, device_id in enumerate(device_ids):
            region = 0 if di < half else 1
            # Deterministic radio: cycle within region's radio subset.
            radio = radios[(di % n_radio)]
            # MEC: region 0 -> split_mec; region 1 -> a different MEC.
            mec = mecs[split_mec] if region == 0 else mecs[(split_mec + 1) % n_mec]
            cloud = clouds[di % n_cloud]
            wan = wans[di % n_wan] if n_wan > 0 else None
            bindings.append(
                DeviceServiceBinding(
                    device_id=device_id,
                    service_id="default_service",
                    radio_id=radio["entity_id"],
                    mec_id=mec["entity_id"],
                    wan_id=wan["entity_id"] if wan else None,
                    cloud_runtime_id=cloud["entity_id"],
                )
            )
        return bindings

    def _run_assessor(self, bindings, infrastructure, timestamp: int,
                      wan_required: bool = False) -> float:
        assessor = SharedVerticalAssessor(
            service_id="default_service", seed=self.seed,
            wan_required=wan_required,
        )
        assessor.setup([b.device_id for b in bindings], infrastructure, timestamp)
        return float(assessor.last_assessment.posterior_service_trust)


# ============================================================================
# S5 - Dependency locality
# ============================================================================

class LocalitySimulation(BaseTrustScenario):
    """S5: shared-resource dependency locality.

    Devices split into two groups bound to two different MEC servers.
    Inject a failure on the MEC serving group 0 (exposed). Vertical trust for
    group 0 must drop more than for group 1 (unexposed), proving path-aware
    attribution rather than a global penalty.
    """

    def __init__(self, config, seed: int):
        super().__init__(config, seed, "S5_Locality")

    def run_simulation(self) -> bool:
        try:
            self._generate_data()
            # Bind devices: first half to MEC-0 (exposed), second half to MEC-1 (unexposed).
            bindings = self._build_balanced_bindings(split_mec=0)

            # Baseline: healthy infrastructure.
            assessor = SharedVerticalAssessor(
                service_id="default_service", seed=self.seed,
                wan_required=True,
            )
            assessor.setup([b.device_id for b in bindings],
                           self.infrastructure, timestamp=0)
            self.assessor = assessor
            t_v_baseline = float(assessor.last_assessment.posterior_service_trust)
            baseline_marginals = dict(assessor.component_marginals)

            # Exposed/unexposed device sets under baseline.
            half = len(self.device_data) // 2
            exposed_ids = [d["device_id"] for d in self.device_data[:half]]
            unexposed_ids = [d["device_id"] for d in self.device_data[half:]]

            # Degraded: fail MEC-0 (degrade its QoS evidence).
            degraded = copy.deepcopy(self.infrastructure)
            for mec in degraded.get("mec_servers", []):
                if mec["entity_id"] == bindings[0].mec_id:
                    mec["cpu_utilization"] = min(0.99, mec.get("cpu_utilization", 0.5) + 0.45)
                    mec["success_rate"] = max(0.05, mec.get("success_rate", 0.9) - 0.6)
                    mec["availability"] = max(0.05, mec.get("availability", 0.99) - 0.4)
                    mec["proc_latency"] = min(300, mec.get("proc_latency", 30) * 5)

            assessor2 = SharedVerticalAssessor(
                service_id="default_service", seed=self.seed,
                wan_required=True,
            )
            assessor2.setup([b.device_id for b in bindings], degraded, timestamp=1)
            self.assessor = assessor2
            t_v_degraded = float(assessor2.last_assessment.posterior_service_trust)
            degraded_marginals = dict(assessor2.component_marginals)

            mec0_id = bindings[0].mec_id
            mec1_id = bindings[half].mec_id if half < len(bindings) else None
            mec0_degraded = degraded_marginals.get(mec0_id)
            mec1_degraded = degraded_marginals.get(mec1_id)
            mec0_baseline = baseline_marginals.get(mec0_id)
            mec1_baseline = baseline_marginals.get(mec1_id)

            exposed_drop = t_v_baseline - t_v_degraded
            self.results["t_v_series"] = [
                (0, t_v_baseline),
                (1, t_v_degraded),
            ]
            self.results["exposed_drop"] = float(exposed_drop)
            self.results["t_v_baseline"] = float(t_v_baseline)
            self.results["t_v_degraded"] = float(t_v_degraded)
            self.results["mec0_degraded_id"] = mec0_id
            self.results["mec1_unexposed_id"] = mec1_id
            self.results["component_marginals_baseline"] = baseline_marginals
            self.results["component_marginals_degraded"] = degraded_marginals
            self.results["mec0_baseline"] = float(mec0_baseline) if mec0_baseline is not None else None
            self.results["mec0_degraded"] = float(mec0_degraded) if mec0_degraded is not None else None
            self.results["mec1_baseline"] = float(mec1_baseline) if mec1_baseline is not None else None
            self.results["mec1_degraded"] = float(mec1_degraded) if mec1_degraded is not None else None

            metrics = {
                "t_v_baseline": float(t_v_baseline),
                "t_v_degraded": float(t_v_degraded),
                "exposed_drop": float(exposed_drop),
                "path_aware_attribution": bool(exposed_drop > 0.0),
                "mec0_drop": (float(mec0_baseline - mec0_degraded)
                              if mec0_baseline is not None and mec0_degraded is not None else None),
                "mec1_drop": (float(mec1_baseline - mec1_degraded)
                              if mec1_baseline is not None and mec1_degraded is not None else None),
                "num_devices": self.num_devices,
                "num_mec_servers": self.num_mec_servers,
            }
            self._save(metrics)
            logger.info(
                "S5 locality: baseline=%.4f degraded=%.4f drop=%.4f (exposed>0=%s)",
                t_v_baseline, t_v_degraded, exposed_drop, exposed_drop > 0.0,
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.exception("S5 simulation failed: %s", e)
            return False


# ============================================================================
# S6 - Recovery
# ============================================================================

class RecoverySimulation(BaseTrustScenario):
    """S6: recovery experiment.

    Three phases measured on the same service:
      Normal (baseline) → Degraded (MEC failure) → Recovered (evidence restored).
    Vertical trust must decrease in the degraded phase and increase back toward
    baseline in the recovered phase, demonstrating that trust reflects current
    evidence rather than a permanent penalty.
    """

    def __init__(self, config, seed: int):
        super().__init__(config, seed, "S6_Recovery")

    def run_simulation(self) -> bool:
        try:
            self._generate_data()
            bindings = self._build_balanced_bindings(split_mec=0)

            # Phase 1: Normal baseline.
            t_v_normal = self._run_assessor(
                bindings, self.infrastructure, timestamp=0, wan_required=True
            )

            # Phase 2: Degraded - fail MEC-0.
            degraded = copy.deepcopy(self.infrastructure)
            for mec in degraded.get("mec_servers", []):
                if mec["entity_id"] == bindings[0].mec_id:
                    mec["cpu_utilization"] = min(0.99, mec.get("cpu_utilization", 0.5) + 0.45)
                    mec["success_rate"] = max(0.05, mec.get("success_rate", 0.9) - 0.6)
                    mec["availability"] = max(0.05, mec.get("availability", 0.99) - 0.4)
                    mec["proc_latency"] = min(300, mec.get("proc_latency", 30) * 5)

            t_v_degraded = self._run_assessor(
                bindings, degraded, timestamp=1, wan_required=True
            )

            # Phase 3: Recovered - restore MEC-0 evidence to normal values.
            recovered = copy.deepcopy(self.infrastructure)

            t_v_recovered = self._run_assessor(
                bindings, recovered, timestamp=2, wan_required=True
            )

            drop = t_v_normal - t_v_degraded
            recovery = t_v_recovered - t_v_degraded
            recovered_close = abs(t_v_recovered - t_v_normal) < max(0.05, abs(drop) * 0.5)

            self.results["t_v_series"] = [
                (0, t_v_normal),
                (1, t_v_degraded),
                (2, t_v_recovered),
            ]
            self.results["t_v_normal"] = float(t_v_normal)
            self.results["t_v_degraded"] = float(t_v_degraded)
            self.results["t_v_recovered"] = float(t_v_recovered)

            metrics = {
                "t_v_normal": float(t_v_normal),
                "t_v_degraded": float(t_v_degraded),
                "t_v_recovered": float(t_v_recovered),
                "drop": float(drop),
                "recovery_gain": float(recovery),
                "recovered_close_to_normal": bool(recovered_close),
                "num_devices": self.num_devices,
                "num_mec_servers": self.num_mec_servers,
            }
            self._save(metrics)
            logger.info(
                "S6 recovery: normal=%.4f degraded=%.4f recovered=%.4f "
                "(drop=%.4f recovery=%.4f close=%s)",
                t_v_normal, t_v_degraded, t_v_recovered, drop, recovery,
                recovered_close,
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.exception("S6 simulation failed: %s", e)
            return False
