"""
Infrastructure data generation.
Classes for generating infrastructure component data and device-to-infrastructure path mappings.
"""

import numpy as np
from typing import Dict, List, Any, Optional

# NOTE: TopologyGenerator was imported here but never instantiated. Device->path
# bindings are built by simulation_scenarios/vertical_service_assessment.
# build_deterministic_bindings. Import removed to eliminate dead code (P6).


class InfrastructureDataGenerator:
    """Generate infrastructure component data and device path mappings."""

    def __init__(self, num_mec_servers: int, num_cloud_servers: int,
                 num_radio_nodes: int, num_wan_nodes: int):
        self.num_mec_servers = num_mec_servers
        self.num_cloud_servers = num_cloud_servers
        self.num_radio_nodes = num_radio_nodes
        self.num_wan_nodes = num_wan_nodes

    def generate_infrastructure_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """Generate MEC, Cloud, Radio, and WAN component records."""
        infrastructure = {
            'mec_servers': [],
            'cloud_servers': [],
            'radio_nodes': [],
            'wan_nodes': [],
        }

        for i in range(self.num_mec_servers):
            infrastructure['mec_servers'].append({
                'entity_id': f'mec_{i}',
                'cpu_utilization': np.random.uniform(0.4, 0.8),
                'success_rate': np.random.uniform(0.8, 0.95),
                'trust_level': np.random.uniform(0.6, 0.9),
                'proc_latency': np.random.uniform(10, 50),
                'entity_type': 'MEC',
            })

        for i in range(self.num_cloud_servers):
            infrastructure['cloud_servers'].append({
                'entity_id': f'cloud_{i}',
                'cpu_utilization': np.random.uniform(0.2, 0.6),
                'success_rate': np.random.uniform(0.95, 0.99),
                'trust_level': np.random.uniform(0.85, 0.99),
                'entity_type': 'Cloud',
            })

        for i in range(self.num_radio_nodes):
            infrastructure['radio_nodes'].append({
                'entity_id': f'radio_{i}',
                'trust_level': np.random.uniform(0.6, 0.8),
                'success_rate': np.random.uniform(0.7, 0.9),
                'reliability': np.random.uniform(0.8, 0.95),
                'packet_loss': np.random.uniform(0.01, 0.05),
                'bandwidth': np.random.uniform(50, 150),
                'entity_type': 'Radio',
            })

        for i in range(self.num_wan_nodes):
            infrastructure['wan_nodes'].append({
                'entity_id': f'wan_{i}',
                'trust_level': np.random.uniform(0.7, 0.85),
                'packet_loss_rate': np.random.uniform(0.01, 0.05),
                'bandwidth': np.random.uniform(100, 500),
                'latency': np.random.uniform(20, 100),
                'entity_type': 'WAN',
            })

        return infrastructure

    def generate_device_path_mapping(
        self,
        num_devices: int,
        topology_aware: bool = True,
        seed: int = 0,
    ) -> Dict[str, np.ndarray]:
        """Generate device-to-infrastructure path mappings.

        Each device is assigned to a radio node, MEC server, WAN node, and cloud server.

        By default (topology_aware=True), assignments follow a hierarchical topology:
        devices -> zones -> radios -> MEC sites -> WAN nodes -> cloud servers.
        This replaces the previous random assignment where every device could
        be paired with any infrastructure node regardless of topology.

        When topology_aware=False, assignments fall back to random assignment
        for backward compatibility.

        Args:
            num_devices: Number of devices to assign paths for.
            topology_aware: If True, use topology-derived bindings. If False,
                use random assignment (legacy behavior).
            seed: Random seed for reproducibility.

        Returns:
            Dict with keys: 'radio', 'mec', 'wan', 'cloud' mapping device_idx
            -> component_idx.
        """
        if not topology_aware:
            return self._generate_random_path_mapping(num_devices)

        rng = np.random.default_rng(seed)

        # --- Step 1: Assign devices to zones ---
        num_zones = max(1, self.num_radio_nodes // 2)
        zones = [f"zone_{i}" for i in range(num_zones)]
        device_zone = {
            f"device_{i}": zones[i % num_zones] for i in range(num_devices)
        }

        # --- Step 2: Assign devices to radios covering their zone ---
        radio_assignments = np.zeros(num_devices, dtype=int)
        for i in range(num_devices):
            device_id = f"device_{i}"
            zone = device_zone[device_id]
            # Find radios covering this zone (round-robin within zone)
            zone_radios = [r for r in range(self.num_radio_nodes)
                          if r % num_zones == zones.index(zone)]
            if zone_radios:
                radio_idx = int(rng.choice(zone_radios))
            else:
                radio_idx = int(rng.integers(0, self.num_radio_nodes))
            radio_assignments[i] = radio_idx

        # --- Step 3: Assign devices to MEC servers serving their radio ---
        mec_assignments = np.zeros(num_devices, dtype=int)
        for i in range(num_devices):
            radio_idx = radio_assignments[i]
            # Find MEC sites serving this radio
            mec_candidates = [m for m in range(self.num_mec_servers)
                             if m % max(1, self.num_radio_nodes) == radio_idx % max(1, self.num_radio_nodes)]
            if mec_candidates:
                mec_idx = int(rng.choice(mec_candidates))
            else:
                mec_idx = int(rng.integers(0, self.num_mec_servers))
            mec_assignments[i] = mec_idx

        # --- Step 4: Assign WAN only if service requires it ---
        # WAN is conditional: not all services need WAN. Default to no WAN
        # (local edge services), with optional WAN for cloud-coordinated services.
        wan_assignments = np.zeros(num_devices, dtype=int)
        if self.num_wan_nodes > 0:
            wan_probability = 0.4  # 40% of services use WAN
            for i in range(num_devices):
                if rng.random() < wan_probability:
                    wan_assignments[i] = int(rng.integers(0, self.num_wan_nodes))

        # --- Step 5: Assign cloud only for cloud-coordinated services ---
        cloud_assignments = np.zeros(num_devices, dtype=int)
        if self.num_cloud_servers > 0:
            cloud_probability = 0.3  # 30% of services use cloud
            for i in range(num_devices):
                if rng.random() < cloud_probability:
                    cloud_assignments[i] = int(rng.integers(0, self.num_cloud_servers))

        return {
            'radio': radio_assignments,
            'mec': mec_assignments,
            'wan': wan_assignments,
            'cloud': cloud_assignments,
        }

    def _generate_random_path_mapping(
        self,
        num_devices: int,
    ) -> Dict[str, np.ndarray]:
        """Legacy random path mapping (all devices assigned to all layers randomly)."""
        radio_assignments = np.random.choice(self.num_radio_nodes, num_devices)
        mec_assignments = np.random.choice(self.num_mec_servers, num_devices)
        wan_assignments = np.random.choice(self.num_wan_nodes, num_devices) if self.num_wan_nodes > 0 else np.zeros(num_devices, dtype=int)
        cloud_assignments = np.random.choice(self.num_cloud_servers, num_devices)
        return {
            'radio': radio_assignments,
            'mec': mec_assignments,
            'wan': wan_assignments,
            'cloud': cloud_assignments,
        }

    def generate_infrastructure_with_paths(
        self,
        num_devices: int,
        topology_aware: bool = True,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Generate infrastructure data with device path mappings.

        Args:
            num_devices: Number of devices.
            topology_aware: If True, use topology-derived bindings. If False,
                use legacy random assignment.
            seed: Random seed for reproducibility.
        """
        infrastructure = self.generate_infrastructure_data()
        infrastructure['device_paths'] = self.generate_device_path_mapping(
            num_devices, topology_aware=topology_aware, seed=seed
        )
        return infrastructure


def generate_infrastructure_data(
    num_mec_servers: int,
    num_cloud_servers: int,
    num_radio_nodes: int,
    num_wan_nodes: int,
    num_devices: Optional[int] = None,
    topology_aware: bool = True,
    seed: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate component records for the configured infrastructure topology.

    Args:
        num_mec_servers: Number of MEC servers.
        num_cloud_servers: Number of cloud servers.
        num_radio_nodes: Number of radio nodes.
        num_wan_nodes: Number of WAN nodes.
        num_devices: Number of devices (required for path mapping).
        topology_aware: If True, use topology-derived device-to-infrastructure
            bindings. If False, use legacy random assignment.
        seed: Random seed for reproducibility.
    """
    generator = InfrastructureDataGenerator(
        num_mec_servers=num_mec_servers,
        num_cloud_servers=num_cloud_servers,
        num_radio_nodes=num_radio_nodes,
        num_wan_nodes=num_wan_nodes,
    )
    if num_devices is not None:
        return generator.generate_infrastructure_with_paths(
            num_devices, topology_aware=topology_aware, seed=seed
        )
    return generator.generate_infrastructure_data()