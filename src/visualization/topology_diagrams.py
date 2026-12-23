"""
Topology diagram generator for S1-S4 scenarios.

Creates clean, presentation-ready infrastructure dependency DAG diagrams:
- Hierarchical structure: Devices → Radios → MEC → WAN → Cloud
- Device ID ranges connected to each infrastructure node (aggregated bands)
- Color-coded by essence (normal/malfunctioning/adversary for devices,
  normal/failed for infrastructure)
- Meaningful colors, minimal text, minimal overlap

Usage:
    python visualization/topology_diagrams.py --version 05.08.18 --scenarios S1 S2 S3 S4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.logging_config import get_logger

logger = get_logger("TopologyDiagrams")

# ============================================================================
# Color scheme (meaningful, minimal)
# ============================================================================
DEVICE_COLORS = {
    "normal": "#2ca02c",          # Green
    "malfunctioning": "#ff7f0e",  # Orange
    "adversary": "#d62728",       # Red
}

INFRA_COLORS = {
    "normal": "#1a1a1a",          # Near-black
    "failed": "#7f7f7f",          # Gray
}

LAYER_COLORS = {
    "cloud": "#1f77b4",   # Blue
    "wan": "#ff7f0e",     # Orange
    "mec": "#2ca02c",     # Green
    "radio": "#d62728",   # Red
}

LAYER_Y_POS = {
    "cloud": 0.90,
    "wan": 0.68,
    "mec": 0.46,
    "radio": 0.24,
    "device": 0.05,
}

LAYER_X_SPACING = 0.16


def load_seed_data(version_tag: str, scenario_name: str, seed: int = 1) -> Optional[dict]:
    print(f"DEBUG: load_seed_data(version_tag={version_tag}, scenario_name={scenario_name}, seed={seed})")
    # Try versioned path first
    if version_tag:
        version_dir = Path(f"results/{scenario_name}/{version_tag}")
        seed_file = version_dir / f"seed-{seed}.json"
        print(f"  Trying versioned: {seed_file} exists={seed_file.exists()}")
        if seed_file.exists():
            with open(seed_file, "r") as f:
                return json.load(f)
    # Try root-level seed files
    version_dir = Path(f"results/{scenario_name}")
    seed_file = version_dir / f"seed-{seed}.json"
    print(f"  Trying root: {seed_file} exists={seed_file.exists()}")
    if seed_file.exists():
        with open(seed_file, "r") as f:
            return json.load(f)
    # Fallback: search all subdirectories for seed-{seed}.json
    version_dir = Path(f"results/{scenario_name}")
    print(f"  Trying fallback glob: {version_dir}/seed-{seed}.json")
    if version_dir.exists():
        import glob as _glob
        glob_pattern = str(version_dir / f"*\\seed-{seed}.json")
        print(f"  Glob pattern: {glob_pattern}")
        matches = sorted(_glob.glob(glob_pattern))
        print(f"  Glob matches count: {len(matches)}")
        for sf in matches:
            with open(sf, "r") as f:
                return json.load(f)
    return None
    return None


def load_infrastructure_data(version_tag: str, scenario_name: str,
                             seed: int = 1) -> Optional[dict]:
    version_dir = Path(f"results/{scenario_name}/{version_tag}")
    infra_file = version_dir / f"infrastructure_data_seed-{seed}.json"
    if not infra_file.exists():
        infra_files = sorted(version_dir.glob("infrastructure_data_seed-*.json"))
        if infra_files:
            infra_file = infra_files[0]
        else:
            # Try root-level seed directory
            version_dir = Path(f"results/{scenario_name}")
            infra_file = version_dir / f"infrastructure_data_seed-{seed}.json"
            if not infra_file.exists():
                infra_files = sorted(version_dir.glob("infrastructure_data_seed-*.json"))
                if infra_files:
                    infra_file = infra_files[0]
                else:
                    return None
    with open(infra_file, "r") as f:
        return json.load(f)


def load_events_failures(version_tag: str, scenario_name: str,
                         seed: int = 1) -> list:
    version_dir = Path(f"results/{scenario_name}/{version_tag}")
    events_file = version_dir / "events_failures.json"
    if not events_file.exists():
        return []
    with open(events_file, "r") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("failures", [])
    return data if isinstance(data, list) else []


def get_device_essence(device_id: int, normal_indices: List[int],
                       malfunctioning_indices: List[int],
                       adversary_indices: List[int]) -> str:
    aid_set = set(adversary_indices)
    mset = set(malfunctioning_indices)
    nset = set(normal_indices)
    if device_id in aid_set:
        return "adversary"
    if device_id in mset:
        return "malfunctioning"
    if device_id in nset:
        return "normal"
    return "normal"


def get_infrastructure_essence(component_id: str,
                               failure_events: list) -> str:
    failed_ids = {ev.get("id", "") for ev in failure_events}
    return "failed" if component_id in failed_ids else "normal"


def get_device_ranges_per_component(device_paths: Dict[str, List[int]],
                                    component_type: str) -> Dict[int, List[int]]:
    component_to_devices: Dict[int, List[int]] = {}
    dp = device_paths.get(component_type, [])
    if dp is None:
        return component_to_devices
    for device_idx, comp_idx in enumerate(dp):
        try:
            component_to_devices.setdefault(int(comp_idx), []).append(device_idx)
        except (ValueError, TypeError):
            continue
    return component_to_devices


def compute_device_ranges(device_ids: List[int]) -> str:
    if not device_ids:
        return ""
    sorted_ids = sorted(device_ids)
    ranges = []
    start = sorted_ids[0]
    end = sorted_ids[0]
    for nid in sorted_ids[1:]:
        if nid == end + 1:
            end = nid
        else:
            if start == end:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{end}")
            start = end = nid
    if start == end:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{end}")
    return ", ".join(ranges)


def draw_arrow(ax, start_pos: Tuple[float, float],
               end_pos: Tuple[float, float],
               color: str = "gray", alpha: float = 0.3,
               linewidth: float = 0.8):
    """Draw a line between two points (no arrowhead, clean look)."""
    from matplotlib.lines import Line2D
    line = Line2D([start_pos[0], end_pos[0]],
                  [start_pos[1], end_pos[1]],
                  color=color, alpha=alpha,
                  linewidth=linewidth, zorder=1)
    ax.add_line(line)


def generate_topology_diagram(scenario_name: str, version_tag: Optional[str],
                               seed: int = 1,
                               output_dir: Optional[str] = None) -> str:
    seed_data = load_seed_data(version_tag, scenario_name, seed)
    if seed_data is None:
        raise ValueError(f"No seed data found for {scenario_name} version {version_tag}")

    normal_indices = list(seed_data.get("normal_indices", []))
    malfunctioning_indices = list(seed_data.get("malfunctioning_indices", []))
    adversary_indices = list(seed_data.get("adversary_indices", []))
    num_devices = seed_data.get("metrics", {}).get("num_devices", 1000)

    infrastructure = load_infrastructure_data(version_tag, scenario_name, seed)
    failure_events = load_events_failures(version_tag, scenario_name, seed)

    if infrastructure and isinstance(infrastructure, dict):
        num_radios = len(infrastructure.get("radio_nodes", []))
        num_mecs = len(infrastructure.get("mec_servers", []))
        num_wans = len(infrastructure.get("wan_nodes", []))
        num_clouds = len(infrastructure.get("cloud_servers", []))
        device_paths = infrastructure.get("device_paths") or {}
    else:
        config_map = {
            "S1_HorizontalOnly": {"radio": 5, "mec": 10, "wan": 15, "cloud": 3},
            "S2_VerticalOnly": {"radio": 5, "mec": 10, "wan": 15, "cloud": 3},
            "S3_JointTrust": {"radio": 50, "mec": 10, "wan": 15, "cloud": 3},
            "S4_Adversarial": {"radio": 10, "mec": 10, "wan": 5, "cloud": 3},
        }
        cfg = config_map.get(scenario_name,
                             {"radio": 5, "mec": 5, "wan": 5, "cloud": 3})
        num_radios = cfg["radio"]
        num_mecs = cfg["mec"]
        num_wans = cfg["wan"]
        num_clouds = cfg["cloud"]
        rng = np.random.default_rng(seed)
        radio_paths = [int(rng.integers(0, num_radios)) for _ in range(num_devices)]
        mec_paths = [int(rng.integers(0, num_mecs)) for _ in range(num_devices)]
        wan_paths = [int(rng.integers(0, num_wans)) if num_wans > 0 else -1
                     for _ in range(num_devices)]
        cloud_paths = [int(rng.integers(0, num_clouds)) for _ in range(num_devices)]
        device_paths = {"radio": radio_paths, "mec": mec_paths,
                        "wan": wan_paths, "cloud": cloud_paths}
        infrastructure = {
            "radio_to_mec": {},
            "mec_to_wan": {},
            "radio_nodes": [f"radio_{i}" for i in range(num_radios)],
            "mec_servers": [f"mec_{i}" for i in range(num_mecs)],
            "wan_nodes": [f"wan_{i}" for i in range(num_wans)],
            "cloud_servers": [f"cloud_{i}" for i in range(num_clouds)],
        }

    radio_to_devices = get_device_ranges_per_component(device_paths, "radio")
    mec_to_devices = get_device_ranges_per_component(device_paths, "mec")
    wan_to_devices = get_device_ranges_per_component(device_paths, "wan")
    cloud_to_devices = get_device_ranges_per_component(device_paths, "cloud")

    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.axis('off')

    scenario_titles = {
        "S1_HorizontalOnly": "S1 - Horizontal Only",
        "S2_VerticalOnly": "S2 - Vertical Only",
        "S3_JointTrust": "S3 - Joint Trust",
        "S4_Adversarial": "S4 - Adversarial",
    }
    title = scenario_titles.get(scenario_name, scenario_name)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)

    cloud_y = LAYER_Y_POS["cloud"]
    cloud_x_start = 0.5 - (num_clouds - 1) * LAYER_X_SPACING / 2 if num_clouds > 0 else 0.5
    cloud_positions = {}
    for i in range(num_clouds):
        x = cloud_x_start + i * LAYER_X_SPACING
        cloud_positions[i] = (x, cloud_y)
        comp_id = f"cloud_{i}"
        essence = get_infrastructure_essence(comp_id, failure_events)
        color = INFRA_COLORS["failed"] if essence == "failed" else LAYER_COLORS["cloud"]
        circle = Circle((x, cloud_y), 0.018, facecolor=color,
                        edgecolor='black', linewidth=1.5, zorder=3)
        ax.add_patch(circle)
        ax.text(x, cloud_y - 0.040, f"Cloud-{i+1}", ha='center', va='top',
                fontsize=7,
                fontweight='bold' if essence == "failed" else 'normal',
                color='white' if essence == "failed" else 'black')

    wan_y = LAYER_Y_POS["wan"]
    if num_wans > 0:
        wan_x_start = 0.5 - (num_wans - 1) * LAYER_X_SPACING / 2
    else:
        wan_x_start = 0.5
    wan_positions = {}
    for i in range(num_wans):
        x = wan_x_start + i * LAYER_X_SPACING
        wan_positions[i] = (x, wan_y)
        comp_id = f"wan_{i}"
        essence = get_infrastructure_essence(comp_id, failure_events)
        color = INFRA_COLORS["failed"] if essence == "failed" else LAYER_COLORS["wan"]
        circle = Circle((x, wan_y), 0.015, facecolor=color,
                        edgecolor='black', linewidth=1.5, zorder=3)
        ax.add_patch(circle)
        ax.text(x, wan_y - 0.040, f"WAN-{i+1}", ha='center', va='top',
                fontsize=6,
                fontweight='bold' if essence == "failed" else 'normal',
                color='white' if essence == "failed" else 'black')

    mec_y = LAYER_Y_POS["mec"]
    if num_mecs > 0:
        mec_x_start = 0.5 - (num_mecs - 1) * LAYER_X_SPACING / 2
    else:
        mec_x_start = 0.5
    mec_positions = {}
    for i in range(num_mecs):
        x = mec_x_start + i * LAYER_X_SPACING
        mec_positions[i] = (x, mec_y)
        comp_id = f"mec_{i}"
        essence = get_infrastructure_essence(comp_id, failure_events)
        color = INFRA_COLORS["failed"] if essence == "failed" else LAYER_COLORS["mec"]
        circle = Circle((x, mec_y), 0.018, facecolor=color,
                        edgecolor='black', linewidth=1.5, zorder=3)
        ax.add_patch(circle)
        ax.text(x, mec_y - 0.040, f"MEC-{i+1}", ha='center', va='top',
                fontsize=7,
                fontweight='bold' if essence == "failed" else 'normal',
                color='white' if essence == "failed" else 'black')

    radio_y = LAYER_Y_POS["radio"]
    if num_radios > 0:
        radio_x_start = 0.5 - (num_radios - 1) * LAYER_X_SPACING / 2
    else:
        radio_x_start = 0.5
    radio_positions = {}
    for i in range(num_radios):
        x = radio_x_start + i * LAYER_X_SPACING
        radio_positions[i] = (x, radio_y)
        comp_id = f"radio_{i}"
        essence = get_infrastructure_essence(comp_id, failure_events)
        color = INFRA_COLORS["failed"] if essence == "failed" else LAYER_COLORS["radio"]
        circle = Circle((x, radio_y), 0.015, facecolor=color,
                        edgecolor='black', linewidth=1.5, zorder=3)
        ax.add_patch(circle)
        ax.text(x, radio_y - 0.040, f"Radio-{i+1}", ha='center', va='top',
                fontsize=6,
                fontweight='bold' if essence == "failed" else 'normal',
                color='white' if essence == "failed" else 'black')

    device_y = LAYER_Y_POS["device"]
    device_blocks = []
    if normal_indices:
        device_blocks.append(("normal", sorted(normal_indices),
                              DEVICE_COLORS["normal"]))
    if malfunctioning_indices:
        device_blocks.append(("malfunctioning",
                              sorted(malfunctioning_indices),
                              DEVICE_COLORS["malfunctioning"]))
    if adversary_indices:
        device_blocks.append(("adversary",
                              sorted(adversary_indices),
                              DEVICE_COLORS["adversary"]))

    total_devices = sum(len(b[1]) for b in device_blocks)
    if total_devices == 0:
        total_devices = num_devices

    device_x_start = 0.03
    device_width = 0.94 / total_devices if total_devices > 0 else 0.001

    device_positions = {}
    current_x = device_x_start
    all_devices_with_essence = []
    normal_sorted = sorted(normal_indices)
    malfunctioning_sorted = sorted(malfunctioning_indices)
    adversary_sorted = sorted(adversary_indices)
    for dev_id in normal_sorted:
        all_devices_with_essence.append((dev_id, "normal"))
    for dev_id in malfunctioning_sorted:
        all_devices_with_essence.append((dev_id, "malfunctioning"))
    for dev_id in adversary_sorted:
        all_devices_with_essence.append((dev_id, "adversary"))

    for dev_id, essence in all_devices_with_essence:
        x = current_x + device_width / 2
        device_positions[dev_id] = (x, device_y)
        c = DEVICE_COLORS[essence]
        circle = Circle((x, device_y), device_width / 4.5, facecolor=c,
                        edgecolor='black', linewidth=0.2, zorder=3)
        ax.add_patch(circle)
        current_x += device_width

    def draw_line(p1: Tuple[float, float], p2: Tuple[float, float],
                  color: str = "#666666", alpha: float = 0.25,
                  linewidth: float = 0.5):
        ax.add_line(Line2D([p1[0], p2[0]], [p1[1], p2[1]],
                           color=color, alpha=alpha,
                           linewidth=linewidth, zorder=1))

    # Cloud → WAN
    if num_wans > 0 and num_clouds > 0:
        for wan_id in range(num_wans):
            cloud_id = wan_id % num_clouds
            draw_line(cloud_positions[cloud_id], wan_positions[wan_id])

    # MEC → WAN
    if num_wans > 0 and num_mecs > 0:
        for mec_id in range(num_mecs):
            mec_wan_list = []
            if infrastructure:
                mec_wan_list = infrastructure.get("mec_to_wan", {}).get(f"mec_{mec_id}", [])
            if mec_wan_list:
                for wan_str in mec_wan_list:
                    try:
                        wan_idx = int(wan_str.split("_")[1]) if "_" in wan_str else int(wan_str)
                        if 0 <= wan_idx < num_wans:
                            draw_line(mec_positions[mec_id], wan_positions[wan_idx])
                    except (ValueError, IndexError):
                        pass
            else:
                draw_line(mec_positions[mec_id], wan_positions[mec_id % num_wans])

    # Radio → MEC
    for radio_id in range(num_radios):
        mec_list = infrastructure.get("radio_to_mec", {}).get(f"radio_{radio_id}", [])
        if mec_list:
            for mec_str in mec_list:
                try:
                    mec_idx = int(mec_str.split("_")[1]) if "_" in mec_str else int(mec_str)
                    if 0 <= mec_idx < num_mecs:
                        draw_line(radio_positions[radio_id], mec_positions[mec_idx])
                except (ValueError, IndexError):
                    pass
        else:
            if num_mecs > 0:
                draw_line(radio_positions[radio_id],
                          mec_positions[radio_id % num_mecs])

    # Device → Radio (thin band per radio group, not individual lines)
    for radio_id, dev_list in radio_to_devices.items():
        if radio_id >= num_radios:
            continue
        radio_x, radio_y = radio_positions[radio_id]
        dev_x_min = device_positions.get(min(dev_list), (radio_x, radio_y))[0]
        dev_x_max = device_positions.get(max(dev_list), (radio_x, radio_y))[0]
        ax.plot([radio_x, dev_x_min],
                [radio_y - 0.015, device_y + 0.015],
                color='#999999', alpha=0.25, linewidth=1.2, zorder=1)
        ax.plot([radio_x, dev_x_max],
                [radio_y - 0.015, device_y + 0.015],
                color='#999999', alpha=0.25, linewidth=1.2, zorder=1)

    for radio_id, dev_list in radio_to_devices.items():
        if radio_id >= num_radios:
            continue
        radio_x, radio_y = radio_positions[radio_id]
        ranges_str = compute_device_ranges(dev_list)
        radio_dev_essences = set()
        for dev_id in dev_list:
            radio_dev_essences.add(
                get_device_essence(dev_id, normal_indices,
                                   malfunctioning_indices,
                                   adversary_indices))
        essence_label = "+".join(sorted(radio_dev_essences))[:10]
        ax.text(radio_x, radio_y - 0.055, ranges_str, ha='center', va='top',
                fontsize=5.5, color='#555555', fontweight='bold')
        ax.text(radio_x, radio_y - 0.062, essence_label, ha='center', va='top',
                fontsize=5, color='#555555', style='italic')

    failed_components = []
    for i in range(num_radios):
        if get_infrastructure_essence(f"radio_{i}", failure_events) == "failed":
            failed_components.append(f"Radio-{i+1}")
    for i in range(num_mecs):
        if get_infrastructure_essence(f"mec_{i}", failure_events) == "failed":
            failed_components.append(f"MEC-{i+1}")
    for i in range(num_wans):
        if get_infrastructure_essence(f"wan_{i}", failure_events) == "failed":
            failed_components.append(f"WAN-{i+1}")
    for i in range(num_clouds):
        if get_infrastructure_essence(f"cloud_{i}", failure_events) == "failed":
            failed_components.append(f"Cloud-{i+1}")

    if failed_components:
        ax.text(0.5, 0.012, f"Failed: {', '.join(failed_components)}",
                ha='center', va='bottom', fontsize=8,
                color='#d62728', fontweight='bold')

    total_normal = len(normal_indices)
    total_malf = len(malfunctioning_indices)
    total_adv = len(adversary_indices)
    essence_text = f"N={total_normal}  M={total_malf}  A={total_adv}"
    ax.text(0.02, 0.012, essence_text, ha='left', va='bottom',
            fontsize=8, color='#333333', fontweight='bold')

    plt.tight_layout()

    if output_dir is None:
        if version_tag:
            output_dir = f"docs/images/{version_tag}/{scenario_name}"
        else:
            output_dir = f"docs/images/{scenario_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = Path(output_dir) / "topology_diagram.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"  ✅ Saved topology diagram to {output_path}")
    plt.close(fig)

    return str(output_path)


def generate_all_scenario_topologies(
        version_tag: str,
        scenarios: Optional[List[str]] = None,
        seed: int = 1) -> Dict[str, Optional[str]]:
    print(f"DEBUG generate_all_scenario_topologies: version_tag={version_tag!r}, scenarios={scenarios}, seed={seed}")
    if scenarios is None:
        scenarios = ["S1_HorizontalOnly", "S2_VerticalOnly",
                     "S3_JointTrust", "S4_Adversarial"]

    results = {}
    for scenario in scenarios:
        try:
            path = generate_topology_diagram(scenario, version_tag, seed)
            results[scenario] = path
            print(f"  ✅ {scenario}: {path}")
        except Exception as e:
            print(f"  ❌ {scenario}: {e}")
            results[scenario] = None

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate topology diagrams for S1-S4 scenarios")
    parser.add_argument("--version", type=str, default=None,
                        help="Version tag for output subfolder (default: root folder)")
    parser.add_argument("--scenarios", nargs="+",
                        default=["S1_HorizontalOnly", "S2_VerticalOnly",
                                 "S3_JointTrust", "S4_Adversarial"],
                        help="Scenarios to generate diagrams for")
    parser.add_argument("--seed", type=int, default=1,
                        help="Seed number to use for infrastructure data")
    args = parser.parse_args()

    results = generate_all_scenario_topologies(
        args.version, args.scenarios, args.seed)

    print("\n" + "=" * 60)
    print("TOPOLOGY DIAGRAM GENERATION COMPLETE")
    print("=" * 60)
    for scenario, path in results.items():
        status = "✅" if path else "❌"
        print(f"  {status} {scenario}: {path or 'FAILED'}")