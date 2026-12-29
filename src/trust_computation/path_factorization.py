"""Path-factorization / interaction-aggregation for per-node malfunction attribution.

Treats a service path's end-to-end quality as a factorization (composition) of per-node
functions: for device k on path P_k, observed quality q_k ~= prod_{v in P_k} h_v
(log-linear: log q_k ~= sum_{v in P_k} log h_v). With many devices/interactions per
path, the per-node factors h_v are inferred by (ridge-regularized) log-linear least
squares on the device-path incidence structure, and nodes whose factor is
significantly degraded vs a nominal/baseline are flagged as the malfunctioning node.

This attributes malfunction to a specific node from many interaction observations,
without trusting that node's self-report and without copying neighbors.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _layer_key(layer: str) -> str:
    return (layer or "").lower()


def build_device_node_paths(device_paths: Dict, num_devices: int) -> List[List[str]]:
    """Flatten per-device layer arrays into an ordered list of node ids per device.

    Supports the ``uses_wan``/``uses_cloud`` optional-layer flags (optional WAN/Cloud
    are only included when present/used). Node ids are ``<layer>_<index>`` (or the
    raw ids if the arrays already contain them).
    """
    radio = device_paths.get("radio") or []
    mec = device_paths.get("mec") or []
    wan = device_paths.get("wan") or []
    cloud = device_paths.get("cloud") or []
    uses_wan = device_paths.get("uses_wan")
    uses_cloud = device_paths.get("uses_cloud")

    def _at(arr, i, default=None):
        try:
            v = arr[i]
            return default if v is None else v
        except Exception:
            return default

    def _node(layer, idx):
        # Build a valid node id only for non-negative, present indices (avoid
        # phantom ids like cloud_-1 from optional/absent layers).
        try:
            j = int(idx)
        except Exception:
            return None
        if j < 0:
            return None
        return f"{layer}_{j}"

    paths: List[List[str]] = []
    for k in range(num_devices):
        nodes: List[str] = []
        r = _at(radio, k)
        if r is not None:
            nid = _node("radio", r)
            if nid: nodes.append(nid)
        m = _at(mec, k)
        if m is not None:
            nid = _node("mec", m)
            if nid: nodes.append(nid)
        # wan (optional)
        if uses_wan is not None:
            uw = bool(_at(uses_wan, k, False))
        else:
            uw = _at(wan, k) is not None
        if uw:
            w = _at(wan, k)
            if w is not None:
                nid = _node("wan", w)
                if nid: nodes.append(nid)
        c = _at(cloud, k)
        if c is not None:
            nid = _node("cloud", c)
            if nid: nodes.append(nid)
        paths.append(nodes)
    return paths


def fit_path_factors(
    paths: Sequence[Sequence[str]],
    quality: Sequence[float],
    nominal: Optional[Sequence[float]] = None,
    ridge: float = 0.1,
    min_path_len: int = 1,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Fit per-node multiplicative factors h_v from per-device quality.

    Model (log-linear): log q_k ~= sum_{v in P_k} log h_v  (optionally relative to a
    per-device nominal log-quality log nominal_q_k). Solves for log h_v by
    ridge-regularized least squares on the device x node incidence matrix, with a
    prior toward log(nominal_v) when supplied.

    Args:
        paths: per-device list of node ids (ordered along the path).
        quality: per-device observed quality q_k > 0 (e.g., final device trust).
        nominal: optional per-device nominal quality (expected/path-nominal) q~_k.
        ridge: ridge strength toward the prior (0 = plain least squares).
    Returns:
        (factors, log_factors, residuals) where factors maps node id -> h_v,
        log_factors is the vector of log h_v in the order of the sorted node ids,
        residuals are per-device log-residuals.
    """
    # Collect nodes and build incidence matrix.
    node_ids = sorted({n for p in paths for n in p})
    idx = {n: i for i, n in enumerate(node_ids)}
    n_dev = len(paths)
    A = np.zeros((n_dev, len(node_ids)), dtype=float)
    log_q = np.zeros(n_dev, dtype=float)
    log_nom = np.zeros(n_dev, dtype=float)
    for k, p in enumerate(paths):
        # Device quality is the geometric mean of per-node values (as the engine builds
        # device trust), so log q_k = (1/L_k) * sum_{v in P_k} log h_v. Weight each node
        # occurrence by 1/L_k so the fit recovers the per-node h_v.
        Lk = max(len(p), 1)
        for v in p:
            if v in idx:
                A[k, idx[v]] += 1.0 / Lk
        qk = float(quality[k])
        log_q[k] = np.log(max(qk, 1e-9))
        if nominal is not None and k < len(nominal) and nominal[k] is not None:
            log_nom[k] = np.log(max(float(nominal[k]), 1e-9))
        else:
            log_nom[k] = 0.0  # no nominal -> relative log q
    # Target: log q_k - log nominal_k  (relative factor). If no nominal, target = log q_k.
    target = log_q - log_nom
    # Solve min ||A x - target||^2 + ridge*||x||^2  (ridge toward 0 = nominal=1 relative)
    # Normal equations with ridge.
    ATA = A.T @ A
    ATy = A.T @ target
    n = ATA.shape[0]
    # ridge toward log(nominal_v) if provided else 0; here use 0 (relative factors)
    reg = ridge * np.eye(n)
    x = np.linalg.solve(ATA + reg, ATy)
    # residuals
    resid = A @ x - target
    factors = {node_ids[i]: float(np.exp(x[i])) for i in range(n)}
    return factors, x, resid


def detect_degraded_nodes(
    factors: Dict[str, float],
    nominal: Optional[Dict[str, float]] = None,
    threshold: float = 0.85,
    min_node_observations: int = 5,
    node_paths: Optional[Sequence[Sequence[str]]] = None,
) -> List[Dict[str, object]]:
    """Flag nodes whose inferred factor is below a threshold (degraded).

    If nominal is given, compares factor to nominal (relative degradation).
    Otherwise flags factor < threshold (relative to the fitted scale). Requires a
    minimum number of path traversals per node to avoid flagging unobserved nodes.
    """
    # count traversals per node
    counts: Dict[str, int] = {}
    for p in (node_paths or []):
        for v in set(p):
            counts[v] = counts.get(v, 0) + 1
    flagged = []
    for v, h in factors.items():
        if counts.get(v, 0) < min_node_observations:
            continue
        base = (nominal or {}).get(v, None)
        if base is not None:
            rel = h / base if base > 0 else 1.0
        else:
            rel = h
        if rel < threshold:
            flagged.append({"node": v, "factor": float(h), "nominal": base, "relative": float(rel),
                            "observations": int(counts.get(v, 0))})
    flagged.sort(key=lambda d: d["relative"])
    return flagged


def analyze_seed_factorization(
    device_paths: Dict,
    device_quality: Sequence[float],
    nominal_device_quality: Optional[Sequence[float]] = None,
    threshold: float = 0.85,
    ridge: float = 0.1,
    component_telemetry_qos: Optional[Dict] = None,
) -> Dict[str, object]:
    """Convenience: factor one seed's device quality over its paths and flag nodes.

    Args:
        device_paths: the ``device_paths`` dict (radio/mec/wan/cloud/uses_* arrays).
        device_quality: per-device observed quality (e.g., final device trust).
        nominal_device_quality: optional per-device nominal quality.
        component_telemetry_qos: optional per-component dict with ``qos_indicators``
            (raw) and/or ``trust_level_self_report``, used to build a per-node
            KPI-based nominal and to report the self-expressed vs detected values.
    Returns:
        dict with per-node factors, flagged degraded nodes, and a per-node table
        (factor, self-reported trust, KPI health, relative to KPI nominal).
    """
    num_devices = len(device_quality)
    paths = build_device_node_paths(device_paths, num_devices)
    factors, log_factors, resid = fit_path_factors(paths, device_quality, nominal=nominal_device_quality, ridge=ridge)

    # Per-node nominal from KPI health (if telemetry_qos provided) and per-node table.
    def _kpi_health(comp: Dict) -> Optional[float]:
        q = (comp or {}).get("qos_indicators") or {}
        if not q:
            return None
        vals = []
        for k, v in q.items():
            vals.append(_normalize_health(k, float(v)))
        return float(np.mean(vals)) if vals else None

    def _normalize_health(name: str, value: float) -> float:
        n = name.lower()
        if any(k in n for k in ("availability", "success_rate", "reliability")):
            return float(np.clip(value, 0, 1))
        if any(k in n for k in ("latency", "processing_latency", "proc_latency")):
            return float(np.exp(-value / 100.0))
        if "packet_loss" in n or n == "loss":
            return float(max(0.0, 1.0 - value * 2.0))
        if "cpu_utilization" in n or n == "cpu":
            return float(max(0.0, 1.0 - value))
        if "bandwidth" in n:
            return float(np.clip(value / 100.0, 0, 1))
        if "signal" in n:
            return float(np.clip((value + 100.0) / 30.0, 0, 1))
        return 0.5

    per_node = []
    for node, h in factors.items():
        info = (component_telemetry_qos or {}).get(node) or {}
        self_report = info.get("trust_level_self_report")
        kpi_h = _kpi_health(info)
        nominal_v = kpi_h if kpi_h is not None else None
        rel = (h / nominal_v) if (nominal_v and nominal_v > 0) else None
        per_node.append({"node": node, "layer": info.get("layer"),
                        "factor": float(h), "self_report_trust": self_report,
                        "kpi_health": kpi_h, "relative_to_kpi": rel})

    flagged = []
    for r in per_node:
        rel = r["relative_to_kpi"]
        if rel is not None:
            is_bad = rel < threshold
        else:
            # no KPI nominal: flag by absolute factor relative to a robust baseline
            is_bad = r["factor"] < threshold
        if is_bad:
            flagged.append(r)
    flagged.sort(key=lambda d: (d["relative_to_kpi"] if d["relative_to_kpi"] is not None else 0.0))
    return {
        "n_devices": num_devices,
        "n_nodes": len(factors),
        "factors": factors,
        "flagged_degraded_nodes": flagged,
        "per_node": per_node,
        "residual_rms_log": float(np.sqrt(np.mean(resid ** 2))) if len(resid) else 0.0,
        "mean_quality": float(np.mean(np.asarray(device_quality, dtype=float))),
    }


def save_factorization_analysis(path: str, result: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)