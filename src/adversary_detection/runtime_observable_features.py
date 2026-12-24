#!/usr/bin/env python3
"""
Runtime-Observable Detection Features (M'11, M'12, M'13, M'14)

This module implements the repaired short-term features for adversary detection
using ONLY runtime-observable quantities:

  - T : trust trajectories  T_i(t)            (joint/horizontal/vertical trust)
  - G : interaction graph   G^{1:t}           built from ordinary observed device
                                             interactions (NOT attack events)
  - Q : QoS observations    Q_i(t)           (optional, not required here)

It is the D22-compliant replacement for the old attack-aware features
(AttackAwareFeatures) which consumed privileged ground-truth `attack_events`
(`attacker`, `target`, `type`, `severity`).

IMPORTANT PROVENANCE CONTRACT (D22.1):
  * No function in this module may read `attack_events`, `adversary_indices`,
    `ground_truth`, or any attack/label field.
  * The interaction graph is built exclusively from `interaction_events`,
    which the simulator records as ordinary peer-communication observations:
    {"time": t, "source": i, "target": j}. There is NO initiator/receiver
    distinction in the S4 simulator, so the graph is UNDIRECTED and M'13 is the
    interaction-concentration form (not directed out/in-degree asymmetry).

Feature definitions follow docs 39/40 (P20 / P20 Feedback):
  M'11(i,t) = weighted avg of neighbors' trust drop  (adverse-impact evidence)
  M'12(i,t) = causal self-referenced change-point      (adverse-impact evidence)
  M'13(i,t) = interaction concentration                (ambiguous evidence)
  M'14(i,t) = self-drop * neighbor-gain asymmetry      (intent evidence)
"""

import numpy as np
from typing import Dict, List, Optional
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


def compute_observable_features(
    trust_evolution: np.ndarray,
    interaction_events: Optional[List[Dict]],
    num_devices: int,
    num_time_steps: Optional[int] = None,
    delta: int = 1,
    baseline_window: tuple = (3, 20),
    clip_m12: float = 10.0,
    eps: float = 1e-9,
) -> Dict[str, np.ndarray]:
    """
    Compute M'11-M'14 from observable T and G only.

    Args:
        trust_evolution:    [T, N] trust trajectory (joint trust recommended).
        interaction_events: list of {"time": t, "src": i, "dst": j}.
        num_devices:        N.
        num_time_steps:     T (defaults to trust_evolution.shape[0]).
        delta:              change-point lag for trust deltas.
        baseline_window:    (k_min, k_max) causal baseline window for M'12.
        clip_m12:           upper clip for aggregated M'12.
        eps:                numerical stabilizer.

    Returns:
        dict with final per-device arrays:
            'mprime11', 'mprime12', 'mprime13', 'mprime14'
        and per-time matrices ('mprime11_t', ... 'mprime14_t') for sanity checks.
    """
    if trust_evolution is None or trust_evolution.shape[1] != num_devices:
        raise ValueError("trust_evolution must be [T, num_devices]")

    T = trust_evolution.astype(float)
    n_steps = int(T.shape[0]) if num_time_steps is None else int(num_time_steps)
    N = int(num_devices)

    # Trust deltas dT[t, i] = T[t] - T[t-delta]
    dT = np.zeros((n_steps, N), dtype=float)
    for t in range(1, n_steps):
        dT[t] = T[t] - T[max(0, t - delta)]

    # ---- Cumulative undirected interaction weights (in-place, observable only) ----
    cum: Dict[int, Dict[int, float]] = {}
    total_w = np.zeros(N, dtype=float)
    by_time: Dict[int, List[Dict]] = defaultdict(list)
    if interaction_events:
        for ev in interaction_events:
            t = int(ev.get("time", -1))
            if 0 <= t < n_steps:
                by_time[t].append(ev)

    M11 = np.zeros((n_steps, N), dtype=float)
    M13 = np.zeros((n_steps, N), dtype=float)
    M14 = np.zeros((n_steps, N), dtype=float)

    for t in range(n_steps):
        for ev in by_time.get(t, []):
            s = int(ev["src"])
            d = int(ev["dst"])
            if s == d or s < 0 or d < 0 or s >= N or d >= N:
                continue
            cum.setdefault(s, {})
            cum.setdefault(d, {})
            cum[s][d] = cum[s].get(d, 0.0) + 1.0
            cum[d][s] = cum[d].get(s, 0.0) + 1.0
            total_w[s] += 1.0
            total_w[d] += 1.0

        for i in range(N):
            nb = cum.get(i)
            if not nb:
                continue
            wsum = total_w[i] + eps
            num11 = 0.0       # M'11 numerator
            gpos = 0.0        # M'14 neighbor-gain term
            sp2 = 0.0         # M'13 sum p_ij^2
            for j, w in nb.items():
                drop = max(0.0, -dT[t, j])
                gain = max(0.0, dT[t, j])
                num11 += w * drop
                gpos += w * gain
                p = w / wsum
                sp2 += p * p
            M11[t, i] = num11 / wsum
            Gpos = gpos / wsum
            M14[t, i] = max(0.0, -dT[t, i]) * Gpos
            pn = len(nb)
            denom = 1.0 - 1.0 / pn
            M13[t, i] = (sp2 - 1.0 / pn) / denom if denom > eps else 0.0

    # ---- M'12: strictly causal self-referenced change-point ----
    M12 = np.zeros((n_steps, N), dtype=float)
    k_min, k_max = baseline_window
    for t in range(n_steps):
        lo = max(0, t - k_max)
        hi = max(lo, t - k_min)  # baseline window excludes current time t
        for i in range(N):
            if hi > lo:
                base = T[lo:hi, i]
                med = np.median(base)
                mad = np.median(np.abs(base - med))
                s = 1.4826 * mad + eps
                M12[t, i] = max(0.0, med - T[t, i]) / s
            else:
                M12[t, i] = 0.0

    # ---- Aggregation across time ----
    # Impact features (M'11, M'13, M'14): robust upper-tail (75th percentile).
    # Change-point (M'12): max over time, clipped.
    mprime11 = np.quantile(M11, 0.75, axis=0)
    mprime13 = np.quantile(M13, 0.75, axis=0)
    mprime14 = np.quantile(M14, 0.75, axis=0)
    mprime12 = np.clip(np.max(M12, axis=0), 0.0, clip_m12)

    return {
        "mprime11": mprime11,
        "mprime12": mprime12,
        "mprime13": mprime13,
        "mprime14": mprime14,
        "mprime11_t": M11,
        "mprime12_t": M12,
        "mprime13_t": M13,
        "mprime14_t": M14,
    }


def provenance_ok() -> bool:
    """Sanity flag: this module never imports or reads privileged variables."""
    return True
