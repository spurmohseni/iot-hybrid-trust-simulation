"""Joint fusion engine (F6).

Why fusion needs a choice
-------------------------
Two trust channels answer different questions:

    T_H  "is this device behaving?"        (peer-observed behaviour)
    T_V  "is this device's path healthy?"  (infrastructure measurement)

A single composite ``T_J`` is useful for ranking, but *how* the two are
combined is a modelling decision with real consequences, not a tuning detail.

The default in the literature — a weighted sum — is **fully compensatory**:
a high score on one channel can cancel a catastrophic score on the other.

    T_H = 0.90, T_V = 0.20, w = 0.767  ->  T_J = 0.737

That reads as "mostly trustworthy", but T_V = 0.20 means the infrastructure
supporting this device is essentially gone. For trust this is a category
error: the service does not work, however well the device behaves.

This module therefore makes the aggregation **selectable**, because the right
rule depends on the application:

    weighted_sum   fully compensatory      — ranking, best-effort services
    min            non-compensatory        — hard requirements, weakest link
    harmonic       smooth non-compensatory — continuous alternative to min
    veto           hard cut                — strict admission control

Application guidance (see the ELI5 / fusion-essence doc):

| Application                        | Suggested rule | Why |
|------------------------------------|----------------|-----|
| Best-effort sensing, analytics     | weighted_sum   | a good device can compensate a mediocre path |
| Safety-critical control, actuation | min            | no compensation below a floor |
| Service selection among many       | harmonic       | penalises imbalance, no cliff |
| Admission / quarantine decisions   | veto           | any breach disqualifies |

The rule is configuration, not code. ``conf/<profile>/model_parameters.yaml``
declares ``joint_fusion`` with the floors, the breach policy, and the weights.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("JointFusion")

# Recognised floor-breach policies.
POLICY_MIN = "min"
POLICY_HARMONIC = "harmonic"
POLICY_WEIGHTED_SUM = "weighted_sum"
POLICY_VETO = "veto"

VALID_POLICIES = (POLICY_MIN, POLICY_HARMONIC, POLICY_WEIGHTED_SUM, POLICY_VETO)

# Default floors. These are POLICY (minimum acceptable), not fitted parameters.
DEFAULT_FLOOR_H = 0.35
DEFAULT_FLOOR_V = 0.25


class FusionConfigError(ValueError):
    """Raised when joint_fusion configuration is missing or inconsistent."""


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise FusionConfigError(f"joint_fusion.{name} must be numeric, got {value!r}")


def resolve_fusion_config(model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalise the ``joint_fusion`` block.

    Raises
    ------
    FusionConfigError
        If the block is absent, the policy is unknown, or the weights do not
        sum to 1. Configuration errors must be loud, not defaulted.
    """
    block = (model_cfg or {}).get("joint_fusion")
    if not isinstance(block, dict):
        raise FusionConfigError(
            "model_parameters.yaml must contain a 'joint_fusion' mapping with "
            "'floors', 'on_floor_breach', and 'weights'."
        )

    weights = block.get("weights")
    if not isinstance(weights, dict):
        raise FusionConfigError("joint_fusion.weights must be a mapping")

    w_h = _as_float(weights.get("horizontal"), "weights.horizontal")
    w_v = _as_float(weights.get("vertical"), "weights.vertical")

    if abs((w_h + w_v) - 1.0) > 1e-6:
        raise FusionConfigError(
            f"joint_fusion.weights must sum to 1.0, got {w_h + w_v}"
        )

    floors = block.get("floors", {})
    if not isinstance(floors, dict):
        raise FusionConfigError("joint_fusion.floors must be a mapping")

    f_h = _as_float(floors.get("horizontal", DEFAULT_FLOOR_H), "floors.horizontal")
    f_v = _as_float(floors.get("vertical", DEFAULT_FLOOR_V), "floors.vertical")

    for name, val in (("floors.horizontal", f_h), ("floors.vertical", f_v)):
        if not (0.0 <= val <= 1.0):
            raise FusionConfigError(f"joint_fusion.{name} must be in [0,1], got {val}")

    policy = str(block.get("on_floor_breach", POLICY_MIN)).strip().lower()
    if policy not in VALID_POLICIES:
        raise FusionConfigError(
            f"joint_fusion.on_floor_breach must be one of {VALID_POLICIES}, "
            f"got {policy!r}"
        )

    return {
        "w_h": w_h,
        "w_v": w_v,
        "floor_h": f_h,
        "floor_v": f_v,
        "on_floor_breach": policy,
    }


def _weighted_sum(th: np.ndarray, tv: np.ndarray, w_h: float, w_v: float) -> np.ndarray:
    return w_h * th + w_v * tv


def _min_rule(th: np.ndarray, tv: np.ndarray) -> np.ndarray:
    return np.minimum(th, tv)


def _harmonic(th: np.ndarray, tv: np.ndarray, w_h: float, w_v: float) -> np.ndarray:
    """Weighted harmonic mean; smooth and non-compensatory.

    ``1 / (w_H/T_H + w_V/T_V)``. Tends to ``min`` as the weights concentrate.
    A zero on either channel yields zero, which is correct: a dead component
    cannot be averaged away.
    """
    safe_th = np.clip(th, 1e-9, None)
    safe_tv = np.clip(tv, 1e-9, None)
    return 1.0 / (w_h / safe_th + w_v / safe_tv)


def fuse(
    t_h: np.ndarray,
    t_v: np.ndarray,
    cfg: Dict[str, Any],
    *,
    respect_floors: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Combine horizontal and vertical trust according to ``cfg``.

    Parameters
    ----------
    t_h, t_v : array_like, same shape
        Horizontal and vertical trust in [0, 1].
    cfg : dict
        Output of :func:`resolve_fusion_config`.
    respect_floors : bool
        When False the floor logic is bypassed and the weights apply
        everywhere. Useful for ablation and for the ``weighted_sum`` policy,
        which is identical with or without floors.

    Returns
    -------
    (joint, info)
        ``joint`` is the composite trust; ``info`` records the policy, how
        many elements breached a floor, and the pre-fusion means, so the run
        can report the mechanism that produced its numbers.
    """
    th = np.asarray(t_h, dtype=float)
    tv = np.asarray(t_v, dtype=float)

    if th.shape != tv.shape:
        raise ValueError(
            f"horizontal and vertical trust must have the same shape, "
            f"got {th.shape} and {tv.shape}"
        )

    w_h = float(cfg["w_h"])
    w_v = float(cfg["w_v"])
    floor_h = float(cfg["floor_h"])
    floor_v = float(cfg["floor_v"])
    policy = cfg["on_floor_breach"]

    th_clip = np.clip(th, 0.0, 1.0)
    tv_clip = np.clip(tv, 0.0, 1.0)

    if policy == POLICY_WEIGHTED_SUM:
        # Fully compensatory; the floors are irrelevant by definition.
        joint = _weighted_sum(th_clip, tv_clip, w_h, w_v)
        breached = 0
    elif policy == POLICY_HARMONIC:
        # Smooth and non-compensatory, applied EVERYWHERE. It needs no gate:
        # a dead channel already drives the harmonic mean toward zero, and
        # there is no discontinuity to guard against. Applying it only below
        # a floor would reintroduce the very cliff it exists to avoid.
        joint = _harmonic(th_clip, tv_clip, w_h, w_v)
        breached = int(np.count_nonzero((th_clip < floor_h) | (tv_clip < floor_v)))
    else:
        # Gated policies: min | veto
        breached_mask = (th_clip < floor_h) | (tv_clip < floor_v)
        breached = int(np.count_nonzero(breached_mask))

        if respect_floors and breached > 0:
            if policy == POLICY_MIN:
                joint = _min_rule(th_clip, tv_clip)
            elif policy == POLICY_VETO:
                joint = np.where(breached_mask, 0.0, _weighted_sum(th_clip, tv_clip, w_h, w_v))
            else:  # pragma: no cover - guarded by resolve_fusion_config
                raise FusionConfigError(f"unknown policy {policy!r}")

            # Compensatory branch for elements that did not breach.
            safe = _weighted_sum(th_clip, tv_clip, w_h, w_v)
            joint = np.where(breached_mask, joint, safe)
        else:
            joint = _weighted_sum(th_clip, tv_clip, w_h, w_v)

    joint = np.clip(joint, 0.0, 1.0)

    info = {
        "policy": policy,
        "weights": {"horizontal": w_h, "vertical": w_v},
        "floors": {"horizontal": floor_h, "vertical": floor_v},
        "floors_respected": bool(respect_floors),
        "breached_elements": breached,
        "breached_fraction": (breached / joint.size) if joint.size else 0.0,
        "mean_horizontal": float(np.mean(th_clip)),
        "mean_vertical": float(np.mean(tv_clip)),
        "mean_joint": float(np.mean(joint)),
    }
    return joint, info


def describe(cfg: Dict[str, Any]) -> str:
    """One-line human-readable description of the active fusion rule."""
    return (
        f"on_floor_breach={cfg['on_floor_breach']} "
        f"w_H={cfg['w_h']:.4f} w_V={cfg['w_v']:.4f} "
        f"floor_H={cfg['floor_h']:.2f} floor_V={cfg['floor_v']:.2f}"
    )