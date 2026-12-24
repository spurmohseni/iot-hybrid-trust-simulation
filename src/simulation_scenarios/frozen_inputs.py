"""Frozen-input freeze/load helpers.

A frozen input snapshot records everything needed to reconstruct a run's inputs
without re-drawing them from the seed, so a run can be replayed byte-for-byte:

    {
      "scenario", "seed", "config_profile", "num_devices", "num_time_steps",
      "device_data", "infrastructure_data", "service_quality_data",
      "behaviour_profiles", "normal_indices", "malfunctioning_indices",
      "adversary_indices", "input_sha256" (hash of the canonical payload),
    }

`freeze_payload` captures these from a constructed scenario; `load_frozen`
returns them (and the canonical hash) for replay.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional

INDEX_KEYS = ("normal_indices", "malfunctioning_indices", "adversary_indices")


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    # numpy arrays / scalars
    if hasattr(obj, "tolist"):
        try:
            return _to_jsonable(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item"):
        try:
            return _to_jsonable(obj.item())
        except Exception:
            pass
    return obj


def _sha256_obj(obj: Any) -> str:
    blob = json.dumps(_to_jsonable(obj), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def freeze_payload(
    scenario: str,
    seed: int,
    config,
    device_data: Any,
    infrastructure_data: Any = None,
    service_quality_data: Any = None,
    behaviour_profiles: Any = None,
    normal_indices: Any = None,
    malfunctioning_indices: Any = None,
    adversary_indices: Any = None,
    derived: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a frozen-input payload from a constructed scenario's inputs.

    ``derived`` can carry scenario-specific computed arrays the trust
    computation consumes (e.g. S1 ``trust_relationships``/``trust_timeseries``)
    so a replay reproduces them exactly instead of re-deriving them.
    """
    payload: Dict[str, Any] = {
        "scenario": scenario,
        "seed": int(seed),
        "config_profile": getattr(config, "config_profile", None) or "manuscript3",
        "num_devices": int(getattr(config, "num_devices", len(device_data or []))),
        "num_time_steps": int(getattr(config, "num_time_steps", 0) or 0),
        "device_data": _to_jsonable(device_data),
        "infrastructure_data": _to_jsonable(infrastructure_data) if infrastructure_data is not None else None,
        "service_quality_data": _to_jsonable(service_quality_data) if service_quality_data is not None else None,
        "behaviour_profiles": _to_jsonable(behaviour_profiles) if behaviour_profiles is not None else None,
        "normal_indices": _to_jsonable(normal_indices) if normal_indices is not None else None,
        "malfunctioning_indices": _to_jsonable(malfunctioning_indices) if malfunctioning_indices is not None else None,
        "adversary_indices": _to_jsonable(adversary_indices) if adversary_indices is not None else None,
    }
    if derived:
        payload["derived"] = _to_jsonable(derived)
    payload["input_sha256"] = _sha256_obj(payload)
    return payload


def write_frozen(payload: Dict[str, Any], out_dir: str, scenario: str, seed: int) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{scenario}_seed-{int(seed)}_inputs.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def load_frozen(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def frozen_path(frozen_dir: str, scenario: str, seed: int) -> str:
    return os.path.join(frozen_dir, f"{scenario}_seed-{int(seed)}_inputs.json")