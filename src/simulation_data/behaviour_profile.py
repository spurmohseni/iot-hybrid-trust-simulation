"""Device behaviour profile and transaction-outcome sampling.

Why this module exists
----------------------
The horizontal channel is supposed to judge **behaviour**: did the device do its
job correctly? The vertical channel judges **infrastructure**: was the path
healthy?

The only way to keep those separate is to make the *evidence* separate at the
source. This module does that by decomposing every transaction outcome into two
independent parts:

    delivered   ~ infrastructure availability   (vertical evidence)
    succeeded   ~ device behaviour, GIVEN delivery   (horizontal evidence)

``succeeded`` conditioned on ``delivered`` is the attribution residual: it is
what the device is responsible for, with the infrastructure's contribution
removed. That is exactly the field the design calls
``task_success_given_delivery`` and it is why it exists.

Nothing here reads a ground-truth label at inference time. The class-conditional
profiles are a *generation* mechanism (like the infrastructure failure
schedule); the trust model must infer behaviour from the observed outcomes
alone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("BehaviourProfile")

# Fields that describe a device's behaviour, i.e. what it is responsible for.
# Infrastructure-conditioned metrics (latency, jitter, signal) are excluded by
# construction — they are the vertical channel's business.
BEHAVIOUR_FIELDS = (
    "protocol_compliance",
    "result_correctness",
    "task_success_given_delivery",
    "output_integrity",
)

# Class-conditional Beta parameters (alpha, beta) for each behaviour field.
# Higher mean = better behaviour. These are the *latent* values; observations
# are noisy samples around them.
_PROFILE_PARAMS = {
    "normal": {
        "protocol_compliance": (9.0, 1.5),
        "result_correctness": (9.0, 1.5),
        "task_success_given_delivery": (9.5, 1.2),
        "output_integrity": (9.0, 1.5),
    },
    "malfunctioning": {
        "protocol_compliance": (2.0, 4.0),
        "result_correctness": (1.8, 4.5),
        "task_success_given_delivery": (2.2, 4.0),
        "output_integrity": (2.0, 4.0),
    },
}

# Neutral profile used when a device's class is unknown (never in this project,
    # but keeps the function total).
_NEUTRAL = {k: (4.0, 4.0) for k in BEHAVIOUR_FIELDS}


@dataclass
class BehaviourProfile:
    """A device's latent behaviour, plus the parameters used to generate it."""

    device_id: str
    service_type: str = ""
    # Latent per-field behaviour in [0,1]. This is what the model must infer.
    values: Dict[str, float] = field(default_factory=dict)
    # Probability that a request is delivered at all. Infrastructure's job.
    delivery_probability: float = 0.98

    def get(self, field_name: str, default: float = 0.5) -> float:
        return float(self.values.get(field_name, default))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "service_type": self.service_type,
            "values": dict(self.values),
            "delivery_probability": float(self.delivery_probability),
        }


def sample_profile(
    device_id: str,
    device_class: str,
    rng: np.random.Generator,
    service_type: str = "",
) -> BehaviourProfile:
    """Draw a latent behaviour profile for one device.

    Args:
        device_class: "normal" or "malfunctioning". Unknown values fall back to
            a neutral profile rather than raising, so a new cohort can be added
            without breaking generation.
    """
    params = _PROFILE_PARAMS.get(device_class, _NEUTRAL)
    values = {}
    for name in BEHAVIOUR_FIELDS:
        a, b = params.get(name, _NEUTRAL[name])
        values[name] = float(np.clip(rng.beta(a, b), 0.0, 1.0))

    # Delivery probability is the infrastructure's contribution; it is not part
    # of the device's behaviour and must never enter the horizontal channel.
    if device_class == "malfunctioning":
        delivery = float(np.clip(rng.normal(0.86, 0.06), 0.5, 1.0))
    else:
        delivery = float(np.clip(rng.normal(0.97, 0.02), 0.8, 1.0))

    return BehaviourProfile(
        device_id=str(device_id),
        service_type=service_type,
        values=values,
        delivery_probability=delivery,
    )


def sample_outcome(
    profile: BehaviourProfile,
    rng: np.random.Generator,
    path_delivered: bool = True,
) -> Dict[str, Any]:
    """Sample one transaction outcome for a provider.

    The decomposition is the point:

    * ``delivered`` — did the packet arrive? Depends on the *path*, not the
      provider's correctness.
    * ``succeeded`` — given it arrived, did the work succeed? Depends on the
      provider's behaviour.

    Returns a dict with both flags plus ``quality``, the requirement-relative
    score the horizontal channel consumes.

    Args:
        path_delivered: whether the infrastructure delivered the request. When
            False the transaction failed for infrastructure reasons and the
            device is *not* responsible.
    """
    delivered = bool(path_delivered) and (rng.random() < profile.delivery_probability)

    if delivered:
        p = profile.get("task_success_given_delivery")
        succeeded = bool(rng.random() < p)
        # Quality combines correctness and integrity of the produced output.
        quality = 0.5 * profile.get("result_correctness") + 0.5 * profile.get("output_integrity")
        if not succeeded:
            quality *= 0.5
    else:
        succeeded = False
        quality = 0.0

    return {
        "delivered": delivered,
        "succeeded": succeeded,
        "quality": float(np.clip(quality, 0.0, 1.0)),
        # The residual the horizontal channel is allowed to use.
        "attributable_quality": float(np.clip(quality if delivered else 0.5, 0.0, 1.0)),
    }


def annotate_devices_with_behaviour(
    device_data: list,
    device_classes: Dict[str, str],
    seed: int = 0,
) -> Dict[str, BehaviourProfile]:
    """Attach a latent behaviour profile to every device record.

    Args:
        device_data: device records (mutated in place).
        device_classes: ``device_id -> "normal" | "malfunctioning"``.
        seed: RNG seed.

    Returns:
        ``device_id -> BehaviourProfile``.
    """
    rng = np.random.default_rng(seed)
    profiles: Dict[str, BehaviourProfile] = {}

    for dev in device_data or []:
        if not isinstance(dev, dict):
            continue
        dev_id = str(dev.get("device_id", ""))
        if not dev_id:
            continue
        cls = device_classes.get(dev_id, "normal")
        service_type = dev.get("service_type", "")
        prof = sample_profile(dev_id, cls, rng, service_type=service_type)

        # Expose the latent fields on the record so the trust code can read
        # them as device behaviour (NOT as infrastructure evidence).
        for name, value in prof.values.items():
            dev[name] = float(value)
        dev["behaviour_profile"] = prof.to_dict()
        profiles[dev_id] = prof

    logger.info(
        "Assigned behaviour profiles to %d devices (%d classes)",
        len(profiles), len(set(device_classes.values())),
    )
    return profiles