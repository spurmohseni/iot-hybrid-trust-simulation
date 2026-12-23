"""T5.1: structured evidence records for the horizontal channel.

Implements the three evidence types the manuscript claims
(`simulation_setup.tex:31`):

  * interaction outcomes   — success/failure attributable to the responder
  * peer ratings           — the requester's assessment of the provider
  * neighbour feedback     — aggregate of ratings a device has received

All three are *asymmetric* by construction: a record names a requester and a
provider, and a rating flows requester -> provider only. This is what makes
them a genuine peer evaluation rather than a symmetric similarity score.

The module is intentionally dependency-free so every scenario (S1/S2/S3/S5/S6)
can share one implementation.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger("EvidenceRecords")

# Quality at or above this counts as a successful interaction.
DEFAULT_SUCCESS_THRESHOLD = 0.6


@dataclass
class InteractionRecord:
    """One service transaction, from the requester's point of view."""

    time: int
    requester: int
    provider: int
    service: str
    requirement: Dict[str, float] = field(default_factory=dict)
    measured: Dict[str, float] = field(default_factory=dict)
    quality: float = 0.5
    success: bool = False
    # Behaviour-attributable quality: the part the provider is responsible for,
    # with the infrastructure contribution conditioned out. This is the ONLY
    # figure the horizontal trust update may consume. `quality` above is the
    # requirement-relative transaction outcome and is for evidence/attribution.
    attributable_quality: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "requester": int(self.requester),
            "provider": int(self.provider),
            "service": self.service,
            "requirement": dict(self.requirement),
            "measured": dict(self.measured),
            "quality": float(self.quality),
            "success": bool(self.success),
            "attributable_quality": (
                float(self.attributable_quality)
                if self.attributable_quality is not None else None
            ),
        }


@dataclass
class RatingRecord:
    """A requester's assessment of a provider after one interaction."""

    time: int
    source: int      # the requester who produced this rating
    target: int      # the provider being rated
    rating: float    # [0, 1]
    service: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "source": int(self.source),
            "target": int(self.target),
            "rating": float(self.rating),
            "service": self.service,
        }


class EvidenceStore:
    """T5.1: one per scenario, shared by all trust code.

    Responsibilities
    ----------------
    * record interaction outcomes (T5.2)
    * emit asymmetric peer ratings (T5.3)
    * maintain a sliding window of received ratings per device (T5.4)
    * expose a derived interaction-frequency view so existing readers of
      ``interaction_frequencies`` keep working unchanged
    """

    def __init__(self, num_devices: int, window: int = 20,
                 success_threshold: float = DEFAULT_SUCCESS_THRESHOLD,
                 rating_noise: float = 0.05, seed: int = 0):
        self.num_devices = int(num_devices)
        self.window = int(window)
        self.success_threshold = float(success_threshold)
        self.rating_noise = float(rating_noise)

        self.interactions: List[InteractionRecord] = []
        self.ratings: List[RatingRecord] = []

        # per-target deque of ratings received
        self._received: Dict[int, Deque[RatingRecord]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )

        # derived symmetric count matrix (backward compatibility)
        self._freq: Dict[tuple, int] = defaultdict(int)

        self._rng = __import__("numpy").random.default_rng(seed)

    # -- T5.2 interaction outcomes ------------------------------------------

    def record_interaction(self, requester: int, provider: int, service: str,
                           requirement: Optional[Dict[str, float]],
                           measured: Optional[Dict[str, float]],
                           quality: float,
                           time: int = 0,
                           attributable_quality: Optional[float] = None) -> InteractionRecord:
        """Record one transaction and derive its success flag.

        ``quality`` is expected to be the requirement-relative transaction
        outcome when a requirement is known; ``attributable_quality`` is the
        behaviour-only component the provider is responsible for. The two are
        kept separate so the record can describe the transaction fully while
        the trust update consumes only the attributable part.
        """
        q = float(min(1.0, max(0.0, quality)))
        aq = None if attributable_quality is None else float(
            min(1.0, max(0.0, attributable_quality)))
        rec = InteractionRecord(
            time=int(time),
            requester=int(requester),
            provider=int(provider),
            service=service,
            requirement=dict(requirement or {}),
            measured=dict(measured or {}),
            quality=q,
            success=bool(q >= self.success_threshold),
            attributable_quality=aq,
        )
        self.interactions.append(rec)

        # Derived frequency view (symmetric), so existing code is unaffected.
        if requester != provider:
            self._freq[(requester, provider)] += 1
            self._freq[(provider, requester)] += 1

        return rec

    # -- T5.3 peer ratings ---------------------------------------------------

    def emit_rating(self, requester: int, provider: int, quality: float,
                    service: str = "", time: int = 0) -> RatingRecord:
        """The requester rates the provider. Asymmetric by construction.

        Noise is added so that ratings are a noisy observation of quality, not
        a copy of it. The rating is clamped to [0, 1].
        """
        noisy = float(quality) + float(self._rng.normal(0.0, self.rating_noise))
        rec = RatingRecord(
            time=int(time),
            source=int(requester),
            target=int(provider),
            rating=float(min(1.0, max(0.0, noisy))),
            service=service,
        )
        self.ratings.append(rec)
        self._received[rec.target].append(rec)
        return rec

    # -- T5.4 neighbour feedback --------------------------------------------

    def received_feedback(self, device: int) -> float:
        """Aggregate of the ratings this device has received recently.

        Returns 0.5 when the device has received no ratings yet, so an
        untested device is neither rewarded nor punished. Use
        :meth:`has_feedback` to tell "no ratings" apart from a genuine 0.5.
        """
        bucket = self._received.get(int(device))
        if not bucket:
            return 0.5
        return float(sum(r.rating for r in bucket) / len(bucket))

    def has_feedback(self, device: int) -> bool:
        """True when this device has received at least one rating."""
        return bool(self._received.get(int(device)))

    def feedback_vector(self) -> List[float]:
        return [self.received_feedback(i) for i in range(self.num_devices)]

    # -- compatibility -------------------------------------------------------

    def frequency_matrix(self):
        """Symmetric interaction-count matrix, for legacy readers."""
        import numpy as np

        mat = np.zeros((self.num_devices, self.num_devices), dtype=float)
        for (a, b), n in self._freq.items():
            if 0 <= a < self.num_devices and 0 <= b < self.num_devices:
                mat[a, b] = n
        return mat

    def summary(self) -> Dict[str, Any]:
        """Aggregate counters for logging and the provenance manifest."""
        successes = sum(1 for r in self.interactions if r.success)
        total = len(self.interactions)
        return {
            "interactions": total,
            "successes": successes,
            "success_rate": (successes / total) if total else None,
            "ratings": len(self.ratings),
            "devices_with_feedback": sum(
                1 for i in range(self.num_devices) if self._received.get(i)
            ),
        }