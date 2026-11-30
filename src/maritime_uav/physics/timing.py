"""Phase durations and equal substeps."""

from __future__ import annotations

import math

from maritime_uav.envs.errors import PhysicalStateError


def substep_durations(duration_s: float, max_dt_s: float) -> tuple[float, ...]:
    """Split a positive phase into equal steps of at most ``max_dt_s``.

    A zero duration produces no substep. The pieces sum to ``duration_s``.
    """

    if duration_s == 0.0:
        return ()
    if not math.isfinite(duration_s) or duration_s < 0.0:
        raise PhysicalStateError("phase duration must be finite and non-negative")
    if not math.isfinite(max_dt_s) or max_dt_s <= 0.0:
        raise PhysicalStateError("max physics dt must be positive")
    count = math.ceil(duration_s / max_dt_s)
    dt_s = duration_s / count
    return tuple(dt_s for _ in range(count))
