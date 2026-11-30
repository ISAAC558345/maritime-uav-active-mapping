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


def sense_substep_durations(
    duration_s: float,
    max_dt_s: float,
    sample_offset_s: float,
) -> tuple[float, ...]:
    """Equal sense substeps, with the configured sample instant as a knot.

    The knots depend on the phase duration, the physics step cap, and
    ``sample_offset_s``. They do not depend on which sensor an action requests.
    An offset of zero stays on the existing grid. An offset at the window end
    is already the final knot.
    """

    pieces = substep_durations(duration_s, max_dt_s)
    if (
        not pieces
        or not math.isfinite(sample_offset_s)
        or sample_offset_s <= 0.0
        or sample_offset_s > duration_s
    ):
        return pieces
    knots = [0.0]
    cursor = 0.0
    for piece in pieces:
        cursor += piece
        knots.append(cursor)
    if not any(abs(sample_offset_s - knot) <= 1e-9 for knot in knots):
        knots.append(sample_offset_s)
        knots.sort()
    return tuple(right - left for left, right in zip(knots, knots[1:]))
