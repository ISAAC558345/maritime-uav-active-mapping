"""Errors raised by the live grid environment."""


class MotionConfigError(ValueError):
    """A motion scenario file or object is not usable for step 1."""


class IllegalActionError(Exception):
    """The joint action is rejected and the live state is left unchanged."""

    def __init__(self, reasons: tuple[str, ...]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))


class EpisodeClosedError(Exception):
    """``reset`` is required before another motion step can be applied."""


class PhysicalConfigError(ValueError):
    """A physical scenario is missing a parameter or gives it an invalid value."""


class PhysicalEnvelopeError(Exception):
    """A trial step exceeded the configured airspeed and was not committed."""

    def __init__(self, events: tuple[object, ...]) -> None:
        self.code = "OUT_OF_FLIGHT_ENVELOPE"
        self.events = events
        super().__init__(
            "; ".join(
                "OUT_OF_FLIGHT_ENVELOPE:"
                f"{event.uav_id}:{event.phase}:{event.time_s}:{event.airspeed_mps}"
                for event in events
            )
        )


class PhysicalStateError(Exception):
    """The propagation model refuses the current geometry or numeric state."""
