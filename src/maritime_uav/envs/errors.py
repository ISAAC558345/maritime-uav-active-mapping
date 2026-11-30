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
