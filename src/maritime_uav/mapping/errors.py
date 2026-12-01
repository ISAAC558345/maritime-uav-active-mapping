"""Errors raised by the shared probabilistic map."""


class MapUpdateError(ValueError):
    """An observation or clock request cannot be applied to this posterior."""
