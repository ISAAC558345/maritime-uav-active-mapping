"""Error hierarchy for configuration, physical models, and event-driven execution."""

from __future__ import annotations


class MaritimeError(Exception):
    """Base error for the maritime UAV package."""


class ConfigError(MaritimeError):
    """Raised when a scenario, physical, or learning configuration is invalid."""


class PhysicalStateError(MaritimeError):
    """Raised when a physical calculation or world invariant is violated."""


class MissionStateError(MaritimeError):
    """Raised when an event-driven mission state invariant is violated."""


class InvalidActionError(MaritimeError):
    """Raised when a chosen joint candidate or action is illegal."""
