"""Centralized event-driven active mapping and recurrent PPO for maritime UAV delivery.

Implements continuous-waypoint multi-UAV flight, two-round event-driven missions,
shore probabilistic map posterior updates, legal joint candidate screening,
centralized recurrent PPO, and training-only counterfactual observation-value
auxiliary supervision.
"""

__version__ = "0.1.0"
STATUS = "event_driven_recurrent_ppo"
