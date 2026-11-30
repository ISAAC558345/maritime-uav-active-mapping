# Sensing and communication phases

This directory will turn radar, airborne wind sensing, and communication pilots or feedback into `Observation` records. It is not an importable package until an implementation adds `__init__.py`.

One decision step uses the phase order `move`, then `sense`, then `communicate`. Radar refreshes buoy geometry, the airborne sensor refreshes wind, and a pilot or feedback refreshes the designated link named by the action. Payload bytes still travel from buoy to the collecting UAV cache and then to the shore base. UAV-to-UAV payload relay is disabled. Environmental observations are shared by the scheduler and deduplicated by `observation_id`.

No sensor model is implemented in this scaffold.
