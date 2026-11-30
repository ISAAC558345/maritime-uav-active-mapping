# Sensing and communication phases

`maritime_uav.sensing` computes radar geometry and the airtime of a fixed-rate transfer. `PhasedMissionEnv` owns the clock, the inventory, and the decision of which link to read.

One decision step uses the phase order `move`, then `sense`, then `communicate`. Radar refreshes buoy geometry, the airborne sensor refreshes wind, and a received pilot refreshes the buoy-to-UAV link named by the action. Payload bytes travel from a buoy to the collecting UAV cache and then to the shore base. UAV-to-UAV payload relay is disabled. Environmental observations are returned on the step and are not yet fused into the shared posterior.

The communication channel is the state at the physics substep that contains the subslot start. A near pilot request is a configured control trigger. The buoy reply uses the existing buoy-to-UAV propagation model.
