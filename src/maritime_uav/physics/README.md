# Physics Package

Continuous-coordinate physical models shared by the event-driven mission simulator:

- `world.py`: `ContinuousPhysicalWorld` with decoupled physical support lattice, straight-line continuous waypoint propulsion integration, directed link evaluation, and exact `clone()`.
- `propulsion.py`: Relative airspeed and steady rotor power.
- `wind.py`: Squared-exponential spatial correlation, OU evolution, and continuous planar wind interpolation.
- `buoys.py`: Bounded OU buoy displacement around known anchors.
- `links.py`: ITU-R P.525 free-space path loss, thermal noise, quadratic off-boresight loss, and slow residual fields.
- `random.py`: Deterministic named and stable-key RNG streams for counterfactual branch pairing.
- `timing.py` & `constants.py`: Substep splitting and physical constants.
