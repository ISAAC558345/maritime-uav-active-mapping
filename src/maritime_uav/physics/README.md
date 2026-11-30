# Physics

This directory will hold the explicit motion and energy models used by the live environment and by the generative world model. It is not an importable package until an implementation adds `__init__.py`.

Version 1 keeps altitude, ground speed, waveform, scan pattern, and transmit power fixed. The numeric values are unset in `configs/base.yaml`. Future code accounts for time and device energy when a vehicle detours, hovers to sense, or requests a short pilot. It does not add satellite links, a high-altitude platform, wireless charging, or three-dimensional trajectories.

No power or noise number is implied by this scaffold.
