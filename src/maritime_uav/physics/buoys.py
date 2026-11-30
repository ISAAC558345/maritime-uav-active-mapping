"""Bounded buoy motion around a known anchor.

The latent displacement is a planar Ornstein–Uhlenbeck process. The reported
offset is that latent vector after a radial compression, so it stays inside
the configured radius. This is an interface-validation model, not a mooring
or wave-current model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maritime_uav.physics.random import clone_generator, named_generator
from maritime_uav.physics.wind import ou_transition


def compress_offset(
    latent_m: tuple[float, float],
    radius_m: float,
) -> tuple[float, float]:
    """Compress a latent displacement into the disk of radius ``radius_m``."""

    if radius_m == 0.0:
        return (0.0, 0.0)
    east, north = latent_m
    scale = radius_m / math.sqrt(radius_m * radius_m + east * east + north * north)
    return (scale * east, scale * north)


@dataclass
class BuoyTruth:
    """True buoy identity, anchor, latent state, and continuous position."""

    buoy_id: str
    anchor_x_m: float
    anchor_y_m: float
    antenna_height_m: float
    radius_m: float
    sigma_m: float
    tau_s: float
    latent_m: np.ndarray
    generator: np.random.Generator

    @classmethod
    def create(
        cls,
        *,
        buoy_id: str,
        anchor_x_m: float,
        anchor_y_m: float,
        antenna_height_m: float,
        radius_m: float,
        sigma_m: float,
        tau_s: float,
        seed: int,
        initial_latent_m: tuple[float, float] | None = None,
    ) -> BuoyTruth:
        generator = named_generator(seed, f"buoy.{buoy_id}")
        if initial_latent_m is not None:
            latent = np.array(initial_latent_m, dtype=float)
        elif sigma_m == 0.0:
            latent = np.zeros(2, dtype=float)
        else:
            latent = generator.normal(loc=0.0, scale=sigma_m, size=2)
        return cls(
            buoy_id=buoy_id,
            anchor_x_m=anchor_x_m,
            anchor_y_m=anchor_y_m,
            antenna_height_m=antenna_height_m,
            radius_m=radius_m,
            sigma_m=sigma_m,
            tau_s=tau_s,
            latent_m=latent,
            generator=generator,
        )

    def clone(self) -> BuoyTruth:
        return BuoyTruth(
            buoy_id=self.buoy_id,
            anchor_x_m=self.anchor_x_m,
            anchor_y_m=self.anchor_y_m,
            antenna_height_m=self.antenna_height_m,
            radius_m=self.radius_m,
            sigma_m=self.sigma_m,
            tau_s=self.tau_s,
            latent_m=self.latent_m.copy(),
            generator=clone_generator(self.generator),
        )

    def offset_m(self) -> tuple[float, float]:
        return compress_offset((float(self.latent_m[0]), float(self.latent_m[1])), self.radius_m)

    def position_m(self) -> tuple[float, float, float]:
        east, north = self.offset_m()
        return (
            self.anchor_x_m + east,
            self.anchor_y_m + north,
            self.antenna_height_m,
        )

    def advance(self, dt_s: float) -> None:
        if self.sigma_m == 0.0 or dt_s == 0.0:
            return
        epsilon = self.generator.normal(loc=0.0, scale=self.sigma_m, size=2)
        self.latent_m = ou_transition(self.latent_m, dt_s, self.tau_s, self.sigma_m, epsilon)
