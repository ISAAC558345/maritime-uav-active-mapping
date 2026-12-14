"""Bounded buoy motion around a known anchor with event-partition-invariant OU path."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from maritime_uav.core.errors import PhysicalStateError
from maritime_uav.physics.wind import AbsoluteOUPath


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
    """True buoy identity, anchor, and absolute-time OU latent state."""

    buoy_id: str
    anchor_x_m: float
    anchor_y_m: float
    antenna_height_m: float
    radius_m: float
    sigma_m: float
    tau_s: float
    time_s: float
    latent_m: np.ndarray
    path: AbsoluteOUPath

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
        grid_dt_s: float = 0.5,
    ) -> BuoyTruth:
        init_arr = None if initial_latent_m is None else np.array(initial_latent_m, dtype=float)
        path = AbsoluteOUPath.create(
            seed=seed,
            stream_name=f"buoy.{buoy_id}",
            dim=2,
            sigma=sigma_m,
            tau_s=tau_s,
            factor=None,
            grid_dt_s=grid_dt_s,
            initial_value=init_arr,
        )
        return cls(
            buoy_id=buoy_id,
            anchor_x_m=anchor_x_m,
            anchor_y_m=anchor_y_m,
            antenna_height_m=antenna_height_m,
            radius_m=radius_m,
            sigma_m=sigma_m,
            tau_s=tau_s,
            time_s=0.0,
            latent_m=path.at_time(0.0),
            path=path,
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
            time_s=self.time_s,
            latent_m=self.latent_m.copy(),
            path=self.path.clone(),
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

    def set_time(self, time_s: float) -> None:
        self.time_s = float(time_s)
        self.latent_m = self.path.at_time(self.time_s)

    def advance(self, dt_s: float) -> None:
        if dt_s < -1e-12:
            raise PhysicalStateError(f"dt_s cannot be negative: {dt_s}")
        if dt_s <= 1e-12:
            return
        self.set_time(self.time_s + dt_s)
