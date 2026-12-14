# Physical Model

This document specifies the continuous physical models implemented in `src/maritime_uav/physics/` and `src/maritime_uav/sensing/` for the current centralized event-driven environment (`EventDrivenMissionEnv`, configured via YAML such as `configs/scenarios/two_round_default.yaml`).

> **Historical note**: Pre-refactor experiments `E01`–`E08` under `docs/experiments/results/` used the same underlying propulsion, buoy, wind, and ITU-R P.525 radio formulas on an earlier fixed-frame (16 s) four-neighbor grid simulator. That legacy grid-stepping runner has been retired from the active codebase; its archived outputs remain preserved verbatim and verifiable via `scripts/verify_historical_results.py`.

## Coordinates, Continuous Flight, and Clock

- Local metre frame: `x_m` increases east, `y_m` increases north, `z_m` increases up. Continuous waypoints are represented by `Point2D(x_m, y_m)` at fixed flight altitude `altitude_m`.
- Shore map storage grids (`GridCoord`, `cell_size_m = map_cell_size_m`) are strictly decoupled from continuous flight paths and from the fixed physical support lattice (`physics_support_step_m`). Changing `map_cell_size_m` changes only how shore posteriors are binned and never changes flight distance, travel time, propulsion energy, or physical exogenous fields.
- Straight-line flight between waypoints `p0` and `p1` has length `d = hypot(dx, dy)` and duration `T_fly = d / ground_speed_mps`. Intermediate events (such as order releases or summary arrivals) preserve exact linear flight progress and incremental energy accounting.

## Event-Partition-Invariant Exogenous Processes (`AbsoluteOUPath`)

Wind components, moored buoy latent displacements, and slow link residual fields all use `AbsoluteOUPath`:

- Stationary spatial correlation follows the squared-exponential kernel `K[i, j] = exp(-d(i, j)^2 / (2 * length_m^2))` (Rasmussen & Williams, Eq. 4.9).
- Discrete lattice knots at absolute times `t_k = k * grid_dt_s` obey the exact linear OU recursion (Särkkä & Solin):
  ```text
  a = exp(-grid_dt_s / tau_s)
  X(t_k) = a * X(t_{k-1}) + sqrt(1 - a^2) * sigma * F * z_k
  ```
  where `z_k ~ N(0, I)` is drawn from stable-key stream `(seed, stream_name, "knot", k)` and `F @ F.T = K`.
- Between knots `t in (t_k, t_{k+1})`, exact continuous OU conditional-mean interpolation is used:
  ```text
  X(t) = [sinh((t_{k+1} - t) / tau_s) * X(t_k) + sinh((t - t_k) / tau_s) * X(t_{k+1})] / sinh(grid_dt_s / tau_s)
  ```
- Consequence: advancing a world by `2.0 s` once or `1.0 s + 1.0 s` (or inserting arbitrary unrelated events) yields bit-identical wind, buoy, and link residual values at every absolute timestamp while preserving distinct spatial observations across locations.

## Moored Buoys

Each buoy has a known anchor `(anchor_x_m, anchor_y_m)`, antenna height, and an independent planar zero-mean OU latent displacement `u(t)`. The true horizontal offset is radially bounded inside `radius_m`:

```text
offset = (0, 0)                                     if radius_m == 0
offset = radius_m * u / sqrt(radius_m^2 + ||u||^2)  otherwise
true_xy = anchor_xy + offset
```

## Rotor Propulsion Power

Relative air velocity is `v_air = v_ground - v_wind(x, y, t)` with horizontal norm `V = ||v_air||`. Steady rotor power follows Zeng, Xu, and Zhang (2019), Eq. (6) and Eq. (61):

```text
P(V) = P0 * (1 + 3 * V^2 / U_tip^2)
     + Pi * sqrt(1 / (sqrt(1 + x^2) + x)),   x = V^2 / (2 * v0^2)
     + 0.5 * d0 * rho * s * A * V^3
```

where `P0 = (delta / 8) * rho * s * A * U_tip^3`, `v0 = sqrt(W / (2 * rho * A))`, and `Pi = (1 + k) * W * v0`. Leg energy is integrated over bounded substeps (`max_physics_dt_s`) sampling the absolute-time wind path at each substep midpoint. Normal flight feasibility is enforced through battery capacity, cache capacity, communication range, leg commitment, and absolute deadlines; no crash/risk-budget model is included.

## Directed Radio Links and Phased Transfers

Two directed link classes are modeled (`buoy_to_uav` and `uav_to_shore`):

```text
FSPL_dB   = 20 * log10(4 * pi * d_m * f_Hz / c)
P_rx_dBm  = P_tx + G_tx + G_rx - FSPL_dB - A_tx - A_rx - other_loss_db + residual_db
noise_dBm = 10 * log10(k_B * T_ref * B / 1e-3) + noise_figure_db
snr_dB    = P_rx_dBm - noise_dBm
```

with `c = 299792458 m/s`, `k_B = 1.380649e-23 J/K`, and directional off-boresight attenuation `A(theta) = min(A_max, 3 * (theta / beta)^2)`. On-board buoy beam pointing uses only public on-board available radar observations (`align_buoy_from_public_radars`) and never reads true buoy positions.

All sensing and communication sub-events (`RADAR_SAMPLE`, `COLLECT_COMPLETE`, `PILOT_COMPLETE`, `PACKET_UPLOAD_COMPLETE`) settle at their own exact physical timestamps using the physical channel at that instant, with fixed-rate airtime `size_bits / effective_bit_rate_bps`.
