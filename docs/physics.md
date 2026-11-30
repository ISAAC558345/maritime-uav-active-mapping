# Physical model

This file records the step-2 simulator. It is an acceptance model for the interfaces in this repository. It does not select an aircraft, a sea state, or a measured maritime channel.

`GridMaritimeEnv` remains the pure motion mode. `PhysicalMaritimeEnv` and `load_physical_scenario` are the physical mode. Both use the same coordinate checks, route checks, and joint-action rules. Callers can read `env.mode` (`grid_motion` or `physical`) and the scenario file's `mode` field.

`configs/base.yaml` still leaves the undetermined research parameters null. Executable numbers live only in a physical scenario such as `configs/scenarios/physical_debug.yaml`.

## Coordinates and clock

The local frame matches `GridCoord`: column increases east and row increases south. `(x0, y0)` is the outer northwest corner of cell `(0, 0)`.

```text
x_m = x0 + (col + 0.5) * cell_size_m
y_m = y0 - (row + 0.5) * cell_size_m
z_uav_m = altitude_m
```

A cell owns `x` in `[x0 + col L, x0 + (col + 1) L)` and `y` in `(y0 - (row + 1) L, y0 - row L]`. `cell_of_xy` uses that half-open rule and returns no cell for a point outside the grid. A buoy keeps its id and continuous position when it crosses a cell.

The shore antenna is at the shore cell centre with the configured antenna height. Buoy anchors and true positions use the same metre frame. The move duration is only `T_m = L / v_g`. It is not a second configured duration.

`PHASE_ORDER` is `move`, then `sense`, then `communicate`. One accepted joint action adds one decision step. `DecisionView.time_s` is seconds since reset in physical mode and `None` in grid-motion mode.

- A moving vehicle travels in a straight line at the fixed ground speed between cell centres. `STAY` keeps the horizontal position and has ground velocity zero. Both still occupy the move phase for `T_m`.
- Sense and communicate reserve `T_s` and `T_c` at the arrival cell centre. A zero duration contributes zero time and zero propulsion energy.
- Each positive phase is split into `ceil(T / max_physics_dt_s)` equal substeps. Both vehicles use the wind at the segment start. A moving vehicle interpolates the two cell-centre winds at the segment midpoint. Stay and the later phases use the arrival cell centre. The shared environment then advances once by that substep.
- Link diagnostics are taken at `t_start + T_m + T_s`, including when `T_c` is zero. Reading them does not advance the clock. A committed step ends at `T_m + T_s + T_c`.

Physical mode reserves the sense and communicate intervals. It does not generate observations, send pilots, collect packets, or deliver bits. `PhasedMissionEnv` performs those operations and still uses this clock, propulsion, and propagation model.

The phase order, the single shore base, and the delivery objective follow this repository's specification. Li et al., IEEE Internet of Things Journal, vol. 12, no. 24, 2025, and Li et al., arXiv:2607.00324v2, section II, are cited only as public discussions of phased maritime UAV operation. This model does not adopt the journal paper's fronthaul design or the preprint's high-altitude-platform architecture.

## Wind

Each horizontal component is a zero-mean latent field on the cell centres plus the configured constant mean. The spatial correlation is the squared exponential

```text
K[i, j] = exp(-distance_m(i, j)^2 / (2 * length_m^2))
```

using cell-centre distance. The time update is the exact discretization of a linear mean-reverting SDE:

```text
a = exp(-dt_s / tau_s)
X_next = a * X + sqrt(1 - a^2) * epsilon
epsilon ~ Normal(0, sigma_mps^2 * K)
```

East and north use independent innovations and the same `sigma_mps` and `tau_s`. The covariance factor is built once per reset. Cholesky is tried first. If it fails, a symmetric eigendecomposition is used. An eigenvalue below `-1e-8` raises `PhysicalStateError`. Smaller negative eigenvalues are clipped to zero. `sigma_mps = 0` and `dt_s = 0` leave the latent field unchanged and draw no innovation.

The field is horizontal, statistical, and uncalibrated. It is not a marine boundary-layer model. The squared-exponential form follows Rasmussen and Williams, *Gaussian Processes for Machine Learning*, equation 4.9. The linear-SDE discretization follows the treatment in Särkkä and Solin, *Applied Stochastic Differential Equations*.

## Buoys

Each buoy has a fixed id, a known anchor, and an independent latent displacement `u`. The latent process is a zero-mean planar OU process, initialized from its stationary distribution unless a test supplies `initial_latent_m`. The reported offset is

```text
offset = (0, 0)                         if radius_m = 0
offset = radius * u / sqrt(radius^2 + ||u||^2)   otherwise
true_xy = anchor_xy + offset
```

`sigma_m = 0` keeps the buoy at its initial latent value, which is the anchor when no initial latent is supplied. The offset norm is strictly inside the radius for a finite latent vector. Antenna height is the scenario constant. No velocity is reported. This radial rule is only an interface check. Mooring and wave-current coupling are later research.

## Propulsion

The fixed quantity is the inter-cell ground speed. Air velocity is `v_ground - wind`, and `V` is its horizontal norm. A stay still has `V = ||wind||`.

Power uses the steady rotor expression of Zeng, Xu, and Zhang, equation (6), with that relative airspeed as `V`:

```text
P(V) = P0 (1 + 3 V^2 / U_tip^2)
     + Pi * sqrt(sqrt(1 + V^4 / (4 v0^4)) - V^2 / (2 v0^2))
     + 0.5 * d0 * rho * s * A * V^3
```

`P(0) = P0 + Pi`. The induced square root is evaluated as `sqrt(1 / (sqrt(1 + x^2) + x))` with `x = V^2 / (2 v0^2)`. Substep energy is `P(V) * dt_s` joules. Stay energy is charged to the move phase. The ledger stores move, sense, communicate, step total, and cumulative joules. `UAVState.battery` remains the opaque placeholder.

The physical-debug rotor source is `zeng_table_i_rounded_area`. Table I inputs are stored in the scenario. `P0`, `Pi`, and `v0` are derived and are not read from the file:

```text
P0 = (delta / 8) * rho * s * A * U_tip^3
v0 = sqrt(W / (2 rho A))
Pi = (1 + k) * W * v0
```

This follows equation (61) and the hover definition of `v0` in the same table. With the rounded `A = 0.79`, the derived values are about `580.65 W`, `790.67 W`, and `7.188 m/s`. Table I also prints `v0 = 7.2`; that rounded display is not used. These numbers are a literature example. No aircraft has been selected. The `20 m/s` airspeed cap in the debug scenario is a separate acceptance limit, not the paper's speed bound.

Wind enters by replacing `V` with the relative airspeed. That is narrower than the three-dimensional force model in Dai, Duo, Yuan, and Di Renzo. Altitude is fixed, the rotor state is quasi-steady, and acceleration transients are omitted.

## Envelope

On every positive substep the unclipped `V` is compared with `max_airspeed_mps`. `V <= max_airspeed_mps` passes. A larger value raises `PhysicalEnvelopeError` with code `OUT_OF_FLIGHT_ENVELOPE`. Each event names the vehicle, phase, segment-start time, and airspeed.

Geometry is checked first. The physical trial then runs on a copy. An envelope failure or a `PhysicalStateError` does not commit positions, trace, decision step, clock, joules, or random state. `check_action` stays geometric: the envelope result is runner feedback, not a planner mask. Type errors, illegal geometry, envelope failure, and refused numeric geometry are different exception types.

The check samples the substep midpoint wind, not a continuous gust, attitude, or return trajectory. Single-vehicle dropout, step-level transmission settlement, and survivor continuation are steps 3 and 8.

## Links

Two directed classes are evaluated at the communication-window start: buoy to UAV, and UAV to shore. A diagnostic names the direction, transmitter, receiver, UAV cell, and time. The shore endpoint is `shore_base`. It does not use a fictional buoy id.

```text
FSPL_dB = 20 log10(4 pi d_m f_Hz / c)
P_rx_dBm = P_tx + G_tx + G_rx - FSPL - A_tx - A_rx - other_loss + residual
noise_dBm = 10 log10(k_B T_ref B / 1e-3) + noise_figure
snr_dB = P_rx - noise
```

`c = 299792458 m/s` and `k_B = 1.380649e-23 J/K` are code constants in `physics/constants.py`, not scenario knobs. Distance uses the three-dimensional positions. Zero distance, a zero pointing vector, or a distance outside the configured model interval raises `PhysicalStateError`.

The UAV antenna uses `A(theta) = min(A_max, 3 (theta / beta)^2)`. `theta` is the angle between the boresight and the true line of sight. The debug boresight points at the known buoy anchor or the known shore position. It does not point at the hidden buoy position. The other end is isotropic in this baseline, so its pattern loss is zero. At `theta = beta`, with `A_max >= 3 dB`, one directional end contributes `3 dB`.

Residuals are in dB and are keyed by direction, remote object, and UAV cell. Each object has its own OU field. Neighbouring cells of one object use that link class's spatial length. A zero residual standard deviation stays at zero and is the setting used to check the free-space formula. A query reads the residual at the current clock.

The result is a timestamped distance, received power, and SNR. Packet success, payload duration, and deliverable bits are step 3. Sea reflection, blockage, interference, and packet error rate are not in this formula. The free-space expression is ITU-R P.525-5, section 2.3, equation (5), used here inside an explicitly bounded distance interval.

## Random streams and visibility

`reset(seed=...)` validates the seed and builds the replacement world before it replaces the committed grid, clock, joules, or streams. A rejected seed leaves that snapshot and the following random draws unchanged. `seed=None` uses the scenario seed. A boolean or a non-integer is a `TypeError`. Non-negative integers keep the previous stream. A negative integer uses the unsigned value of its low 64 bits, so `-1` is entropy `2**64 - 1`. Wind east, wind north, each buoy, and each residual field have generators derived from that entropy and a stable UTF-8 name through `numpy.random.SeedSequence`. List order and Python's randomized `hash()` are not used. Adding or reordering a buoy does not change another entity's stream.

Airspeed, rotor power, `power * dt`, each phase sum, and the cumulative joule ledger must be finite before a step commits cells, the clock, the trace, or the random state. Overflow and non-finite results are `PhysicalStateError`. A finite airspeed above the configured cap is still `PhysicalEnvelopeError` and does not commit. The mission-risk value in a scenario file must be a finite real number before it is compared with the confirmed `0.01` limit. The survivor threshold still defaults to null.

The decision view reports vehicle cells, the public clock, empty wind, buoy, and link posteriors, an empty observation batch, and reward `0`. Mission risk stays `not_assessed`. The survivor threshold is `not_configured` when unset. A configured survivor threshold is stored and still marked `not_assessed`, because failure probability is not estimated. The `0.01` mission limit is the confirmed configuration value only. Debug snapshots and propulsion or link reports are copies for the runner and tests. They are not fields of `DecisionView`.

## Debug parameters

`physical_debug.yaml` uses a 100 m cell, a 10 m/s ground speed, a 50 m altitude, 2 s sense, 3 s communicate, and a 1 s maximum substep. The refresh route `1 → 4 → 5 → 6 → 2` remains legal. Rotor inputs are the Table I set above. The airspeed cap is 20 m/s. Wind fluctuation is 0.5 m/s and buoy latent scale is 2 m inside a 5 m radius. Link carrier frequency is 2.4 GHz and bandwidth is 1 MHz. None of these values is a field calibration.

| Name | Unit | Debug value or rule | Source | Calibration |
| --- | --- | --- | --- | --- |
| `cell_size_m` | m | 100 | acceptance scenario | uncalibrated |
| `origin_x_m`, `origin_y_m` | m | 0, 0 | acceptance frame | uncalibrated |
| `altitude_m` | m | 50 | acceptance scenario | uncalibrated |
| `shore_antenna_height_m` | m | 15 | acceptance scenario | uncalibrated |
| `buoy_antenna_height_m` | m | 2 | acceptance scenario | uncalibrated |
| `ground_speed_mps` | m/s | 10 | fixed version-1 ground speed | uncalibrated |
| `sense_duration_s` | s | 2 | reserved phase; zero is allowed | uncalibrated |
| `communicate_duration_s` | s | 3 | reserved phase; zero is allowed | uncalibrated |
| move duration | s | `cell_size_m / ground_speed_mps` | derived, not stored | derived |
| `max_physics_dt_s` | s | 1 | substep cap | acceptance assumption |
| `max_airspeed_mps` | m/s | 20 | local envelope | acceptance assumption |
| wind mean east, north | m/s | 0, 0 | constant mean field | uncalibrated |
| `wind.sigma_mps` | m/s | 0.5 | fluctuation scale; zero is allowed | uncalibrated |
| `wind.length_m` | m | 200 | squared-exponential length | uncalibrated |
| `wind.tau_s` | s | 30 | OU time scale | uncalibrated |
| buoy `radius_m` | m | 5 | offset bound; zero is allowed | uncalibrated |
| buoy `sigma_m` | m | 2 | latent scale before compression | uncalibrated |
| buoy `tau_s` | s | 60 | latent OU time scale | uncalibrated |
| `weight_n` | N | 100 | Zeng et al. Table I | literature example |
| `profile_drag_coefficient` | 1 | 0.012 | Zeng et al. Table I | literature example |
| `induced_correction` | 1 | 0.1 | Zeng et al. Table I | literature example |
| `air_density_kgpm3` | kg/m³ | 1.225 | Zeng et al. Table I | literature example |
| `rotor_disk_area_m2` | m² | 0.79 | Table I rounded `pi R^2` | literature example |
| `solidity` | 1 | 0.05 | Zeng et al. Table I | literature example |
| `tip_speed_mps` | m/s | 200 | Zeng et al. Table I | literature example |
| `fuselage_drag_ratio` | 1 | 0.3 | Zeng et al. Table I | literature example |
| `P0`, `Pi`, `v0` | W, W, m/s | derived, about 580.65, 790.67, 7.188 | equation (61) and hover `v0` | derived from the table inputs |
| link frequency | Hz | 2.4e9 | acceptance radio fixture | uncalibrated |
| link bandwidth | Hz | 1e6 | acceptance noise fixture | uncalibrated |
| transmit power | dBm | 20 buoy link, 23 shore link | acceptance fixture | uncalibrated |
| antenna gains | dBi | per link class | acceptance fixture | uncalibrated |
| `temperature_k` | K | 290 | thermal-noise reference | acceptance fixture |
| `noise_figure_db` | dB | 5 | acceptance fixture | uncalibrated |
| `beta_rad` | rad | 0.5 | simulation pattern | acceptance assumption |
| `attenuation_max_db` | dB | 20 | simulation pattern cap | acceptance assumption |
| `other_loss_db` | dB | 0 | extra loss; zero is allowed | uncalibrated |
| residual sigma | dB | 0.25 | slow-fading scale; zero is allowed | uncalibrated |
| residual length, tau | m, s | 200, 30 | residual field scales | uncalibrated |
| link distance interval | m | 1 to 100000 | free-space model bound | acceptance assumption |
| mission risk limit | 1 | 0.01 | confirmed configuration | not assessed |
| survivor threshold | 1 | null in the debug file | optional explicit value | not configured, or not assessed when set |

Synthetic tests use a separate direct rotor, `P0 = 80 W` and `Pi = 100 W`, so the hand-checked power numbers do not depend on the literature example.
