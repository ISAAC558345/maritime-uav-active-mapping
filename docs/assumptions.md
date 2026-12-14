# Modeling Assumptions

## Retained Physical & Operational Assumptions

1. **Normal flight operation**: No crash model, mission-risk probability limit, or survivor-conditional risk budget is modeled. Feasibility is enforced via battery/energy, cache capacity, communication range, leg commitment, and absolute packet deadlines.
2. **Continuous waypoint motion decoupled from map storage**: UAVs fly straight continuous segments between `Point2D` waypoints at configured ground speed with bounded physics substeps for rotor propulsion integration. Changing `map_cell_size_m` affects only shore belief storage bins, never physical leg length, travel duration, or propulsion energy.
3. **Phased sensing and fixed-rate direct shore upload**: Each service/probe stop performs local radar sensing (used for on-board beam boresight alignment together with any on-time forwarded shared radar), fixed-duration pilot probing, and fixed-bit-rate collection/shore upload under the configured SNR threshold. No adaptive MCS or waveform design is introduced.
4. **Strict shore information permissions & three-state summaries**:
   - Shore receives only released work orders, public demand cues, vehicle telemetry, and arrived summaries.
   - Missing/failed pilots are recorded explicitly as `CONFIRMED_NO_PILOT` (never fabricated as `0 dB`). Unarrived summaries are tracked as pending (`UNAVAILABLE_OR_UNCONFIRMED`).
   - Late summaries never rewrite already locked flight legs, though they may still update the shore map for subsequent rounds.
   - Late downlink commands cause onboard execution of the preloaded/last-acknowledged fallback without rewriting the policy's recorded sampled action.
5. **Two-round continuous horizon & sole objective**:
   - New round work orders append packets at `release_time_s` without resetting the clock, physical world, belief map, UAV caches, absolute deadlines, locked legs, or in-flight messages.
   - Team reward is strictly undiscounted (`gamma = 1.0`) sum of `importance * size_bits` for packets completing first shore arrival at `T_p <= D_p` (inclusive). No auxiliary rewards are added for map refreshes, caching, SNR gains, or reassignments.
6. **Historical frame-based vs. current event-driven distinction**:
   - Archived experiments `E01`–`E08` under `docs/experiments/results/` were executed under the historical fixed-frame (16 s step) protocol. Their raw data, reports, and statistics are preserved verbatim as empirical motivation and regression references, clearly separated from the current continuous event-driven environment.
