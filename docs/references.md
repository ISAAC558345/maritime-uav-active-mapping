# References

This document records the public literature sources for the active physical models, learning algorithms, and third-party dependencies used in the current codebase, plus clearly labeled historical notes for retired first-edition design references. No external algorithm source code has been vendored into this repository.

## 1. Active Method References (Manuscript Sections 1–5)

- **PPO**: J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347 (2017), Section 3. Basis for the centralized recurrent PPO objective (`src/maritime_uav/learning/ppo.py`).
- **Active Measuring**: M. Krale, T. D. Simão, and N. Jansen, "Act-Then-Measure: Reinforcement Learning for Partially Observable Environments with Active Measuring," ICAPS (2023), `https://ojs.aaai.org/index.php/ICAPS/article/view/27197`.
- **Counterfactual Multi-UAV Mapping Credit Assignment**: J. Westheider, J. Rückin, and M. Popović, "Multi-UAV Adaptive Path Planning Using Deep Reinforcement Learning," IEEE/RSJ IROS (2023), `https://ieeexplore.ieee.org/document/10342516`.
- **Maritime UAV Data Collection Context**:
  - B. Li et al., "Queue-Aware Graph Reinforcement Learning for UAV-ISAC-Assisted Maritime Data Collection," arXiv:2607.00324 (2026). Cited for phased maritime UAV operation discussion; this repository keeps its own shore-centralized event-driven architecture and first-on-time weighted delivery objective.
  - B. Li, J. Liu, J. Mu, P. Xiao, and S. Chen, "UAV-Enabled Integrated Sensing and Communication in Maritime Emergency Networks," IEEE Internet of Things Journal, vol. 12, no. 24 (2025), DOI `10.1109/JIOT.2025.3619130`.

## 2. Physical Model Formula Sources

- **Spatial Correlation Kernel**: C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press (2006), Eq. 4.9.
- **Exact OU Discretization**: S. Särkkä and A. Solin, *Applied Stochastic Differential Equations*, Cambridge University Press (2019).
- **Rotary-Wing Propulsion Power**: Y. Zeng, J. Xu, and R. Zhang, "Energy Minimization for Wireless Communication With Rotary-Wing UAV," IEEE Trans. Wireless Commun., vol. 18, no. 4, pp. 2329–2345 (2019), DOI `10.1109/TWC.2019.2902559` (Eq. 6, Eq. 61, Table I).
- **Relative Airspeed in Wind**: X. Dai, B. Duo, X. Yuan, and M. Di Renzo, "Energy-Efficient UAV Communications in the Presence of Wind: 3D Modeling and Trajectory Design," IEEE Trans. Wireless Commun. (2023), DOI `10.1109/TWC.2023.3292290` (used strictly for the horizontal relative airspeed substitution `v_air = v_ground - v_wind`).
- **Free-Space Path Loss**: ITU-R Recommendation P.525-5, "Calculation of free-space attenuation," Section 2.3, Eq. (5).

## 3. Third-Party Runtime & Development Dependencies

No third-party algorithm files are vendored. The package declares only standard Python dependencies in `pyproject.toml`:

- `numpy>=1.26` (BSD-3-Clause)
- `PyYAML>=6.0` (MIT)
- `torch>=2.2` (`learning` extra, BSD-3-Clause)
- `pytest>=8.0` (`dev` extra, MIT)

## 4. Historical Note (Retired First-Edition References)

Earlier exploratory branches (`feature/step-01` through `feature/step-08`, preserved read-only for audit) consulted `marlbenchmark/on-policy` (MAPPO, arXiv:2103.01955), `acbull/pyHGT` (HGT, arXiv:2003.01332), and `JuliaPOMDP/POMCPOW.jl` (POMCPOW, arXiv:1709.06196). All HGT, proposal-only PPO, POMCPOW tree search, and grid-stepping implementations have been permanently removed from `main` and `validation/experiments`.
