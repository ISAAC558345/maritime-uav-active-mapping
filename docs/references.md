# References

This project does not yet have authors, a paper title, a DOI, or a public repository URL. The entries below are external projects and papers named by those projects. Reading them produced no copied source.

Access on 2026-11-30:

- Retrieved the MAPPO README from `https://raw.githubusercontent.com/marlbenchmark/on-policy/main/README.md`.
- Retrieved the HGT README from `https://raw.githubusercontent.com/acbull/pyHGT/master/README.md`.
- Retrieved the POMCPOW README from `https://raw.githubusercontent.com/JuliaPOMDP/POMCPOW.jl/master/README.md`.
- Repository file listings were not retrieved. Layout notes below come only from those README texts.

## 1. Engineering organization

[marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy) separates environment wrappers (`envs/`), algorithm code (`algorithms/`), rollout and update runners (`runner/`), and executable scripts (`scripts/` and `scripts/train/`). Its README places hyperparameters in `config.py` and keeps training commands outside the library. This repository follows that split: `envs`, algorithm modules, `runners`, `scripts`, and `configs` are separate. It does not adopt that repository's shared-policy default. The README's example installation uses Python 3.6.1, `torch==1.5.1+cu101`, and `torchvision==0.6.1+cu101`. Those pins are not used.

[acbull/pyHGT](https://github.com/acbull/pyHGT) separates the convolution layer (`conv.py`), the model wrapper (`model.py`), and the graph data interface (`data.py`, including `class Graph`). Training scripts are `train_*.py`. This repository keeps `BeliefState` and `GraphFeatures` apart in the same spirit: the posterior is data, and the encoder is a model. The README lists Pytorch 1.3.0, pytorch_geometric 1.3.2, and matching torch-cluster, torch-scatter, and torch-sparse pins. Those pins are not used. This scaffold does not import PyTorch or PyTorch Geometric.

[JuliaPOMDP/POMCPOW.jl](https://github.com/JuliaPOMDP/POMCPOW.jl) is Julia. Only its interface is a reference. The README requires a generative dynamics model and an explicit observation model, and it keeps solver options, action proposals, leaf-value estimates, and history recording outside the environment state. `GenerativeModel.step`, `GenerativeModel.log_likelihood`, `ProposalPolicy`, and `Planner` mirror that split. Solver fields documented there, including `tree_queries`, depth, progressive-widening constants, and time limits, stay `null` in `configs/planners/pomcpow.yaml` rather than copying the README defaults. No Julia source is ported.

## 2. Algorithm methods

These citations identify the methods. They are not claims that this repository reproduces their experiments.

- MAPPO is described by the on-policy README as "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", `https://arxiv.org/abs/2103.01955`. The authors printed in that README are Chao Yu, Akash Velu, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu.
- Heterogeneous Graph Transformer is described by the pyHGT README as the WWW 2020 paper, `https://arxiv.org/abs/2003.01332`, DOI `10.1145/3366423.3380027`. The authors printed in that README are Ziniu Hu, Yuxiao Dong, Kuansan Wang, and Yizhou Sun.
- POMCPOW is identified by the POMCPOW.jl README as `https://arxiv.org/abs/1709.06196`. The retrieved README does not include a BibTeX author list, so none is added here. The same README points to `https://github.com/zsunberg/ContinuousPOMDPTreeSearchExperiments.jl` for that paper's experiment code. This repository does not use that code.

The planned roles in this project are narrower than those repositories: HGT encodes relations, PPO proposes candidates, and POMCPOW-style search commits the action. GP–Kalman and EKF map filters are part of this project's own design and are not taken from those three repositories.

## 3. Third-party code and licenses

本轮未复制第三方算法源码。

No algorithm file was vendored. The physical model calls NumPy and PyYAML rather than copying their source. The installed metadata on the verification machine reported:

- NumPy 2.5.5, license expression `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0`.
- PyYAML 6.0.4, license `MIT`.
- pytest 9.2.0, license `MIT`, development extra only.

PyTorch was not installed. If a later change vendors code or copies a parameter file, the license, version, and URL must be recorded in this section before the change is published.

## 4. Formulas used by the physical model

These entries name the public sources of formulas and numerical examples. They are not a claim that this repository reproduces those papers' experiments, platforms, or parameter fits. Details of what was implemented are in `docs/physics.md`.

- Carl Edward Rasmussen and Christopher K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006. The squared-exponential covariance follows equation 4.9. The book text is available from the authors at `https://gaussianprocess.org/gpml/`.
- Simo Särkkä and Arno Solin, *Applied Stochastic Differential Equations*, Cambridge University Press, 2019. The wind and residual updates use the exact discretization of a linear mean-reverting SDE, the Ornstein–Uhlenbeck transition.
- Yong Zeng, Jie Xu, and Rui Zhang, "Energy Minimization for Wireless Communication With Rotary-Wing UAV," IEEE Transactions on Wireless Communications, vol. 18, no. 4, pp. 2329–2345, April 2019, DOI `10.1109/TWC.2019.2902559`. Equation (6) is the rotor power. Equation (61) and Table I supply the hover derivation and the literature example inputs. The public preprint consulted for those equation numbers is `https://arxiv.org/abs/1804.02238`.
- Xinhong Dai, Bin Duo, Xiaojun Yuan, and Marco Di Renzo, "Energy-Efficient UAV Communications in the Presence of Wind: 3D Modeling and Trajectory Design," IEEE Transactions on Wireless Communications, 2023, DOI `10.1109/TWC.2023.3292290`, preprint `https://arxiv.org/abs/2304.06909`. This repository uses only the modelling choice that wind changes relative airspeed. It does not implement that paper's three-dimensional force analysis.
- ITU-R P.525-5, "Calculation of free-space attenuation," section 2.3, equation (5), for the free-space loss. The implementation bounds the distance and does not add sea reflection.
- Bohan Li, Jiahao Liu, Junsheng Mu, Pei Xiao, and Sheng Chen, "UAV-Enabled Integrated Sensing and Communication in Maritime Emergency Networks," IEEE Internet of Things Journal, vol. 12, no. 24, 15 December 2025, DOI `10.1109/JIOT.2025.3619130`. Cited as a public maritime UAV system paper. Its fronthaul and emergency-network design are not used.
- Bohan Li, Min Ye, Haochen Liu, Yongkang Gong, Ning Gao, Jie Nie, Pei Xiao, and Xiuzhen Cheng, "Queue-Aware Graph Reinforcement Learning for UAV-ISAC-Assisted Maritime Data Collection," arXiv:2607.00324v2, section II. Cited for a public discussion of phased maritime UAV operation. The repository keeps its own phase order, shore-base architecture, and delivery objective rather than that preprint's high-altitude platform and queue-weighted objective.
