# Runners

This directory will organize live interaction, training, and evaluation. It is not an importable package until an implementation adds `__init__.py`. No runner, training entry, or evaluation entry is created in the scaffold.

A future runner calls `GridMaritimeEnv.reset` and `step`, and calls `PomcpowPlanner.plan` with the belief, task resources, and risk budget from the returned `DecisionView`. It does not pass `WorldState` to the planner or the proposal. Map prediction and observation updates happen on the shared belief between committed steps.

Training code, when it exists, keeps PPO proposal samples separate from actions rewritten by search. Evaluation code, when it exists, records delivery return without adding information-refresh value to that return.
