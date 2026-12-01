# Runners

This package exposes the belief cycle used between committed steps. Training and evaluation entries are not created yet.

A future runner calls `GridMaritimeEnv.reset` and `step`, and calls `PomcpowPlanner.plan` with the belief, task resources, and risk budget from the returned `DecisionView`. It does not pass `WorldState` to the planner or the proposal. Map prediction and observation updates happen on the shared belief between committed steps.

Training code, when it exists, keeps PPO proposal samples separate from actions rewritten by search. Evaluation code, when it exists, records delivery return without adding information-refresh value to that return.
