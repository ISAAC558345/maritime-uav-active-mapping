"""Small closed-loop and offline-replay experiments. These are not a belief-search solver."""

from maritime_uav.experiments.active_refresh import run_study
from maritime_uav.experiments.e01_cross_uav_reuse import (
    E01Config,
    E01RunResult,
    compare_e01_runs,
    evaluate_paired_case,
    load_e01_config,
    predict_from_public_history,
    run_e01,
)
from maritime_uav.experiments.e02_time_aging import (
    E02Config,
    E02RunResult,
    audit_delayed_control,
    compare_e02_runs,
    evaluate_e02_trajectory,
    load_e02_config,
    paired_decay_comparison,
    run_e02,
    verify_against_e01_paired_csv,
)
from maritime_uav.experiments.e03_grid_scale import (
    E03Config,
    E03RunResult,
    StorageGridSpec,
    audit_50m_100m_equivalence,
    audit_cross_grid_invariance,
    build_storage_grid_spec,
    compare_e03_runs,
    load_e03_config,
    run_e03,
    verify_100m_against_e01,
)
from maritime_uav.experiments.information_value import run_information_study

__all__ = [
    "E01Config",
    "E01RunResult",
    "E02Config",
    "E02RunResult",
    "E03Config",
    "E03RunResult",
    "StorageGridSpec",
    "audit_50m_100m_equivalence",
    "audit_cross_grid_invariance",
    "audit_delayed_control",
    "build_storage_grid_spec",
    "compare_e01_runs",
    "compare_e02_runs",
    "compare_e03_runs",
    "evaluate_e02_trajectory",
    "evaluate_paired_case",
    "load_e01_config",
    "load_e02_config",
    "load_e03_config",
    "paired_decay_comparison",
    "predict_from_public_history",
    "run_e01",
    "run_e02",
    "run_e03",
    "run_information_study",
    "run_study",
    "verify_100m_against_e01",
    "verify_against_e01_paired_csv",
]
