"""Small closed-loop experiments. These are not a belief-search solver."""

from maritime_uav.experiments.active_refresh import run_study
from maritime_uav.experiments.information_value import run_information_study

__all__ = ["run_information_study", "run_study"]
