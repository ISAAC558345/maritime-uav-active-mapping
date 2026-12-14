"""Regression tests for archived historical E01–E08 evidence and commit SHA mapping."""

from __future__ import annotations

from pathlib import Path

import pytest

from maritime_uav.reproducibility.history_verifier import (
    CommitMapError,
    load_commit_map,
    verify_all_historical_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_historical_e01_to_e08_archives_and_key_metrics_verify() -> None:
    """Archived E01–E08 files, foreign keys, ledgers, key metrics, and SHA mappings must verify cleanly."""
    report = verify_all_historical_results(REPO_ROOT)
    assert report.matched is True, f"Historical verification errors: {report.errors}"
    assert report.commit_map_count == 51
    assert report.experiments["E05"]["deadline_5_mean_direct"] == pytest.approx(198.8)
    assert report.experiments["E05"]["deadline_5_mean_detour"] == pytest.approx(198.6)
    assert report.experiments["E07"]["d5_detour_pilot_only_sel_changed"] == 246
    assert report.experiments["E07"]["d5_detour_pilot_only_wtl"] == [1, 497, 2]
    assert report.experiments["E08"]["d5_detour_uplink_shore_changed"] == 243
    assert report.experiments["E08"]["d5_detour_downlink_shore_changed"] == 0
    assert report.experiments["E08"]["d5_detour_uplink_flown_changed"] == 243
    assert report.experiments["E08"]["d5_detour_downlink_flown_changed"] == 243


def test_commit_map_rejects_unknown_or_invalid_short_sha() -> None:
    """Unknown or invalid commit SHAs must raise CommitMapError instead of silently falling back."""
    cmap = load_commit_map(REPO_ROOT / "docs" / "reproducibility" / "commit-map.csv")
    assert cmap.resolve_old_to_new("b463e51").startswith("80691e3")
    assert cmap.resolve_old_to_new("dbc4191").startswith("775ceb4")

    with pytest.raises(CommitMapError):
        cmap.resolve_old_to_new("deadbeef")
    with pytest.raises(CommitMapError):
        cmap.resolve_old_to_new("abc")
    with pytest.raises(CommitMapError):
        cmap.resolve_any_to_cleaned("0000000")
