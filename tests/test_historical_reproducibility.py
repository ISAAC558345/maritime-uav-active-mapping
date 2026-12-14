"""Regression tests for archived historical E01–E08 evidence, Git integrity, and tamper detection."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from maritime_uav.reproducibility.history_verifier import (
    CommitMapError,
    load_commit_map,
    verify_all_historical_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_historical_e01_to_e08_archives_and_git_integrity_verify() -> None:
    """Archived E01–E08 files, offline recomputations, and Git object checks must all verify cleanly."""
    report = verify_all_historical_results(REPO_ROOT, verify_git=True)
    assert report.offline_matched is True, f"Offline errors: {report.errors}"
    assert report.git_status == "verified", f"Git errors: {report.git_errors}"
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

    # Skip-git mode explicitly marks git_status == "skipped" while keeping offline_matched == True
    report_skip = verify_all_historical_results(REPO_ROOT, verify_git=False)
    assert report_skip.offline_matched is True
    assert report_skip.git_status == "skipped"
    assert report_skip.matched is True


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


def _copy_archive_for_tamper_test(tmp_path: Path) -> Path:
    dest = tmp_path / "repo_copy"
    shutil.copytree(REPO_ROOT / "docs" / "experiments" / "results", dest / "docs" / "experiments" / "results")
    shutil.copytree(REPO_ROOT / "docs" / "reproducibility", dest / "docs" / "reproducibility")
    return dest


def test_history_verifier_detects_tampering_on_temporary_copies(tmp_path: Path) -> None:
    """Tampering with numeric values, foreign keys, reports, CSV columns, or nested SHAs MUST fail."""
    # Baseline temporary copy without .git: offline passes, git explicitly reports unavailable
    clean_copy = _copy_archive_for_tamper_test(tmp_path / "clean")
    rep_clean = verify_all_historical_results(clean_copy, verify_git=True)
    assert rep_clean.offline_matched is True
    assert rep_clean.git_status == "unverified_git_unavailable"

    # (a) Tamper numeric cell in E05 paired.csv without changing row count
    tamper_num = _copy_archive_for_tamper_test(tmp_path / "tamper_num")
    e05_paired = tamper_num / "docs" / "experiments" / "results" / "E05" / "paired.csv"
    with e05_paired.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    idx_col = rows[0].index("direct_J_team")
    rows[1][idx_col] = str(float(rows[1][idx_col]) + 50.0)
    with e05_paired.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    rep_num = verify_all_historical_results(tamper_num, verify_git=False)
    assert rep_num.offline_matched is False
    assert rep_num.matched is False

    # (b) Tamper foreign key in E06 paired.csv: point to another existing row with mismatched seed/route
    tamper_fk = _copy_archive_for_tamper_test(tmp_path / "tamper_fk")
    e06_paired = tamper_fk / "docs" / "experiments" / "results" / "E06" / "paired.csv"
    with e06_paired.open("r", encoding="utf-8", newline="") as fh:
        e6_rows = list(csv.reader(fh))
    id_idx = e6_rows[0].index("e05_selection_record_key")
    e6_rows[1][id_idx] = e6_rows[2][id_idx]  # Still exists in E05 records, but seed/route no longer match!
    with e06_paired.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(e6_rows)
    rep_fk = verify_all_historical_results(tamper_fk, verify_git=False)
    assert rep_fk.offline_matched is False

    # (c) Empty report.md
    tamper_rep = _copy_archive_for_tamper_test(tmp_path / "tamper_rep")
    (tamper_rep / "docs" / "experiments" / "results" / "E03" / "report.md").write_text("   \n", encoding="utf-8")
    rep_empty = verify_all_historical_results(tamper_rep, verify_git=False)
    assert rep_empty.offline_matched is False

    # (d) Missing required column in E01 paired.csv
    tamper_col = _copy_archive_for_tamper_test(tmp_path / "tamper_col")
    e01_paired = tamper_col / "docs" / "experiments" / "results" / "E01" / "paired.csv"
    e1_lines = e01_paired.read_text(encoding="utf-8").splitlines()
    e1_lines[0] = e1_lines[0].replace(",seed,", ",bad_seed_col,")
    e01_paired.write_text("\n".join(e1_lines) + "\n", encoding="utf-8")
    rep_col = verify_all_historical_results(tamper_col, verify_git=False)
    assert rep_col.offline_matched is False

    # (e) Unknown nested commit SHA in E08 summary.json
    tamper_sha = _copy_archive_for_tamper_test(tmp_path / "tamper_sha")
    e08_sum = tamper_sha / "docs" / "experiments" / "results" / "E08" / "summary.json"
    data = json.loads(e08_sum.read_text(encoding="utf-8"))
    data["nested_fake"] = {"code_commit": "deadbeef"}
    e08_sum.write_text(json.dumps(data, indent=2), encoding="utf-8")
    rep_sha = verify_all_historical_results(tamper_sha, verify_git=False)
    assert rep_sha.offline_matched is False
