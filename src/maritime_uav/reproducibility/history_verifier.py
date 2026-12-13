"""Standalone historical E01–E08 archive verifier and commit-reference resolver.

This module verifies preserved pre-refactor experiment archives under
``docs/experiments/results/E01`` through ``E08`` without importing any removed
legacy grid-motion or POMCPOW modules and without modifying any historical file.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class CommitMapError(ValueError):
    """Raised when a historical commit reference cannot be uniquely resolved."""


@dataclass(frozen=True, slots=True)
class CommitMapRecord:
    old_sha: str
    new_sha: str
    tree_sha: str
    removed_cursor_trailer: bool


class CommitMap:
    """Strict resolver from pre-clean SHAs (full or unambiguous short) to cleaned SHAs."""

    def __init__(self, records: tuple[CommitMapRecord, ...]) -> None:
        self.records = records
        self._by_old = {r.old_sha: r for r in records}
        self._by_new = {r.new_sha: r for r in records}

    def resolve_old_to_new(self, sha_ref: str) -> str:
        """Resolve a pre-clean full or short SHA uniquely into its cleaned full SHA.

        Unknown or ambiguous short SHAs raise ``CommitMapError`` instead of
        silently falling back to local files.
        """

        cleaned = sha_ref.strip().lower()
        if len(cleaned) < 4 or not all(ch in "0123456789abcdef" for ch in cleaned):
            raise CommitMapError(f"invalid_sha_reference:{sha_ref!r}")
        if cleaned in self._by_old:
            return self._by_old[cleaned].new_sha
        matches = [r.new_sha for r in self.records if r.old_sha.startswith(cleaned)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise CommitMapError(f"ambiguous_old_short_sha:{sha_ref!r}:matches={len(matches)}")
        raise CommitMapError(f"unknown_old_sha:{sha_ref!r}")

    def resolve_any_to_cleaned(self, sha_ref: str) -> str:
        """Resolve either a pre-clean SHA or an already-cleaned SHA into a cleaned full SHA."""

        cleaned = sha_ref.strip().lower()
        if len(cleaned) < 4 or not all(ch in "0123456789abcdef" for ch in cleaned):
            raise CommitMapError(f"invalid_sha_reference:{sha_ref!r}")
        if cleaned in self._by_new:
            return cleaned
        if cleaned in self._by_old:
            return self._by_old[cleaned].new_sha
        old_matches = [r.new_sha for r in self.records if r.old_sha.startswith(cleaned)]
        new_matches = [r.new_sha for r in self.records if r.new_sha.startswith(cleaned)]
        combined = sorted(set(old_matches) | set(new_matches))
        if len(combined) == 1:
            return combined[0]
        if len(combined) > 1:
            raise CommitMapError(f"ambiguous_sha_reference:{sha_ref!r}:matches={len(combined)}")
        raise CommitMapError(f"unknown_sha_reference:{sha_ref!r}")


@dataclass(frozen=True, slots=True)
class HistoricalVerificationReport:
    matched: bool
    commit_map_count: int
    experiments: dict[str, dict[str, Any]]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "commit_map_count": self.commit_map_count,
            "experiments": self.experiments,
            "errors": list(self.errors),
        }


def load_commit_map(path: str | Path) -> CommitMap:
    csv_path = Path(path)
    if not csv_path.exists():
        raise CommitMapError(f"missing_commit_map:{csv_path}")
    records: list[CommitMapRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"old_sha", "new_sha", "tree_sha", "removed_cursor_trailer"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise CommitMapError(f"invalid_commit_map_headers:{reader.fieldnames}")
        for row in reader:
            records.append(
                CommitMapRecord(
                    old_sha=row["old_sha"].strip().lower(),
                    new_sha=row["new_sha"].strip().lower(),
                    tree_sha=row["tree_sha"].strip().lower(),
                    removed_cursor_trailer=row["removed_cursor_trailer"].strip().lower() == "true",
                )
            )
    if not records:
        raise CommitMapError("empty_commit_map")
    return CommitMap(tuple(records))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl_keys(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            item = json.loads(text)
            out[str(item["record_key"])] = item
    return out


def _check_close(actual: float, expected: float, tol: float, label: str, errors: list[str]) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        errors.append(f"{label}:actual={actual}!={expected}(tol={tol})")


def _verify_sha_fields(
    exp_id: str,
    summary: dict[str, Any],
    commit_map: CommitMap,
    errors: list[str],
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    candidate_keys = (
        "code_sha",
        "e05_baseline_commit",
        "e06_baseline_commit",
        "e07_baseline_commit",
    )
    for key in candidate_keys:
        val = summary.get(key)
        if isinstance(val, str) and val.strip():
            try:
                resolved[key] = commit_map.resolve_any_to_cleaned(val)
            except CommitMapError as exc:
                errors.append(f"{exp_id}.{key}:{exc}")
    prov = summary.get("arm_provenance")
    if isinstance(prov, dict):
        e05_c = prov.get("e05_public_observations_commit")
        if isinstance(e05_c, str) and e05_c.strip():
            try:
                resolved["e05_public_observations_commit"] = commit_map.resolve_any_to_cleaned(e05_c)
            except CommitMapError as exc:
                errors.append(f"{exp_id}.arm_provenance.e05:{exc}")
    ver = summary.get("verifications")
    if isinstance(ver, dict):
        e06_audit = ver.get("frozen_e06_archive_audit")
        if isinstance(e06_audit, dict):
            e06_c = e06_audit.get("e06_baseline_commit")
            if isinstance(e06_c, str) and e06_c.strip():
                try:
                    resolved["e06_baseline_commit"] = commit_map.resolve_any_to_cleaned(e06_c)
                except CommitMapError as exc:
                    errors.append(f"{exp_id}.frozen_e06_archive_audit.e06:{exc}")
    return resolved


def verify_all_historical_results(
    repo_root: str | Path,
    *,
    commit_map_relpath: str = "docs/reproducibility/commit-map.csv",
) -> HistoricalVerificationReport:
    """Verify preserved E01–E08 archives, foreign keys, ledgers, key metrics, and SHA mappings."""

    root = Path(repo_root)
    commit_map = load_commit_map(root / commit_map_relpath)
    results_dir = root / "docs" / "experiments" / "results"
    errors: list[str] = []
    exp_reports: dict[str, dict[str, Any]] = {}

    expected_rows = {
        "E01": 1600,
        "E02": 4800,
        "E03": 8800,
        "E04": 200,
        "E05": 1000,
        "E06": 2000,
        "E07": 2000,
        "E08": 2000,
    }

    e05_jsonl_path = results_dir / "E05" / "selection_observations.jsonl"
    if not e05_jsonl_path.exists():
        errors.append("E05:missing_selection_observations.jsonl")
        e05_obs_records: dict[str, dict[str, Any]] = {}
    else:
        e05_obs_records = _read_jsonl_keys(e05_jsonl_path)
        if len(e05_obs_records) != 1000:
            errors.append(f"E05:jsonl_count={len(e05_obs_records)}!=1000")

    for exp_id, exp_row_count in expected_rows.items():
        edir = results_dir / exp_id
        summary_path = edir / "summary.json"
        csv_path = edir / "paired.csv"
        report_path = edir / "report.md"
        exp_info: dict[str, Any] = {"row_count": 0, "resolved_shas": {}}
        for p in (summary_path, csv_path, report_path):
            if not p.exists():
                errors.append(f"{exp_id}:missing_file:{p.name}")
        if not (summary_path.exists() and csv_path.exists() and report_path.exists()):
            exp_reports[exp_id] = exp_info
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = _read_csv_rows(csv_path)
        exp_info["row_count"] = len(rows)
        exp_info["resolved_shas"] = _verify_sha_fields(exp_id, summary, commit_map, errors)
        if len(rows) != exp_row_count:
            errors.append(f"{exp_id}:row_count={len(rows)}!={exp_row_count}")

        if exp_id == "E05":
            d5 = [r for r in rows if r["deadline_id"] == "deadline_5"]
            if len(d5) != 500:
                errors.append(f"E05:deadline_5_rows={len(d5)}!=500")
            else:
                mean_direct = sum(float(r["direct_J_team"]) for r in d5) / len(d5)
                mean_detour = sum(float(r["detour_J_team"]) for r in d5) / len(d5)
                _check_close(mean_direct, 198.8, 1e-9, "E05.d5.mean_direct", errors)
                _check_close(mean_detour, 198.6, 1e-9, "E05.d5.mean_detour", errors)
                exp_info["deadline_5_mean_direct"] = mean_direct
                exp_info["deadline_5_mean_detour"] = mean_detour
            fk_bad = 0
            ledger_bad = 0
            for r in rows:
                for col in ("direct_selection_record_key", "detour_selection_record_key"):
                    if col in r and r[col] not in e05_obs_records:
                        fk_bad += 1
                for pfx in ("direct", "detour"):
                    jt = float(r[f"{pfx}_J_team"])
                    jp = float(r[f"{pfx}_J_target"]) + float(r[f"{pfx}_J_other"])
                    if abs(jt - jp) > 1e-9:
                        ledger_bad += 1
            if fk_bad:
                errors.append(f"E05:fk_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E05:ledger_mismatch_count={ledger_bad}")
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        elif exp_id == "E06":
            fk_bad = sum(1 for r in rows if r.get("e05_selection_record_key") not in e05_obs_records)
            ledger_bad = 0
            for r in rows:
                for pfx in ("visible", "masked"):
                    if abs(float(r[f"{pfx}_J_team"]) - (float(r[f"{pfx}_J_target"]) + float(r[f"{pfx}_J_other"]))) > 1e-9:
                        ledger_bad += 1
            if fk_bad:
                errors.append(f"E06:fk_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E06:ledger_mismatch_count={ledger_bad}")
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        elif exp_id == "E07":
            fk_bad = sum(1 for r in rows if r.get("e05_selection_record_key") not in e05_obs_records)
            ledger_bad = 0
            for r in rows:
                for pfx in ("both_masked", "radar_only", "pilot_only", "both_visible"):
                    if abs(float(r[f"{pfx}_J_team"]) - (float(r[f"{pfx}_J_target"]) + float(r[f"{pfx}_J_other"]))) > 1e-9:
                        ledger_bad += 1
            d5_det = [r for r in rows if r["deadline_id"] == "deadline_5" and r["route_id"] == "detour"]
            sel_chg = sum(1 for r in d5_det if r["pilot_only_chosen_label"] != r["both_masked_chosen_label"])
            wins = sum(1 for r in d5_det if float(r["pilot_only_J_team"]) > float(r["both_masked_J_team"]))
            ties = sum(1 for r in d5_det if float(r["pilot_only_J_team"]) == float(r["both_masked_J_team"]))
            losses = sum(1 for r in d5_det if float(r["pilot_only_J_team"]) < float(r["both_masked_J_team"]))
            if sel_chg != 246 or (wins, ties, losses) != (1, 497, 2):
                errors.append(f"E07:d5_detour_pilot_only_vs_masked:sel={sel_chg},wtl={(wins, ties, losses)}")
            if fk_bad:
                errors.append(f"E07:fk_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E07:ledger_mismatch_count={ledger_bad}")
            exp_info["d5_detour_pilot_only_sel_changed"] = sel_chg
            exp_info["d5_detour_pilot_only_wtl"] = [wins, ties, losses]
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        elif exp_id == "E08":
            fk_bad = sum(1 for r in rows if r.get("e05_selection_record_key") not in e05_obs_records)
            ledger_bad = 0
            for r in rows:
                for pfx in ("both_timely", "uplink_late", "downlink_late"):
                    if abs(float(r[f"{pfx}_J_team"]) - (float(r[f"{pfx}_J_target"]) + float(r[f"{pfx}_J_other"]))) > 1e-9:
                        ledger_bad += 1
            d5_det = [r for r in rows if r["deadline_id"] == "deadline_5" and r["route_id"] == "detour"]
            ul_shore_chg = sum(1 for r in d5_det if r["uplink_late_shore_chosen_label"] != r["both_timely_shore_chosen_label"])
            dl_shore_chg = sum(1 for r in d5_det if r["downlink_late_shore_chosen_label"] != r["both_timely_shore_chosen_label"])
            ul_flown_chg = sum(1 for r in d5_det if r["uplink_late_flown_label"] != r["both_timely_flown_label"])
            dl_flown_chg = sum(1 for r in d5_det if r["downlink_late_flown_label"] != r["both_timely_flown_label"])
            if (ul_shore_chg, dl_shore_chg, ul_flown_chg, dl_flown_chg) != (243, 0, 243, 243):
                errors.append(
                    f"E08:d5_detour_counts={(ul_shore_chg, dl_shore_chg, ul_flown_chg, dl_flown_chg)}!=(243,0,243,243)"
                )
            if fk_bad:
                errors.append(f"E08:fk_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E08:ledger_mismatch_count={ledger_bad}")
            exp_info["d5_detour_uplink_shore_changed"] = ul_shore_chg
            exp_info["d5_detour_downlink_shore_changed"] = dl_shore_chg
            exp_info["d5_detour_uplink_flown_changed"] = ul_flown_chg
            exp_info["d5_detour_downlink_flown_changed"] = dl_flown_chg
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        exp_reports[exp_id] = exp_info

    # Verify the 8 critical historical references explicitly resolve uniquely
    expected_key_refs = {
        "5828057": "a9d8c42",
        "a1ea2ad": "31aebf7",
        "7c7729f": "dabdbe6",
        "3a1700d": "b3c2bbb",
        "47794cc": "7d93257",
        "b463e51": "80691e3",
        "fd45bfb": "e30bb96",
        "dbc4191": "775ceb4",
    }
    for old_short, expected_new_short in expected_key_refs.items():
        try:
            mapped = commit_map.resolve_old_to_new(old_short)
            if not mapped.startswith(expected_new_short):
                errors.append(f"key_ref:{old_short}->{mapped}!={expected_new_short}*")
        except CommitMapError as exc:
            errors.append(f"key_ref:{old_short}:{exc}")

    return HistoricalVerificationReport(
        matched=len(errors) == 0,
        commit_map_count=len(commit_map.records),
        experiments=exp_reports,
        errors=tuple(errors),
    )
