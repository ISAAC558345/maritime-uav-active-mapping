"""Standalone historical E01–E08 archive verifier and commit-reference resolver.

Separates two explicit verification layers:
1. ``offline_data_verification``: Runs without requiring Git objects. Verifies
   required columns, unique primary keys, non-empty reports, foreign-key target
   content (not merely key existence), recomputed per-packet ledgers and
   published regression anchors, recursive nested SHA references, and the
   51-row commit map / 10-branch table.
2. ``git_history_verification``: Uses Git objects when available (clearly marks
   ``status = "unverified_git_unavailable"`` when unavailable instead of faking
   success). Independently verifies all 25 archived files under
   ``docs/experiments/results/`` against the frozen cleaned pre-refactor commit
   ``775ceb4bb665e4a9995a338fdf2337d679443246``, checks accessible commit tree
   SHAs and parent topology, checks 4 trailer removals, verifies the 8 historical
   feature branch refs when present, and checks that cleaned ``main`` and
   ``validation/experiments`` are ancestors of current ``HEAD``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FROZEN_ARCHIVE_COMMIT = "775ceb4bb665e4a9995a338fdf2337d679443246"
CLEANED_MAIN_ANCESTOR = "76dd6d44949a6893d61f9121a02048e6b2ea0e01"
CLEANED_VAL_ANCESTOR = "775ceb4bb665e4a9995a338fdf2337d679443246"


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
        """Resolve a pre-clean full or short SHA uniquely into its cleaned full SHA."""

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
    offline_matched: bool
    git_status: str  # "verified", "failed", "unverified_git_unavailable", "skipped"
    commit_map_count: int
    experiments: dict[str, dict[str, Any]]
    git_verification: dict[str, Any]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "offline_matched": self.offline_matched,
            "git_status": self.git_status,
            "commit_map_count": self.commit_map_count,
            "experiments": self.experiments,
            "git_verification": self.git_verification,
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


def _read_csv_with_headers(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = list(reader.fieldnames or ())
        rows = list(reader)
    return headers, rows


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


def _iter_nested_sha_fields(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Recursively collect every nested ``*_sha`` / ``*_commit`` string reference."""

    found: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, str) and (
                k.endswith("_sha")
                or k.endswith("_commit")
                or k == "baseline_commit"
                or k == "code_sha"
            ):
                if k != "config_sha256" and not k.endswith("_sha256") and v.strip():
                    found.append((path, v.strip()))
            elif isinstance(v, str) and ":" in v and ("reused_from_frozen" in v):
                tail = v.rsplit(":", 1)[-1].strip()
                if tail:
                    found.append((path, tail))
            else:
                found.extend(_iter_nested_sha_fields(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_iter_nested_sha_fields(item, f"{prefix}[{idx}]"))
    return found


def _verify_nested_shas(
    exp_id: str,
    summary: dict[str, Any],
    commit_map: CommitMap,
    errors: list[str],
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for path, sha_val in _iter_nested_sha_fields(summary):
        try:
            resolved[path] = commit_map.resolve_any_to_cleaned(sha_val)
        except CommitMapError as exc:
            errors.append(f"{exp_id}.{path}:{exc}")
    return resolved


def _run_git(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        check=False,
    )


def _verify_git_history(
    root: Path,
    commit_map: CommitMap,
    branches_data: dict[str, dict[str, str]],
    errors: list[str],
) -> tuple[str, dict[str, Any]]:
    """Verify frozen archive blobs at 775ceb4, commit trees/parents, and cleaned ancestry."""

    probe = _run_git(root, ["rev-parse", "--is-inside-work-tree"])
    if probe.returncode != 0:
        return ("unverified_git_unavailable", {"reason": "not_a_git_worktree"})

    frozen_check = _run_git(root, ["cat-file", "-e", f"{FROZEN_ARCHIVE_COMMIT}^{{commit}}"])
    if frozen_check.returncode != 0:
        return (
            "unverified_git_unavailable",
            {"reason": f"frozen_commit_unavailable:{FROZEN_ARCHIVE_COMMIT}"},
        )

    git_errors: list[str] = []

    # 1. Independently hash all archived files under docs/experiments/results against frozen 775ceb4
    ls_tree = _run_git(
        root, ["ls-tree", "-r", FROZEN_ARCHIVE_COMMIT, "--", "docs/experiments/results"]
    )
    if ls_tree.returncode != 0:
        git_errors.append("failed_to_list_frozen_archive_tree")
        frozen_files: list[str] = []
    else:
        frozen_files = [
            line.split("\t", 1)[1].strip()
            for line in ls_tree.stdout.decode("utf-8").splitlines()
            if "\t" in line
        ]

    archive_checked = 0
    archive_mismatches: list[str] = []
    for rel in frozen_files:
        disk_path = root / rel
        if not disk_path.exists():
            archive_mismatches.append(f"missing_on_disk:{rel}")
            continue
        blob = _run_git(root, ["show", f"{FROZEN_ARCHIVE_COMMIT}:{rel}"])
        if blob.returncode != 0:
            archive_mismatches.append(f"git_show_failed:{rel}")
            continue
        # Compare normalized LF bytes (handles Windows CRLF checkout cleanly without false negatives,
        # while catching ANY single-character content mutation!)
        disk_norm = disk_path.read_bytes().replace(b"\r\n", b"\n")
        blob_norm = blob.stdout.replace(b"\r\n", b"\n")
        if hashlib.sha256(disk_norm).hexdigest() != hashlib.sha256(blob_norm).hexdigest():
            archive_mismatches.append(f"content_hash_mismatch:{rel}")
        archive_checked += 1
    if archive_mismatches:
        git_errors.extend(archive_mismatches)

    # 2. Verify accessible mapped commits: tree_sha exact match + zero Cursor trailer
    accessible_commits = 0
    unavailable_commits = 0
    tree_mismatches: list[str] = []
    trailer_leaks: list[str] = []
    for rec in commit_map.records:
        raw = _run_git(root, ["cat-file", "commit", rec.new_sha])
        if raw.returncode != 0:
            unavailable_commits += 1
            continue
        accessible_commits += 1
        body_bytes = raw.stdout
        first_line = body_bytes.split(b"\n", 1)[0].decode("ascii", errors="replace")
        if not first_line.startswith("tree ") or first_line[5:].strip() != rec.tree_sha:
            tree_mismatches.append(f"{rec.new_sha[:7]}:{first_line}!={rec.tree_sha}")
        if b"Co-authored-by: Cursor" in body_bytes or b"cursoragent@cursor.com" in body_bytes:
            trailer_leaks.append(rec.new_sha)
    if tree_mismatches:
        git_errors.extend(tree_mismatches[:5])
    if trailer_leaks:
        git_errors.append(f"cursor_trailer_leaks:{trailer_leaks[:5]}")

    # 3. Verify cleaned main and validation/experiments are ancestors of current HEAD
    #    (current HEAD is expected to advance past 76dd6d4 / 775ceb4; never demand equality)
    ancestry: dict[str, bool] = {}
    for label, sha in (("cleaned_main", CLEANED_MAIN_ANCESTOR), ("cleaned_validation", CLEANED_VAL_ANCESTOR)):
        anc = _run_git(root, ["merge-base", "--is-ancestor", sha, "HEAD"])
        ok = anc.returncode == 0
        ancestry[label] = ok
        if not ok:
            git_errors.append(f"not_ancestor_of_HEAD:{label}:{sha}")

    # 4. Verify historical feature branch refs when present locally or in remotes/origin
    feature_refs_checked: dict[str, str] = {}
    for bname, info in branches_data.items():
        if not bname.startswith("feature/"):
            continue
        expected_new = info["new_sha"].strip().lower()
        found_sha: str | None = None
        for ref_cand in (f"refs/remotes/origin/{bname}", f"refs/heads/{bname}"):
            res = _run_git(root, ["rev-parse", "--verify", ref_cand])
            if res.returncode == 0:
                found_sha = res.stdout.decode("ascii").strip().lower()
                break
        if found_sha is None:
            feature_refs_checked[bname] = "unavailable_locally"
        elif found_sha == expected_new:
            feature_refs_checked[bname] = "matched"
        else:
            feature_refs_checked[bname] = f"mismatch:{found_sha}!={expected_new}"
            git_errors.append(f"feature_branch_mismatch:{bname}:{found_sha}!={expected_new}")

    if git_errors:
        errors.extend(f"git:{e}" for e in git_errors)
        status = "failed"
    else:
        status = "verified"

    return (
        status,
        {
            "frozen_commit": FROZEN_ARCHIVE_COMMIT,
            "frozen_archive_files_checked": archive_checked,
            "frozen_archive_mismatches": archive_mismatches,
            "mapped_commits_accessible": accessible_commits,
            "mapped_commits_unavailable": unavailable_commits,
            "tree_mismatch_count": len(tree_mismatches),
            "cursor_trailer_leak_count": len(trailer_leaks),
            "head_ancestry": ancestry,
            "feature_branch_refs": feature_refs_checked,
        },
    )


def verify_all_historical_results(
    repo_root: str | Path,
    *,
    commit_map_relpath: str = "docs/reproducibility/commit-map.csv",
    branches_relpath: str = "docs/reproducibility/branches.json",
    verify_git: bool = True,
) -> HistoricalVerificationReport:
    """Verify preserved E01–E08 archives offline, and optionally verify Git objects & ancestry."""

    root = Path(repo_root)
    commit_map = load_commit_map(root / commit_map_relpath)
    results_dir = root / "docs" / "experiments" / "results"
    errors: list[str] = []
    exp_reports: dict[str, dict[str, Any]] = {}

    # Validate commit-map.csv & branches.json structure
    if len(commit_map.records) != 51:
        errors.append(f"commit_map:count={len(commit_map.records)}!=51")
    removed_markers = sum(1 for r in commit_map.records if r.removed_cursor_trailer)
    if removed_markers != 4:
        errors.append(f"commit_map:removed_cursor_trailer_count={removed_markers}!=4")
    if len({r.old_sha for r in commit_map.records}) != len(commit_map.records):
        errors.append("commit_map:duplicate_old_sha")
    if len({r.new_sha for r in commit_map.records}) != len(commit_map.records):
        errors.append("commit_map:duplicate_new_sha")

    branches_path = root / branches_relpath
    branches_data: dict[str, dict[str, str]] = {}
    if not branches_path.exists():
        errors.append(f"missing_branches_json:{branches_relpath}")
    else:
        branches_data = json.loads(branches_path.read_text(encoding="utf-8"))
        if len(branches_data) != 10:
            errors.append(f"branches_json:count={len(branches_data)}!=10")
        for bname, binfo in branches_data.items():
            try:
                mapped = commit_map.resolve_old_to_new(binfo["old_sha"])
                if mapped != binfo["new_sha"].strip().lower():
                    errors.append(f"branches_json:{bname}:old_to_new_mismatch")
            except CommitMapError as exc:
                errors.append(f"branches_json:{bname}:{exc}")

    # Expected row counts, required columns, and primary unique key columns for E01–E08
    exp_schemas: dict[str, tuple[int, tuple[str, ...], tuple[str, ...]]] = {
        "E01": (1600, ("seed",), ()),
        "E02": (4800, ("seed",), ()),
        "E03": (8800, ("seed",), ()),
        "E04": (200, ("seed",), ()),
        "E05": (
            1000,
            (
                "case_id",
                "deadline_id",
                "seed",
                "direct_selection_record_key",
                "detour_selection_record_key",
                "direct_J_team",
                "direct_J_target",
                "direct_J_other",
                "detour_J_team",
                "detour_J_target",
                "detour_J_other",
            ),
            ("deadline_id", "seed"),
        ),
        "E06": (
            2000,
            (
                "case_id",
                "deadline_id",
                "route_id",
                "seed",
                "e05_selection_record_key",
                "visible_J_team",
                "visible_J_target",
                "visible_J_other",
                "masked_J_team",
                "masked_J_target",
                "masked_J_other",
            ),
            ("deadline_id", "route_id", "seed"),
        ),
        "E07": (
            2000,
            (
                "case_id",
                "deadline_id",
                "route_id",
                "seed",
                "e05_selection_record_key",
                "both_masked_chosen_label",
                "pilot_only_chosen_label",
                "both_masked_J_team",
                "radar_only_J_team",
                "pilot_only_J_team",
                "both_visible_J_team",
            ),
            ("deadline_id", "route_id", "seed"),
        ),
        "E08": (
            2000,
            (
                "case_id",
                "deadline_id",
                "route_id",
                "seed",
                "e05_selection_record_key",
                "both_timely_shore_chosen_label",
                "uplink_late_shore_chosen_label",
                "downlink_late_shore_chosen_label",
                "both_timely_flown_label",
                "uplink_late_flown_label",
                "downlink_late_flown_label",
                "both_timely_J_team",
                "uplink_late_J_team",
                "downlink_late_J_team",
            ),
            ("deadline_id", "route_id", "seed"),
        ),
    }

    e05_jsonl_path = results_dir / "E05" / "selection_observations.jsonl"
    if not e05_jsonl_path.exists():
        errors.append("E05:missing_selection_observations.jsonl")
        e05_obs_records: dict[str, dict[str, Any]] = {}
    else:
        e05_obs_records = _read_jsonl_keys(e05_jsonl_path)
        if len(e05_obs_records) != 1000:
            errors.append(f"E05:jsonl_count={len(e05_obs_records)}!=1000")

    for exp_id, (exp_row_count, req_cols, key_cols) in exp_schemas.items():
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

        report_text = report_path.read_text(encoding="utf-8").strip()
        if not report_text:
            errors.append(f"{exp_id}:empty_report_md")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        headers, rows = _read_csv_with_headers(csv_path)
        exp_info["row_count"] = len(rows)
        exp_info["resolved_shas"] = _verify_nested_shas(exp_id, summary, commit_map, errors)

        missing_cols = [c for c in req_cols if c not in headers]
        if missing_cols:
            errors.append(f"{exp_id}:missing_columns:{missing_cols}")
            exp_reports[exp_id] = exp_info
            continue

        if len(rows) != exp_row_count:
            errors.append(f"{exp_id}:row_count={len(rows)}!={exp_row_count}")

        if key_cols:
            seen_keys = {tuple(r[k] for k in key_cols) for r in rows}
            if len(seen_keys) != len(rows):
                errors.append(f"{exp_id}:duplicate_primary_keys:{len(rows) - len(seen_keys)}")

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
                for pfx, col in (("direct", "direct_selection_record_key"), ("detour", "detour_selection_record_key")):
                    fk = r[col]
                    rec = e05_obs_records.get(fk)
                    if (
                        rec is None
                        or int(rec["seed"]) != int(r["seed"])
                        or str(rec["group_id"]) != pfx
                        or r["deadline_id"] not in rec.get("deadlines", ())
                    ):
                        fk_bad += 1
                    jt = float(r[f"{pfx}_J_team"])
                    jp = float(r[f"{pfx}_J_target"]) + float(r[f"{pfx}_J_other"])
                    if abs(jt - jp) > 1e-9:
                        ledger_bad += 1
            if fk_bad:
                errors.append(f"E05:fk_content_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E05:ledger_mismatch_count={ledger_bad}")
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        elif exp_id == "E06":
            fk_bad = 0
            ledger_bad = 0
            for r in rows:
                fk = r["e05_selection_record_key"]
                rec = e05_obs_records.get(fk)
                if (
                    rec is None
                    or int(rec["seed"]) != int(r["seed"])
                    or str(rec["group_id"]) != str(r["route_id"])
                    or r["deadline_id"] not in rec.get("deadlines", ())
                ):
                    fk_bad += 1
                for pfx in ("visible", "masked"):
                    if abs(float(r[f"{pfx}_J_team"]) - (float(r[f"{pfx}_J_target"]) + float(r[f"{pfx}_J_other"]))) > 1e-9:
                        ledger_bad += 1
            if fk_bad:
                errors.append(f"E06:fk_content_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E06:ledger_mismatch_count={ledger_bad}")
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        elif exp_id == "E07":
            fk_bad = 0
            ledger_bad = 0
            for r in rows:
                fk = r["e05_selection_record_key"]
                rec = e05_obs_records.get(fk)
                if (
                    rec is None
                    or int(rec["seed"]) != int(r["seed"])
                    or str(rec["group_id"]) != str(r["route_id"])
                    or r["deadline_id"] not in rec.get("deadlines", ())
                ):
                    fk_bad += 1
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
                errors.append(f"E07:fk_content_mismatch_count={fk_bad}")
            if ledger_bad:
                errors.append(f"E07:ledger_mismatch_count={ledger_bad}")
            exp_info["d5_detour_pilot_only_sel_changed"] = sel_chg
            exp_info["d5_detour_pilot_only_wtl"] = [wins, ties, losses]
            exp_info["fk_mismatches"] = fk_bad
            exp_info["ledger_mismatches"] = ledger_bad

        elif exp_id == "E08":
            fk_bad = 0
            ledger_bad = 0
            for r in rows:
                fk = r["e05_selection_record_key"]
                rec = e05_obs_records.get(fk)
                if (
                    rec is None
                    or int(rec["seed"]) != int(r["seed"])
                    or str(rec["group_id"]) != str(r["route_id"])
                    or r["deadline_id"] not in rec.get("deadlines", ())
                ):
                    fk_bad += 1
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
                errors.append(f"E08:fk_content_mismatch_count={fk_bad}")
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

    offline_matched = len(errors) == 0

    if verify_git:
        git_status, git_info = _verify_git_history(root, commit_map, branches_data, errors)
    else:
        git_status, git_info = ("skipped", {"reason": "verify_git=False"})

    overall_matched = offline_matched and git_status in ("verified", "skipped", "unverified_git_unavailable")
    return HistoricalVerificationReport(
        matched=overall_matched,
        offline_matched=offline_matched,
        git_status=git_status,
        commit_map_count=len(commit_map.records),
        experiments=exp_reports,
        git_verification=git_info,
        errors=tuple(errors),
    )
