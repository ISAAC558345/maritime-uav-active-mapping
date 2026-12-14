# Reproducibility & Commit Reference Migration

This directory records the byte-preserving author-trailer cleanup executed across all 10 branches of `ISAAC558345/maritime-uav-active-mapping` so that historical experiment archives (`docs/experiments/results/E01` through `E08`) remain strictly traceable without altering any archived experiment data file.

## Files

- `commit-map.csv`: Full 51-row mapping (`old_sha,new_sha,tree_sha,removed_cursor_trailer`). All 51 commit tree SHAs and parent topology are preserved identically; only 4 commits had the single `Co-authored-by: Cursor <cursoragent@cursor.com>` trailer removed.
- `branches.json`: Pre-clean and post-clean full SHAs for all 10 repository branches.

## Key Historical Baseline References

| Pre-clean short SHA | Cleaned short SHA | Cleaned full SHA | Historical role |
| --- | --- | --- | --- |
| `5828057` | `a9d8c42` | `a9d8c42e773c51a2917e46331b466e13638cae5b` | E05 initial frozen baseline |
| `a1ea2ad` | `31aebf7` | `31aebf7d1900563206e98493026fcf33915cd918` | E05-v1.1 public selection observations |
| `7c7729f` | `dabdbe6` | `dabdbe66ea8b996e2ab758a373cc2b4ab66a6097` | E06 masked-selection baseline |
| `3a1700d` | `b3c2bbb` | `b3c2bbb2b01cd3b3fd7cf52766c24d0da73b4f33` | E07 sensor-layer ablation |
| `47794cc` | `7d93257` | `7d93257d88becbd53ef789790ffa4313f4b2bf4c` | Experiment baseline referenced by refactor |
| `b463e51` | `80691e3` | `80691e354686a8622b25205285f8f762bd76a4c7` | E08 implementation |
| `fd45bfb` | `e30bb96` | `e30bb96653b6b7e6cc30b2108b9d48dfd396a6f5` | E08 results |
| `dbc4191` | `775ceb4` | `775ceb4bb665e4a9995a338fdf2337d679443246` | Pre-refactor combined experiments & manuscript tip |

## Verification & Historical Exact Rerun

1. Verify archived `E01`–`E08` offline data integrity (required columns, primary keys, non-empty reports, foreign-key target contents, per-packet ledgers, summary statistics recomputation, recursive nested SHA scan, 51-row commit map) **and** Git-object integrity (exact blob SHA-256 comparison against frozen `775ceb4bb665e4a9995a338fdf2337d679443246`, accessible commit `tree_sha` & zero-Cursor-trailer checks, `HEAD` ancestry, and all 8 historical branch refs):
   ```bash
   python scripts/verify_historical_results.py
   ```
   To run offline archive verification only (e.g., on an extracted archive without `.git`), pass `--skip-git`. The report explicitly separates `offline_matched` and `git_status` (`verified`, `failed`, `skipped`, or `unverified_git_unavailable`).
2. If you need to re-execute the historical frame-based `E01`–`E08` runners themselves, check out the corresponding **cleaned** commit in an external temporary git worktree (e.g., `git worktree add ../hist-e08 80691e354686a8622b25205285f8f762bd76a4c7`) rather than re-introducing deprecated grid-motion modules into the current event-driven codebase.
