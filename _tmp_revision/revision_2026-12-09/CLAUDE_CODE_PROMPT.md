I have copied a folder named `revision_2026-12-09/` into the root of this repository. It holds new and updated files from the revision of my paper. Please put them in the right places in this repository. Read `revision_2026-12-09/README_REVISION.md` first: it says what every file is.

Rules:
1. First look at how this repository is organised (folders for scripts, results, figures, splits and statistics) and show me a plan: for each file in `revision_2026-12-09/`, the exact path where you will put it. Wait for my OK before moving anything.
2. Follow the repository's existing folder names and naming style. If there is no matching folder, use the same path as inside `revision_2026-12-09/` (for example `results/near_duplicate_check/`).
3. `results/stats_10k/*.csv` replace the older 2,000-resample statistics files of Parts B/C (same file names, probably in a `stats` folder). Do not delete the old files: move them into an `old_2000_resamples/` subfolder next to them.
4. The new Figure 6 replaces the old Figure 6 image. Move the old one into `figures/old/` instead of deleting it.
5. `check_if_missing/`: add `partB_splits.csv` and `leakage_per_seed.csv` only if the repository has no file with the same content. Compare the contents, not just the names. If an identical file exists, skip it and tell me where it is.
6. In the four scripts in `scripts/`, change only the default input and output paths so that they match where the files are in this repository. Do not change any statistics, thresholds or random seeds.
7. Do not commit or push anything. I will do that myself.
8. Update the main `README.md`:
   - Add a short "Revision (December 2026)" section that lists the new scripts and result folders with one line each. Take the text from `README_REVISION.md`.
   - Add the reproduce commands with the correct paths for this repository.
9. Check that nothing in `.gitignore` excludes the new `.csv`, `.txt` or `.png` files. If something does, tell me; do not change `.gitignore` yourself.
10. When everything is in place, delete the now-empty `revision_2026-12-09/` folder. Keep `README_REVISION.md` as `docs/README_REVISION.md`, or in the repository root if there is no `docs/` folder.
11. Finally, run `git status` and show me:
    - a list of every file added, moved or changed;
    - any file that you skipped, with the reason.
