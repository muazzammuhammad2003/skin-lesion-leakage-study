# Revision files (9 December 2026)

New and updated files from the revision that answered the 13 review comments. No model was retrained: every number here was computed from the saved per-lesion prediction files.

## What is in this folder

| Path | What it is | Paper section |
|---|---|---|
| `scripts/revision_stats_10k.py` | Recomputes all Part B/C lesion-level statistics with 10,000 lesion resamples (CIs, paired differences, Holm-adjusted p, per-class metrics) and the six-model naive leaked vs non-leaked comparison | Section 5; Tables 12-19; Supplementary Tables S1-S3 |
| `scripts/make_fig6_paired_comparisons.py` | Draws Figure 6 (all 36 paired comparisons of Tables 13, 15 and 17) | Figure 6 |
| `scripts/near_duplicate_check.py` | Near-duplicate image search: ISIC 2018 Task 3 test photos against HAM10000 and BCN20000 (pHash <= 8 and dHash <= 10 of 64 bits; horizontal and vertical flips of the ISIC photo included). Runs from a command line or pasted into a Kaggle/Colab cell | Section 3.5 |
| `scripts/dupcheck_sensitivity.py` | ISIC 2018 results without the lesions flagged by the near-duplicate search | Sections 3.5 and 8.2; Supplementary Table S4 |
| `results/stats_10k/` | Outputs of `revision_stats_10k.py`; they replace the earlier 2,000-resample files | Tables 12-19, S1-S3 |
| `results/near_duplicate_check/kaggle_output/` | Raw output of `near_duplicate_check.py` (run on Kaggle): candidate pairs, flagged ISIC images, summary | Section 3.5 |
| `results/near_duplicate_check/analysis/` | Outputs of `dupcheck_sensitivity.py` | Section 8.2; Supplementary Table S4 |
| `figures/fig6_paired_comparisons.png` | Figure 6 as used in the revised manuscript | Figure 6 |
| `check_if_missing/` | Copies of two input files the scripts need (`partB_splits.csv`, `leakage_per_seed.csv`). Add them only if the repository does not already hold them | - |

## How to reproduce

The scripts expect one results folder (`ROOT`) laid out like this:

```
ROOT/
  preds/{main,base,hamonly,bcnonly,nocons,nodrop}_s{seed}_{ham_test,bcn_test,isic2018}.npz   per-lesion predictions
  audit/partB_splits.csv                          Part B/C split file
  audit/ISIC2018_Task3_Test_GroundTruth.csv       ISIC 2018 Task 3 test ground truth (download from the ISIC challenge site)
  stats/leakage_per_seed.csv                      Part A per-seed leaked/non-leaked accuracies
```

```bash
pip install numpy pandas matplotlib imagehash pillow
python scripts/revision_stats_10k.py ROOT                 # writes ROOT/stats_10k/*.csv
python scripts/make_fig6_paired_comparisons.py ROOT       # writes ROOT/figures/fig6_paired_comparisons.png
python scripts/near_duplicate_check.py --ham HAM_DIR --bcn BCN_DIR --isic ISIC2018_TEST_DIR \
       --gt ISIC2018_Task3_Test_GroundTruth.csv --out dup_check          # about 10-30 min on CPU
python scripts/dupcheck_sensitivity.py --pairs dup_check/candidate_pairs.csv --root ROOT --out ROOT/dupcheck_analysis
```

The bootstrap uses random seed 20261209, so the outputs reproduce exactly. The two statistics scripts were checked against the files in `results/`: their outputs were identical. `make_fig6_paired_comparisons.py` gives the same content as the published Figure 6; its fonts may differ slightly from the manuscript copy.

## Main findings of the near-duplicate search

- 568 candidate pairs; 108 ISIC 2018 photos had a candidate in the training or validation partitions, marking 95 of the 1,222 test lesions (92 of 906 HAM10000-source lesions, 3 of 316 external lesions).
- Candidates were not checked by eye. Diagnosis agreement within pairs was 77% against 44% expected by chance.
- Without the 95 flagged lesions, no Part B or C arm changed its ISIC 2018 accuracy by more than 0.5 points; the gain from adding BCN20000 was +2.57 [1.49, 3.68] points overall and +5.37 [3.19, 7.67] on external lesions (attention read-out).
- The ISIC 2018 ground truth has 1,512 images; `ISIC_0035068` was not in the image data used, so 1,511 photos were analysed, as in the rest of the paper.
