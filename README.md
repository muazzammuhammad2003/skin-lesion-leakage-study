[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24776408.svg)](https://doi.org/10.5281/zenodo.24776408)

# Beyond Model Architecture: data leakage, multi-image lesion diagnosis and cross-dataset training in skin lesion classification

Code for the paper

> Muhammad Muazzam and Farman Ali. *Beyond Model Architecture: The Effects of Data Leakage, Multi-Image Lesion Diagnosis and Cross-Dataset Training on Skin Lesion Classification.* Department of Computer Science, Bahria University Islamabad Campus, Pakistan. (Citation details will be added on publication.)

The paper is a controlled study of seven-class dermoscopic classification (akiec, bcc, bkl, df, mel, nv, vasc) with fixed split files, model selection on validation data only and lesion-level bootstrap confidence intervals. It has three parts:

| Part | Question | Data | Code |
|---|---|---|---|
| **A** | How much does a random photo-level split inflate accuracy compared with a lesion-level split? | HAM10000 splits A2 (random) and B (lesion), tested on the ISIC 2018 test set; nine models using photo + metadata | `scripts/train_part_a.py`, `scripts/analyse_part_a.py` |
| **B** | Does using all photos of a lesion help? Do attention pooling, a consistency loss or photo dropout add anything over averaging? | Swin-S, photos only, HAM10000 + BCN20000 | `scripts/train_multiphoto.py`, `scripts/analyse_part_bc.py` |
| **C** | How does training on HAM10000, BCN20000 or both change accuracy on each test set? | the Part B model, three training sets, three test sets | same scripts (arms `ham_only`, `bcn_only`, `multi_main`) |

GCAF-DermNet, our earlier gated cross-attention fusion network, is one of the nine Part A benchmark models and is ablated in Section 6.3. In this study it is treated as a benchmark, not as a contribution. The original repository of that model (`GCAF-DermNet`) has been replaced by this one.

<p align="center"><img src="docs/architecture.png" width="720" alt="GCAF-DermNet architecture (Part A benchmark model)"></p>

## Repository layout

```
skinlesion/
  config.py          every setting of the paper (tables and sections cited next to each value)
  data.py            HAM10000 splits A2 and B, BCN20000 mapping and lesion split, ISIC 2018, samplers, image cache
  models.py          Part A backbones + metadata, GCAF-DermNet (+ ablations), PanDerm-B, multi-photo model and loss
  engine.py          seeds, EMA, warm-up + cosine schedule, early stopping with resume
  metrics.py         metrics, four-flip test-time augmentation, the three lesion read-outs
  stats.py           lesion bootstrap, paired differences, Holm, sign test, t-interval, Welch test
scripts/
  make_splits.py       writes the split files and checks them against Table 2
  train_part_a.py      one Part A run (model x split x seed)
  train_multiphoto.py  one Part B/C run (arm x seed)
  analyse_part_a.py    Tables 8-10 and the leakage decomposition
  analyse_part_bc.py   Tables 12-19, Supplementary Tables S1-S3
  make_figures.py      Figures 1-5, 7 and 8 (Figure 6: make_fig6_paired_comparisons.py)
  partB_bootstrap_stats.py       Part B/C lesion-level statistics with 10,000 lesion resamples (Tables 12-19, S1-S3)
  make_fig6_paired_comparisons.py  Figure 6, the 36 paired comparisons of Tables 13, 15 and 17
  near_duplicate_check.py        near-duplicate image search, ISIC 2018 test photos against HAM10000 and BCN20000
  dupcheck_sensitivity.py        ISIC 2018 results without the lesions flagged by the near-duplicate search
splits/                split files (partB_splits.csv: Part B/C split of HAM10000 and BCN20000 photos)
paper_results/         result files of the paper (statistics, near-duplicate check)
docs/                  architecture figure and Figure 6
tests/                 unit tests and a synthetic-data generator
```

## Installation

```bash
git clone https://github.com/muazzammuhammad2003/skin-lesion-leakage-study.git
cd skin-lesion-leakage-study
pip install -r requirements.txt
python -m pytest tests -q          # 13 unit tests, no data needed
```

Training needs a CUDA GPU (the paper used single 16 GB NVIDIA T4 GPUs on Kaggle; one Part B run took 63 to 220 minutes). Analysis and figures run on CPU.

## Data

The datasets are not redistributed. Download them from their official sources and cite the original papers.

| Dataset | Used for | Source |
|---|---|---|
| HAM10000 (10,015 photos, `HAM10000_metadata.csv`) | Part A; HAM10000 split B in Parts B and C | [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) |
| BCN20000 (metadata table with image id, lesion id and diagnosis) | Parts B and C | [ISIC Archive](https://www.isic-archive.com) |
| ISIC 2018 Task 3 test set (images + ground-truth file with diagnosis, lesion id and image source) | test only | [ISIC Challenge](https://challenge.isic-archive.com/data/#2018) |

Each dataset can sit in any folder; files are found recursively. The ISIC 2018 test set is never used for training, model selection or tuning.

BCN20000 labels are mapped to the HAM10000 classes as in Table 3 (`BCN_LABEL_MAP` in `skinlesion/config.py`). Squamous cell carcinoma is assigned to akiec as an **approximate** mapping; metastases, scars and unlabelled photos are removed. `make_splits.py` prints the resulting counts next to the paper's (16,843 photos, 4,752 lesions, 3,395 / 678 / 679 lesions per split). If your metadata export names its columns differently, pass `--bcn-csv` and `--bcn-diag-col`.

## Reproducing the paper

**1. Split files** (Table 2, Section 3.4). The split sizes of the real HAM10000 are asserted; a mismatch stops the run.

```bash
python scripts/make_splits.py --ham-dir data/HAM10000 --bcn-dir data/BCN20000 --isic2018-dir data/ISIC2018_Task3_Test
```

**2. Part A**: nine models, two splits, three seeds each (five for Swin-S on split B).

```bash
for model in resnet50 densenet121 efficientnet_b3 efficientnetv2_s convnext_s swin_s gcaf; do
  for split in a2 b; do for seed in 0 1 2; do
    python scripts/train_part_a.py --model $model --split $split --seed $seed \
        --ham-dir data/HAM10000 --isic2018-dir data/ISIC2018_Task3_Test
  done; done
done
# PanDerm-B (weights from the PanDerm authors), 224 px; split B also at 384 px with 2 seeds
python scripts/train_part_a.py --model panderm_b --split b --seed 0 --img-size 384 --panderm-weights path/to/panderm_b.pth ...
# GCAF ablation (Table 11), split B
python scripts/train_part_a.py --model gcaf_fixed_gate --split b --seed 0 ...
python scripts/train_part_a.py --model gcaf_mean_attention --split b --seed 0 ...
```

**3. Parts B and C**: the arms of Table 7.

```bash
for seed in 0 1 2 3 4; do for arm in multi_main single_main; do
  python scripts/train_multiphoto.py --arm $arm --seed $seed --ham-dir data/HAM10000 \
      --bcn-dir data/BCN20000 --isic2018-dir data/ISIC2018_Task3_Test
done; done
for seed in 0 1; do for arm in no_consistency no_dropout; do ...; done; done      # ablations, 2 seeds
for seed in 0 1 2; do for arm in ham_only bcn_only; do ...; done; done           # Part C, 3 seeds
```

Each run saves, for the HAM10000 (split B) test lesions, the BCN20000 test lesions and the ISIC 2018 test set, the per-lesion probabilities of the three read-outs (`one`: a fixed random photo, `avg`: mean of the photo-head probabilities, `att`: attention head) under `predictions/part_bc/<arm>/seed<k>/<test>.csv`, plus per-photo probabilities. These files are all the analysis needs.

**4. Tables and statistics**

```bash
python scripts/analyse_part_a.py     # Tables 8-10, across-model t-interval and sign test, descriptive leakage decomposition
python scripts/analyse_part_bc.py    # Tables 12-19, S1-S3, Holm over the 36-comparison family, Welch test across seeds
```

Statistics follow Section 5: the resampling unit is the test lesion (10,000 bootstrap samples, all photos of a drawn lesion stay together); each arm's metric inside a bootstrap sample is the mean over its own seeds; paired comparisons use the same resampled lesions; Holm correction covers one family of 36 accuracy comparisons (15 in Table 13, 12 in Table 15, 9 in Table 17), with macro F1 corrected separately.

The published Part B/C numbers were computed with `scripts/partB_bootstrap_stats.py` (files in `paper_results/stats/`).

**5. Figures**

```bash
python scripts/make_figures.py --out figures \
    --seeds results/part_bc/seeds.csv --predictions results/part_bc/final_model_predictions.csv
```

Without the two optional files the script redraws the figures from the numbers in the manuscript tables.

Figure 6 is drawn by `python scripts/make_fig6_paired_comparisons.py .` from `paper_results/stats/`.

## Statistics with 10,000 resamples and near-duplicate check

| Script | What it does | Paper section |
|---|---|---|
| `scripts/partB_bootstrap_stats.py` | Part B/C lesion-level statistics with 10,000 lesion resamples: confidence intervals, paired differences, Holm-adjusted p, per-class metrics, and the six-model naive leaked vs non-leaked comparison | Section 5; Tables 12-19; Supplementary Tables S1-S3 |
| `scripts/make_fig6_paired_comparisons.py` | Figure 6: all 36 paired comparisons of Tables 13, 15 and 17 | Figure 6 |
| `scripts/near_duplicate_check.py` | Near-duplicate search of the ISIC 2018 Task 3 test photos against HAM10000 and BCN20000 (pHash <= 8 and dHash <= 10 of 64 bits; horizontal and vertical flips of the ISIC photo included). Runs from the command line or pasted into a Kaggle/Colab cell | Section 3.5 |
| `scripts/dupcheck_sensitivity.py` | ISIC 2018 accuracy and paired differences without the lesions flagged by the near-duplicate search | Sections 3.5 and 8.2; Supplementary Table S4 |

Result files:

| Folder / file | Content |
|---|---|
| `paper_results/stats/` | output of `partB_bootstrap_stats.py` (`partB_bootstrap_CI_per_arm.csv`, `partB_paired_comparisons.csv`, `partB_perclass_metrics.csv`) and the Part A per-seed accuracies it reads (`leakage_per_seed.csv`) |
| `paper_results/near_duplicate_check/kaggle_output/` | raw output of `near_duplicate_check.py`: candidate pairs, flagged ISIC images, summary |
| `paper_results/near_duplicate_check/analysis/` | output of `dupcheck_sensitivity.py` |
| `splits/partB_splits.csv` | Part B/C split file (`src, image_id, lesion, dx, split`) |
| `splits/ham10000_splits_A2_B.csv` | HAM10000 splits A2 (random, by photo) and B (by lesion), Table 2 (`image_id, lesion_id, dx, splitA2, splitB`) |
| `docs/fig6_paired_comparisons.png` | Figure 6 |

The scripts read, from a folder `ROOT` (default: the repository root), the saved per-lesion predictions in `paper_results/predictions/` and the ISIC 2018 ground-truth file, which you download yourself:

```
ROOT/
  paper_results/predictions/{main,base,hamonly,bcnonly,nocons,nodrop}_s{seed}_{ham_test,bcn_test,isic2018}.npz   per-lesion predictions (saved with the paper)
  audit/ISIC2018_Task3_Test_GroundTruth.csv     ISIC 2018 Task 3 test ground truth (from the ISIC challenge site)
```

```bash
pip install numpy pandas matplotlib imagehash pillow
python scripts/partB_bootstrap_stats.py .                 # writes ROOT/paper_results/stats/*.csv
python scripts/make_fig6_paired_comparisons.py .       # writes ROOT/docs/fig6_paired_comparisons.png
python scripts/near_duplicate_check.py --ham data/HAM10000 --bcn data/BCN20000 --isic data/ISIC2018_Task3_Test \
       --gt data/ISIC2018_Task3_Test/ISIC2018_Task3_Test_GroundTruth.csv     # 10-30 min on CPU; writes paper_results/near_duplicate_check/kaggle_output/
python scripts/dupcheck_sensitivity.py --root .        # reads the candidate pairs above, writes paper_results/near_duplicate_check/analysis/
```

The bootstrap uses random seed 20261209, so the outputs reproduce to within 0.0001 (small floating-point differences between machines). `make_fig6_paired_comparisons.py` redraws Figure 6; fonts may differ slightly from the manuscript copy.

Near-duplicate search, main results: 568 candidate pairs; 108 ISIC 2018 photos had a candidate in the training or validation partitions, marking 95 of the 1,222 test lesions (92 of 906 HAM10000-source lesions, 3 of 316 external lesions). Candidates were not checked by eye; diagnosis agreement within pairs was 77% against 44% expected by chance. Without the 95 flagged lesions, no Part B or C arm changed its ISIC 2018 accuracy by more than 0.5 points. The ISIC 2018 ground truth lists 1,512 images; `ISIC_0035068` was not in the image data used, so 1,511 photos were analysed.

## What the code does, in one place

* **Splits.** A2: by photo, 70 / 15 / 15 %, stratified by class, seed 42. B: `StratifiedGroupKFold`, 7 folds grouped by lesion, seed 11, fold 0 = test, fold 1 = validation. BCN20000 uses the procedure of split B.
* **Part A recipe (Table 5).** 384 px photo + metadata branch (sex and body site one-hot, age / 100 with median imputation and an age-missing flag, metadata zeroed for 10% of training samples); AdamW, weight decay 0.05, new-layer lr 5e-4, backbone lr 1e-4 (CNNs), 5e-5 (ConvNeXt), 3e-5 (transformers); linear warm-up then cosine decay; up to 25 epochs, at least 10, early stopping on validation macro F1 (patience 6); batch 16; label smoothing 0.1; dropout 0.3; EMA 0.999; square-root class-balanced sampling; four-flip TTA. GCAF-DermNet: up to 20 epochs, at least 8, patience 5, batch 12.
* **Part B model (Section 4.2).** Swin-S at 384 px (`swin_small_patch4_window7_224.ms_in22k_ft_in1k`, window size 12), a photo head, gated attention pooling (`tanh(V f) * sigmoid(U f)`, softmax over the photos of a lesion) and a lesion head. Loss `CE(lesion head) + 0.5 mean_i CE(p_i) + lambda mean_i KL(p_i || p_bar)` with lambda = 0.5 for lesions with two or more photos, label smoothing 0.1. AdamW (backbone 3e-5, new layers 5e-4, weight decay 0.05), dropout 0.3, drop-path 0.2, EMA 0.999, gradient clipping 1.0, mixed precision, up to 20 epochs (at least 8, patience 5). During training each sampled lesion contributes k photos, k random in 1..min(n, 4) (photo dropout), a step holds up to 16 photos, lesions are drawn with square-root class weights. At test time every photo is used with four-flip TTA on the features.
* **Read-outs.** One photo (fixed random generator, seed 0, the same photo for every model), simple average, attention. Every lesion-level result states its read-out.

## Settings the paper does not state

These are implementation choices, marked `UNSPECIFIED` in `skinlesion/config.py` or in the code. Please compare them with the original runs before quoting numbers from this code.

* timm weight tags of the Part A backbones other than Swin-S, and drop-path / gradient-clip / warm-up length in Part A;
* the hidden size of the attention layer (256), the length of the warm-up (1 epoch), colour-jitter strengths;
* an epoch of Part B/C training is `ceil(training photos / 16)` steps, and the class weights for lesion sampling are counted over lesions;
* validation macro F1 for early stopping is read from the attention head (multi-photo arms) or from the simple average (single-photo arm);
* the single-photo arm is trained with the photo head only (no lesion head, no consistency term);
* photos are resized to a square (bicubic) without preserving the aspect ratio;
* age fill value 55 years; the body-site grouping of `HAM_SITE`.

## Not included

* **FM6** (AbuAlkebash et al.) is not re-implemented here. Its predictions can be added to `predictions/part_a/fm6/split_<a2|b>/seed<k>/<ham_test|isic2018>.csv` (columns `image_id, lesion_id, y, p_akiec ... p_vasc`) and `analyse_part_a.py` will include it.
* **PanDerm-B** needs the weights from its authors. `PanDermB` builds a ViT-B/16 with fixed sine-cosine position embeddings and prints the missing and unexpected checkpoint keys; check them against the authors' release before training.
* No SCC-excluded sensitivity analysis was run in the paper (Section 3.4); none is included.

## Testing

`python -m pytest tests -q` checks the statistics (Holm, sign test, Welch, bootstrap metrics against scikit-learn), the loss, the lesion sampler and the A2 split sizes of Table 2. `tests/make_synthetic_data.py` writes tiny random-image stand-ins for the three datasets; with `SKINLESION_STRICT_SPLITS=0` every script runs end to end on them (small backbone, `--no-pretrained --img-size 64 --epochs 2`). Numbers from synthetic data mean nothing. The results in the paper were produced with earlier Kaggle/Colab versions of this code. The code in `skinlesion/` and `scripts/` implements the same methods (same splits, recipe and statistics); it is tested on synthetic data but has not yet been re-run end-to-end on the real datasets. The statistics in `paper_results/` can be reproduced (to within 0.0001) from the saved predictions with `scripts/partB_bootstrap_stats.py`.

## Citation and licences

When using the datasets, please cite their original publications:

* Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci Data. 2018;5:180161.
* Combalia M, Codella NCF, Rotemberg V, et al. BCN20000: dermoscopic lesions in the wild. arXiv:1908.02288. 2019.
* Codella N, Rotemberg V, Tschandl P, et al. Skin lesion analysis toward melanoma detection 2018: a challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1902.03368. 2019.

Code: MIT License (see `LICENSE`). The datasets have their own licences (HAM10000, BCN20000 and ISIC data: CC BY-NC 4.0).
