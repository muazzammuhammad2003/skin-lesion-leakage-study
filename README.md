[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25664321.svg)](https://doi.org/10.5281/zenodo.25664321)

# Beyond Model Architecture: data leakage, multi-image lesion diagnosis and cross-dataset training in skin lesion classification

Code, split files, predictions and statistics for the paper

> Muhammad Muazzam and Farman Ali. *Beyond Model Architecture: The Effects of Data Leakage, Multi-Image Lesion Diagnosis and Cross-Dataset Training on Skin Lesion Classification.* Department of Computer Science, Bahria University Islamabad Campus, Pakistan. (Citation details will be added on publication.)

The paper is a controlled study of seven-class dermoscopic classification (akiec, bcc, bkl, df, mel, nv, vasc) with fixed split files, model selection on validation data only and lesion-level bootstrap confidence intervals. It has three parts:

| Part | Question | Data | Training script |
|---|---|---|---|
| **A** | How much does a random photo split inflate accuracy compared with a lesion split? | HAM10000, splits A2 (random, by photo) and B (by lesion), tested on the ISIC 2018 test set; nine models using photo + metadata | `scripts/train_part_a.py` |
| **B** | Does using all photos of a lesion help? Do attention pooling, a consistency loss or photo dropout add anything to averaging? | Swin-S, photos only, HAM10000 + BCN20000 | `scripts/train_multiphoto.py` |
| **C** | How does training on HAM10000, BCN20000 or both change accuracy on each test set? | the Part B model, three training sets, three test sets | `scripts/train_multiphoto.py` (arms `hamonly`, `bcnonly`, `main`); control settings `size` and `noscc`: `original_runs/35_phase3b_control_runs_size_matched_no_scc.py` |

All tables with statistics and all figures of the paper can be reproduced from the saved predictions in this repository, on a CPU and without any image.

## Repository layout

```
original_runs/         the training scripts as they were run on Kaggle and Colab; README.md says which run each one produced
skinlesion/            the same methods as a Python package
  config.py              all settings (table and section of the paper next to each value)
  data.py                HAM10000 splits A2 and B, BCN20000 class mapping and split, ISIC 2018, image cache, samplers
  models.py              Part A backbones + metadata, GCAF-DermNet and its two ablations, multi-photo model and loss
  engine.py              seeds, EMA, warm-up + cosine schedule, early stopping with resume
  metrics.py             metrics, four-flip test-time augmentation, lesion read-outs
  stats.py               lesion bootstrap, paired differences, Holm correction
scripts/               training, statistics and figures (see below)
splits/                split files
paper_results/         predictions, run metrics and statistics of the paper
figures/               Figures 1-8 (400 dpi)
docs/architecture.png  architecture of GCAF-DermNet, one of the nine Part A models
tests/                 unit tests and a generator of small synthetic datasets
```

## Installation

```bash
git clone https://github.com/muazzammuhammad2003/skin-lesion-leakage-study.git
cd skin-lesion-leakage-study
pip install -r requirements.txt
python -m pytest tests -q          # 25 tests, no images needed
```

## Statistics and figures from the saved predictions

```bash
python scripts/partA_lesion_bootstrap.py .       # Part A
python scripts/partB_bootstrap_stats.py .        # Parts B and C, main tables
python scripts/partB_robustness.py .             # Parts B and C, robustness checks (needs the output of the line above)
python scripts/partC_subgroups.py .              # ISIC 2018 by source, SCC, class mix, melanoma operating points
python scripts/partC_control_runs.py .           # size-matched training set and training without SCC
python scripts/dupcheck_sensitivity.py --root .  # ISIC 2018 without the lesions flagged by the near-duplicate search
python scripts/make_figures.py --root . --out figures
```

The scripts take a few minutes in total. They use the random seed 20261209 and reproduce the files in `paper_results/stats/`; small floating-point differences between machines are possible.

| Script | Result files in `paper_results/stats/` | Tables of the paper |
|---|---|---|
| `partA_lesion_bootstrap.py` | `partA_metrics_per_model.csv` | 6, S7 |
| | `partA_gap_decomposition.csv` | 7, S8 |
| | `leakage_per_seed.csv`, `partA_photos_in_both_tests.csv`, `partA_backbone_range.csv` | Sections 4.2 and 4.3 |
| `partB_bootstrap_stats.py` | `partB_bootstrap_CI_per_arm.csv` | 8, 10, 15, S10, S20 |
| | `partB_paired_comparisons.csv` | 9, 11, S5, S6 |
| | `partB_perclass_metrics.csv` | 16, S21 |
| | `partB_seed_sd.csv` | S12 |
| `partB_robustness.py` | `partBC_training_volume.csv` | 5, S3 |
| | `partB_seed_lesion_bootstrap.csv` | S4 |
| | `partB_one_photo_draws.csv` | S11 |
| | `partB_holm_families.csv`, `partB_attention_weights.csv` | Sections 3.6 and 4.4 |
| `partC_subgroups.py` | `bcn_gap_by_class.csv` | 13 |
| | `isic2018_gain_by_source.csv`, `isic2018_recall_by_source.csv` | 14, S18 |
| | `melanoma_operating_points.csv` | 15 |
| | `class_mix_standardised.csv` | S14 |
| | `bcn_scc_sensitivity.csv`, `bcn_akiec_subtype_predictions.csv` | S15, S16 |
| `partC_control_runs.py` | `partC_control_arms.csv`, `partC_control_differences.csv` | 12, S13, S17 |
| `dupcheck_sensitivity.py` | `paper_results/near_duplicate_check/analysis/` | S19 |
| `lesion_metadata_summary.py` (needs two public metadata files, see Data) | `lesion_metadata_summary.csv`, `isic2018_diagnosis_confirmation.csv` | S22; Section 2.5 |

**Method.** The resampling unit is the test lesion: 10,000 bootstrap samples, all photos of a drawn lesion stay together. Inside a sample, the metric of an arm is the mean over its training seeds. Paired comparisons use the same resampled lesions. The comparisons with the two control settings are exploratory and outside the Holm families. Holm correction covers one family of 39 accuracy comparisons (15 read-out and training-mode comparisons, 12 between training datasets, 12 ablations); the 39 macro-F1 comparisons form a second family. `partB_robustness.py` also resamples training seeds and lesions together. The one-photo baseline is the expected accuracy of one randomly chosen photo: for each lesion, the share of its photos that are classified correctly.

## Files with predictions

| Folder | Content |
|---|---|
| `paper_results/predictions/{arm}_s{seed}_{ham_test,bcn_test,isic2018}.npz` | Parts B and C, test sets |
| `paper_results/predictions_val/{arm}_s{seed}_val.npz` | Parts B and C, validation lesions of the training dataset(s) |
| `paper_results/run_metrics/{arm}_s{seed}.json` | settings, epochs and metrics of each run |
| `paper_results/predictions_partA/{model}_{A2,B}_s{seed}.npz` | Part A: `P_test` (test set of the split) and `P_isic2018`, photos x 7 classes; the rows are listed in `row_order.csv` |
| `paper_results/predictions_partA/logged_metrics.csv` | metrics from the training log for DenseNet-121 (both splits) and ConvNeXt-S (split A2), for which no per-photo file is available |
| `paper_results/near_duplicate_check/kaggle_output/` | output of the near-duplicate search |

Arms: `main` multi-photo model, `base` single-photo model, `nocons` no consistency loss, `nodrop` no photo dropout, `hamonly` and `bcnonly` one training dataset, `size` both datasets with a training set of the size of HAM10000, `noscc` both datasets without squamous cell carcinoma in training and validation (Table 5). The class order is akiec, bcc, bkl, df, mel, nv, vasc.

Arrays in the Part B and C files: `keys` (lesion), `y` (class), `n_photos`; per lesion `P_avg` (simple average), `P_attn` (attention head), `P_first` (one photo drawn with a fixed generator), `P_max` (maximum over photos), `P_vote` (majority vote), `disagree` (mean KL divergence between the photo predictions and their average); per photo `P_photo`, `photo_lesion` (row of the lesion), `photo_index` (position in the image table of the run), `attn_weight`, `y_photo`.

## Split files

| File | Columns | Content |
|---|---|---|
| `splits/ham10000_splits_A2_B.csv` | `image_id, lesion_id, dx, splitA2, splitB` | HAM10000 splits of Part A (Table 2) |
| `splits/partB_splits.csv` | `src, image_id, lesion, dx, split` | Parts B and C: HAM10000 (split B), BCN20000 and ISIC 2018 photos |
| `splits/isic2018_test_images.csv` | `image_id, lesion, dx, source` | the 1,511 ISIC 2018 test photos used, with image source |
| `splits/bcn20000_akiec_subtypes.csv` | `image_id, lesion, split, subtype` | actinic keratosis (AK) or squamous cell carcinoma (SCC), for the BCN20000 photos in the class akiec |
| `splits/size_matched_train_s{0,1,2}.csv` | `src, image_id, lesion, dx` | training photos of the `size` runs, one subset per seed (2,668 lesions from each dataset, 7,149 photos) |

## Data

The images are not redistributed. Download them from their official sources and cite the original papers.

| Dataset | Used for | Source |
|---|---|---|
| HAM10000 (10,015 photos, `HAM10000_metadata.csv`) | Part A; split B also in Parts B and C | [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) |
| BCN20000 (photos and metadata table with image id, lesion id and diagnosis) | Parts B and C | [ISIC Archive](https://www.isic-archive.com) |
| ISIC 2018 Task 3 test set (images + ground truth with diagnosis, lesion id and image source) | test only | [ISIC Challenge](https://challenge.isic-archive.com/data/#2018) |

Each dataset can sit in any folder; files are found recursively. The ISIC 2018 test set is never used for training, model selection or tuning. The ground truth lists 1,512 images; `ISIC_0035068` was not in the image data used, so 1,511 photos were analysed.

BCN20000 labels are mapped to the seven HAM10000 classes as in Table 3 (`bcn_class` in `skinlesion/data.py`). Squamous cell carcinoma is assigned to akiec, which is an approximate mapping; metastases, scars and photos without a usable label are removed. This leaves 16,843 photos of 4,752 lesions (3,395 / 678 / 679 lesions in training, validation and test).

```bash
# recreate the split files from the raw datasets and compare them with splits/ (written to splits_check/)
python scripts/make_splits.py --ham-dir data/HAM10000 --bcn-dir data/BCN20000 --isic2018-dir data/ISIC2018_Task3_Test
# recreate the AK/SCC subtypes from the ISIC Archive metadata table of BCN20000
python scripts/bcn_akiec_subtypes.py --bcn-csv data/BCN20000/metadata_bcn20000.csv --out splits_check/bcn20000_akiec_subtypes.csv
# age, sex and type of diagnosis confirmation of the lesions
python scripts/lesion_metadata_summary.py --isic2019-meta data/ISIC2019/ISIC_2019_Training_Metadata.csv \
    --isic2018-gt data/ISIC2018_Task3_Test/ISIC2018_Task3_Test_GroundTruth.csv
```

## Training

Training needs a CUDA GPU. The runs of the paper used single 16 GB NVIDIA T4 GPUs; one Part B or C run took 60 to 220 minutes.

```bash
# Part A: 3 seeds per model and split; swin_s on split B with seeds 0-4
for model in resnet50 densenet121 effb3 effv2s convnext_s swin_s gcaf; do
  for split in A2 B; do for seed in 0 1 2; do
    python scripts/train_part_a.py --model $model --split $split --seed $seed \
        --ham-dir data/HAM10000 --isic2018-dir data/ISIC2018_Task3_Test
  done; done
done
# GCAF-DermNet ablations (Table S9): --model gcaf_fixed_gate and --model gcaf_no_xattn, --split B, seeds 0-2

# Parts B and C (Table 5): main and base with seeds 0-4, hamonly and bcnonly with seeds 0-2, nocons and nodrop with seeds 0-1
# control settings (size, noscc; seeds 0-2): original_runs/35_phase3b_control_runs_size_matched_no_scc.py, MODE = 'size' or 'noscc'
python scripts/train_multiphoto.py --arm main --seed 0 --ham-dir data/HAM10000 --bcn-dir data/BCN20000 \
    --isic2018-dir data/ISIC2018_Task3_Test
```

An interrupted run continues from its last epoch when it is started again. New predictions go to `retrained/paper_results/`, apart from the published ones and in the same layout, so the statistics scripts can read them after all runs of Table 5 are finished:

```bash
cp -r splits retrained/
python scripts/partB_bootstrap_stats.py retrained
```

FM6 (AbuAlkebash et al.) and PanDerm-B are trained by `original_runs/29_phase3a_fm6_random_split.py` and `original_runs/32_phase3b_panderm_finetune_benchmark.py`. PanDerm-B needs the code and weights of its authors (licence CC BY-NC-ND 4.0).

**Settings in short.** Part A: 384 px, photo + metadata (sex and body site one-hot, age / 100 with an age-missing flag; the metadata branch is zeroed for 10% of the training samples), AdamW, warm-up + cosine decay, up to 25 epochs, early stopping on validation macro F1, label smoothing 0.1, EMA 0.999, square-root class-balanced sampling, four-flip test-time augmentation. Parts B and C: Swin-S at 384 px, photo head, gated attention pooling with 128 hidden units and lesion head; loss = CE(lesion head) + 0.5 CE(photo head) + 0.5 KL(photo || lesion mean); each sampled lesion contributes a random number of 1 to min(n, 4) photos; all photos are used at test time. All settings are in `skinlesion/config.py` and in Tables S1 and S2.

## Near-duplicate search

`scripts/near_duplicate_check.py` compares the ISIC 2018 test photos with the HAM10000 and BCN20000 photos by two 64-bit image hashes (pHash distance at most 8 and dHash distance at most 10; horizontal and vertical flips of the ISIC photo included). It runs on a CPU in 10 to 30 minutes, from the command line or pasted into a notebook cell:

```bash
python scripts/near_duplicate_check.py --ham data/HAM10000 --bcn data/BCN20000 --isic data/ISIC2018_Task3_Test \
    --gt data/ISIC2018_Task3_Test/ISIC2018_Task3_Test_GroundTruth.csv --bcn_keep splits/partB_splits.csv
```

Result: 568 candidate pairs. 108 ISIC 2018 photos had a candidate in the training or validation partitions, which marks 95 of the 1,222 test lesions (92 of 906 from the HAM10000 sources, 3 of 316 external). The candidates were not checked by eye. The two photos of a pair have the same diagnosis in 77% of the pairs, and 76% would be expected by chance from the class mix of the paired photos, so most candidates are probably different lesions that look alike. Without the 95 lesions, no Part B or C arm changes its ISIC 2018 accuracy by more than 0.5 points.

## Tests

`python -m pytest tests -q` compares the statistics in `skinlesion/stats.py` with scikit-learn and with the published result files, and checks the split sizes of Table 2, the class mapping, the metadata encoding, the lesion sampler (including the number of steps per epoch of the runs in the paper), the loss and the model shapes.

`tests/make_synthetic_data.py` writes tiny random-image stand-ins for the three datasets. With `SKINLESION_STRICT_SPLITS=0` the training scripts run on them end to end (`--no-pretrained --img-size 64 --epochs 2`). Numbers from synthetic data mean nothing.

The results of the paper come from the scripts in `original_runs/`. The code in `skinlesion/`, `scripts/train_part_a.py` and `scripts/train_multiphoto.py` implements the same methods with the same settings. It has been tested on synthetic data only and has not been re-run on the real datasets.

## Not included

* images of the three datasets;
* model weights;
* per-photo predictions of DenseNet-121 (both splits) and ConvNeXt-S (split A2); their logged metrics are given;
* fine-tuned PanDerm-B weights, because of the licence of PanDerm.

## Citation and licences

When using the datasets, please cite their original publications:

* Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci Data. 2018;5:180161.
* Hernández-Pérez C, Combalia M, Podlipnik S, et al. BCN20000: dermoscopic lesions in the wild. Sci Data. 2024;11:641.
* Codella N, Rotemberg V, Tschandl P, et al. Skin lesion analysis toward melanoma detection 2018: a challenge hosted by the International Skin Imaging Collaboration (ISIC). arXiv:1902.03368. 2019.

Code: MIT License (see `LICENSE`). The datasets have their own licences (HAM10000, BCN20000 and ISIC data: CC BY-NC 4.0).
