# Training scripts as run

These are the scripts that produced the results of the paper, unchanged, as they were run on Kaggle and Google Colab (single NVIDIA T4 GPUs). The settings at the top of a script (model, split, seeds) were changed between sessions; a finished run is skipped when a script is started again. The paths are those of Kaggle and Colab. For a version with command-line arguments use `scripts/train_part_a.py` and `scripts/train_multiphoto.py`.

"Split A2" is the random photo split and "split B" the lesion split of HAM10000 (Table 2 of the paper).

| Script | Runs used in the paper |
|---|---|
| `01_fm6_training_base_v1_v2_v3_v4.py` | FM6, basis of scripts 02, 03 and 29. The paper uses version `v4` (metadata branch, EMA, at least 12 epochs) |
| `02_fm6_v4_splitB_seed1.py`, `03_fm6_v4_splitB_seed2.py` | FM6, split B, seeds 1 and 2 |
| `08_single_backbone_effv2s_384.py` | EfficientNetV2-S, split B |
| `09_single_backbone_convnext_s_384.py` | ConvNeXt-S, split B, seed 0 |
| `10_`, `11_`, `12_gcaf_dermnet_ham_only_seed*.py` | GCAF-DermNet, split B, seeds 0, 1 and 2 |
| `27_phase3a_leakage_benchmark.py` | Part A: ResNet-50, DenseNet-121, EfficientNet-B3 and Swin-S on both splits; the other runs of EfficientNetV2-S and ConvNeXt-S |
| `28_phase3a_external_for_old_runs.py` | ISIC 2018 predictions of the split B runs of scripts 08 and 09 (no training) |
| `29_phase3a_fm6_random_split.py` | FM6, split A2 (seeds 0-2) and split B (seed 0) |
| `30_phase3a_gcaf_random_split.py` | GCAF-DermNet, split A2; ISIC 2018 predictions of the split B runs |
| `31_phase3b_panderm_check_linear_probe.py` | check that the PanDerm_Base weights load correctly, with a linear probe; not part of the benchmark |
| `32_phase3b_panderm_finetune_benchmark.py` | PanDerm-B, 224 px (both splits) and 384 px (split B) |
| `33_gcaf_ablation_gate_crossattn.py` | GCAF ablation: gate fixed at 50/50, no cross-attention |
| `34_phase3b_multiphoto_lesion_model.py` | all runs of Parts B and C: `main`, `base`, `nocons`, `nodrop`, `hamonly`, `bcnonly` |
| `35_phase3b_control_runs_size_matched_no_scc.py` | the two control settings of Part C: `size` (`MODE = 'size'`) and `noscc` (`MODE = 'noscc'`), seeds 0-2, settings of `main` |

Settings of script 34 for the arms of Table 5:

| Arm | `P_MAX` | `PHOTO_DROP` | `LOSS_CONS` | `TRAIN_ON` | Seeds |
|---|---|---|---|---|---|
| `main` (multi-photo model) | 4 | True | 0.5 | `ham+bcn` | 0-4 |
| `base` (single-photo model) | 1 | False | 0 | `ham+bcn` | 0-4 |
| `nocons` (no consistency loss) | 4 | True | 0 | `ham+bcn` | 0, 1 |
| `nodrop` (no photo dropout) | 4 | False | 0.5 | `ham+bcn` | 0, 1 |
| `hamonly` | 4 | True | 0.5 | `ham` | 0-2 |
| `bcnonly` | 4 | True | 0.5 | `bcn` | 0-2 |

The per-run settings and metrics are in `paper_results/run_metrics/`, the predictions in `paper_results/predictions/`, `predictions_val/` and `predictions_partA/`. DenseNet-121 (both splits) and ConvNeXt-S (split A2) have no per-photo files here; their logged metrics are in `paper_results/predictions_partA/logged_metrics.csv`.

PanDerm: the model code and weights belong to its authors (licence CC BY-NC-ND 4.0) and are downloaded by scripts 31 and 32; fine-tuned weights are not shared.
