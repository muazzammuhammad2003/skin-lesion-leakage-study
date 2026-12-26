"""Settings of the study, as used in the training runs (see original_runs/).

Table and section numbers refer to the paper; S1 and S2 are the supplementary tables with the training settings.
"""

# --------------------------------------------------------------------------- classes
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
MEL = CLASS_INDEX['mel']
N_CLASSES = len(CLASSES)

IMG_SIZE = 384

# --------------------------------------------------------------------------- splits (Sections 2.3 and 2.4)
SPLIT_A2 = dict(seed=42, fractions=(0.70, 0.15, 0.15),
                sizes=dict(train=7010, val=1502, test=1503))           # Table 2
SPLIT_B = dict(n_splits=7, seed=11, test_fold=0, val_fold=1,
               sizes=dict(train=7149, val=1423, test=1443))            # Table 2
BCN_LESION_SPLIT = dict(n_splits=7, seed=11, test_fold=0, val_fold=1,
                        lesions=dict(train=3395, val=678, test=679))   # Section 2.4
BCN_EXPECTED = dict(photos=16843, lesions=4752)                        # Table 1
ISIC2018_EXPECTED = dict(photos=1511, lesions=1222)                    # Table 1

# --------------------------------------------------------------------------- metadata of Part A (Table S1)
# Sex and body site (the raw `localization` values of HAM10000) one-hot, 'unknown' for missing; age / 100 with the
# median age of HAM10000 for missing values; an age-missing flag. The columns are taken from HAM10000.
META_DROP = 0.10                    # the metadata branch is zeroed for 10% of the training samples
META_OUT = 128                      # units of the metadata branch: 64 -> 128 (GCAF-DermNet: 64 -> 64)

# --------------------------------------------------------------------------- augmentation (Table S2)
AUG = dict(crop_scale=(0.7, 1.0), crop_ratio=(0.9, 1.1), rotation=30, rotation_p=0.5,
           jitter_p=0.5, jitter=(0.2, 0.3, 0.1, 0.02), blur_kernel=5, blur_sigma=(0.1, 1.0), blur_p=0.3)

# --------------------------------------------------------------------------- Part A (Table S1)
PART_A_MODELS = {
    'resnet50':    dict(timm='resnet50.a1_in1k',                               lr=1e-4, drop_path=0.05),
    'densenet121': dict(timm='densenet121.tv_in1k',                            lr=1e-4, drop_path=None),
    'effb3':       dict(timm='efficientnet_b3.ra2_in1k',                       lr=1e-4, drop_path=0.2),
    'effv2s':      dict(timm='tf_efficientnetv2_s.in21k_ft_in1k',              lr=1e-4, drop_path=0.2),
    'convnext_s':  dict(timm='convnext_small.fb_in22k_ft_in1k_384',            lr=5e-5, drop_path=0.2),
    'swin_s':      dict(timm='swin_small_patch4_window7_224.ms_in22k_ft_in1k', lr=3e-5, drop_path=0.2),
}
PART_A_RECIPE = dict(
    batch_size=16, epochs=25, min_epochs=10, patience=6, warmup_epochs=1,
    lr_new=5e-4, weight_decay=0.05, label_smoothing=0.1, dropout=0.3, ema_decay=0.999,
    sampling_power=0.5,             # square-root class-balanced sampling
    grad_clip=None,                 # no gradient clipping
    seeds=(0, 1, 2), swin_s_split_b_seeds=(0, 1, 2, 3, 4),
)
GCAF = dict(                        # GCAF-DermNet keeps its own settings
    cnn=dict(timm='tf_efficientnetv2_s.in21k_ft_in1k', lr=1e-4, size=384, drop_path=0.2),
    vit=dict(timm='vit_small_patch16_384.augreg_in21k_ft_in1k', lr=3e-5, size=384, drop_path=0.1),
    d=256, heads=4, dropout=0.3, meta_out=64, aux_weight=0.3,
    batch_size=12, epochs=20, min_epochs=8, patience=5, grad_clip=1.0,
)

# --------------------------------------------------------------------------- Parts B and C (Table S2)
PART_B_RECIPE = dict(
    backbone='swin_small_patch4_window7_224.ms_in22k_ft_in1k', img_size=384, window_size=12,
    lr_backbone=3e-5, lr_new=5e-4, weight_decay=0.05, dropout=0.3, drop_path=0.2,
    ema_decay=0.999, grad_clip=1.0, label_smoothing=0.1,
    epochs=20, min_epochs=8, patience=5, warmup_epochs=1,
    photos_per_step=16, max_photos_per_lesion=4, sampling_power=0.5,
    photo_head_weight=0.5, attn_dim=128,
)
# The six arms (Table 5). The names are those of the files in paper_results/predictions/.
# k: photos per lesion in a training step; lam: weight of the consistency loss; select: read-out whose lesion-level macro F1
# on the validation lesions chooses the checkpoint. All arms train the photo head and the lesion head.
ARMS = {
    'main':    dict(k='1-4',  lam=0.5, datasets=('ham', 'bcn'), seeds=(0, 1, 2, 3, 4), select='attn'),   # multi-photo model
    'base':    dict(k='1',    lam=0.0, datasets=('ham', 'bcn'), seeds=(0, 1, 2, 3, 4), select='avg'),    # single-photo model
    'nocons':  dict(k='1-4',  lam=0.0, datasets=('ham', 'bcn'), seeds=(0, 1), select='attn'),            # no consistency loss
    'nodrop':  dict(k='all4', lam=0.5, datasets=('ham', 'bcn'), seeds=(0, 1), select='attn'),            # no photo dropout
    'hamonly': dict(k='1-4',  lam=0.5, datasets=('ham',),       seeds=(0, 1, 2), select='attn'),
    'bcnonly': dict(k='1-4',  lam=0.5, datasets=('bcn',),       seeds=(0, 1, 2), select='attn'),
}
