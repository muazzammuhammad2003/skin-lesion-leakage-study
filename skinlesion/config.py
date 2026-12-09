"""Settings of the study, copied from the manuscript.

Every value that the paper states is given here with the table or section it comes
from. A value marked ``UNSPECIFIED`` is a choice that the paper does not state; the
value used here is the implementation default and should be checked against the
authors' original runs before results are compared with the paper.
"""

# --------------------------------------------------------------------------- classes
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
MEL = CLASS_INDEX['mel']
N_CLASSES = len(CLASSES)

IMG_SIZE = 384                      # Part A shared recipe (Table 5) and Parts B/C (Section 4.2)

# --------------------------------------------------------------------------- splits (Section 3.3, 3.4)
SPLIT_A2 = dict(seed=42, fractions=(0.70, 0.15, 0.15),
                sizes=dict(train=7010, val=1502, test=1503))           # Table 2
SPLIT_B = dict(n_splits=7, seed=11, test_fold=0, val_fold=1,
               sizes=dict(train=7149, val=1423, test=1443))            # Table 2
BCN_LESION_SPLIT = dict(n_splits=7, seed=11, test_fold=0, val_fold=1,
                        lesions=dict(train=3395, val=678, test=679))   # Section 3.4
BCN_EXPECTED = dict(photos=16843, lesions=4752)                        # Table 1
ISIC2018_EXPECTED = dict(photos=1511, lesions=1222)                    # Table 1

# BCN20000 diagnosis -> HAM10000 class (Table 3). Anything not listed is removed
# (melanoma metastasis, scar, no label). SCC -> akiec is an approximate mapping.
BCN_LABEL_MAP = {
    'melanoma': 'mel', 'mel': 'mel',
    'nevus': 'nv', 'nv': 'nv',
    'basal cell carcinoma': 'bcc', 'bcc': 'bcc',
    'seborrheic keratosis': 'bkl', 'seborrhoeic keratosis': 'bkl',
    'solar lentigo': 'bkl', 'bkl': 'bkl',
    'actinic keratosis': 'akiec', 'ak': 'akiec',
    'squamous cell carcinoma': 'akiec', 'scc': 'akiec',
    'dermatofibroma': 'df', 'df': 'df',
    'vascular lesion': 'vasc', 'vasc': 'vasc',
}

# --------------------------------------------------------------------------- metadata (Table 5)
# sex (3) + coarse body site (7) one-hot, age / 100 with median imputation, age-missing flag.
META_COLS = ['sex_female', 'sex_male', 'sex_unknown',
             'site_head_neck', 'site_lower_ext', 'site_oral_genital', 'site_palms_soles',
             'site_torso', 'site_unknown', 'site_upper_ext']
META_DIM = len(META_COLS) + 2
AGE_MEDIAN = 55.0                   # UNSPECIFIED fill value ("median imputation", Table 5)
HAM_SITE = {'face': 'head_neck', 'scalp': 'head_neck', 'ear': 'head_neck', 'neck': 'head_neck',
            'abdomen': 'torso', 'back': 'torso', 'chest': 'torso', 'trunk': 'torso',
            'upper extremity': 'upper_ext', 'hand': 'upper_ext',
            'lower extremity': 'lower_ext', 'foot': 'lower_ext',
            'acral': 'palms_soles', 'genital': 'oral_genital'}
META_DROP = 0.10                    # metadata branch zeroed for 10% of training samples (Table 5)

# --------------------------------------------------------------------------- augmentation (Section 4.2)
AUG = dict(crop_scale=(0.7, 1.0), crop_ratio=(0.9, 1.1), rotation=30, rotation_p=0.5,
           jitter_p=0.5, jitter=(0.2, 0.3, 0.1, 0.02),                 # jitter strengths: UNSPECIFIED
           blur_kernel=5, blur_sigma=(0.1, 1.0), blur_p=0.3)

# --------------------------------------------------------------------------- Part A (Table 5, Section 4.1)
# timm weight tags are UNSPECIFIED in the paper ("ImageNet weights came from the timm library").
PART_A_MODELS = {
    'resnet50':        dict(timm='resnet50.a1_in1k',                                    lr=1e-4),
    'densenet121':     dict(timm='densenet121.ra_in1k',                                 lr=1e-4),
    'efficientnet_b3': dict(timm='efficientnet_b3.ra2_in1k',                            lr=1e-4),
    'efficientnetv2_s': dict(timm='tf_efficientnetv2_s.in21k_ft_in1k',                  lr=1e-4),
    'convnext_s':      dict(timm='convnext_small.fb_in22k_ft_in1k',                     lr=5e-5),
    'swin_s':          dict(timm='swin_small_patch4_window7_224.ms_in22k_ft_in1k',      lr=3e-5),
}
PART_A_RECIPE = dict(
    img_size=384, batch_size=16, epochs=25, min_epochs=10, patience=6,
    lr_new=5e-4, weight_decay=0.05, label_smoothing=0.1, dropout=0.3, ema_decay=0.999,
    sampling_power=0.5,             # square-root class-balanced sampling
    drop_path=0.2,                  # UNSPECIFIED for Part A (0.2 is the Part B value)
    grad_clip=1.0,                  # UNSPECIFIED for Part A (1.0 is the Part B value)
    warmup_epochs=1,                # UNSPECIFIED length of the linear warm-up
    seeds=(0, 1, 2), swin_s_split_b_seeds=(0, 1, 2, 3, 4),
)
# GCAF-DermNet: own settings (Table 5): up to 20 epochs, at least 8, patience 5, batch 12.
GCAF = dict(
    cnn=dict(timm='tf_efficientnetv2_s.in21k_ft_in1k', lr=1e-4, size=384, drop_path=0.2),
    vit=dict(timm='vit_small_patch16_384.augreg_in21k_ft_in1k', lr=3e-5, size=384, drop_path=0.1),
    d=256, heads=4, dropout=0.3, meta_out=64, aux_weight=0.3,
    batch_size=12, epochs=20, min_epochs=8, patience=5,
)
# PanDerm-B: weights from the authors' release; 224 px (3 seeds per split) or 384 px (split B, 2 seeds).
PANDERM = dict(lr=3e-5, patch=16, dim=768, depth=12, heads=12)

# --------------------------------------------------------------------------- Parts B and C (Section 4.2, Tables 6 and 7)
PART_B_RECIPE = dict(
    backbone='swin_small_patch4_window7_224.ms_in22k_ft_in1k', img_size=384, window_size=12,
    lr_backbone=3e-5, lr_new=5e-4, weight_decay=0.05, dropout=0.3, drop_path=0.2,
    ema_decay=0.999, grad_clip=1.0, label_smoothing=0.1,
    epochs=20, min_epochs=8, patience=5,
    photos_per_step=16, max_photos_per_lesion=4, sampling_power=0.5,
    photo_head_weight=0.5,          # 0.5 * mean_i CE(y, p_i)
    attn_dim=256,                   # UNSPECIFIED size of the gated-attention hidden layer
    warmup_epochs=1,                # UNSPECIFIED
    one_photo_seed=0,               # fixed generator for the one-photo read-out (Section 4.2)
)
# Table 7: one row per run type. ``k`` is the number of photos per lesion in training.
ARMS = {
    'multi_main':     dict(k='1-4',  lam=0.5, datasets=('ham', 'bcn'), seeds=(0, 1, 2, 3, 4)),
    'single_main':    dict(k='1',    lam=0.0, datasets=('ham', 'bcn'), seeds=(0, 1, 2, 3, 4)),
    'no_consistency': dict(k='1-4',  lam=0.0, datasets=('ham', 'bcn'), seeds=(0, 1)),
    'no_dropout':     dict(k='all4', lam=0.5, datasets=('ham', 'bcn'), seeds=(0, 1)),
    'ham_only':       dict(k='1-4',  lam=0.5, datasets=('ham',),       seeds=(0, 1, 2)),
    'bcn_only':       dict(k='1-4',  lam=0.5, datasets=('bcn',),       seeds=(0, 1, 2)),
}
TEST_SETS = ('ham', 'bcn', 'isic2018')
READOUTS = ('one', 'avg', 'att')    # one photo, simple average, attention head

# --------------------------------------------------------------------------- statistics (Section 5)
STATS = dict(n_boot=10000, boot_seed=20261209, alpha=0.05, holm_family_size=36)
