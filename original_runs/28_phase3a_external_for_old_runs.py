# ======================================================================
#  PHASE 3a - EXTERNAL TEST FOR OLD SPLIT B RUNS (no training)
#
#  The Split B runs of EfficientNetV2-S (seeds 1, 2) and ConvNeXt-S (seed 0)
#  were trained earlier with script 08 (same recipe as script 27), but their
#  ISIC 2018 predictions were not saved. This script loads those checkpoints,
#  checks that the Split B test result is reproduced, and adds the ISIC 2018
#  predictions and metrics in the same format as script 27.
#
#  Kaggle inputs: HAM10000, ISIC 2018 Task 3 test, and one uploaded dataset
#  with the .pt files below (from Drive: models_effv2s/, models_convnext/).
# ======================================================================
CHECKPOINTS = [  # (model key, tag)  -> file <tag>.pt
    ('effv2s',     'nm_effv2s_384_splitB_s1'),
    ('effv2s',     'nm_effv2s_384_splitB_s2'),
    ('convnext_s', 'nm_convnext_s_384_splitB_s0'),
]
MODEL  = 'effv2s'            # only used to print settings at start; each checkpoint sets its own
IMG    = 384
BS     = 16
PRETRAINED = False           # weights come from the checkpoint

import os, glob, json, time, zipfile, subprocess, sys, gc
ON_KAGGLE = 'KAGGLE_KERNEL_RUN_TYPE' in os.environ
if not ON_KAGGLE:
    subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'timm', 'kagglehub'])

import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
import torchvision.transforms as T
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score, roc_curve, classification_report)

assert torch.cuda.is_available(), "No GPU! Kaggle: Settings -> Accelerator -> GPU T4 x2 or P100"
print("GPU:", torch.cuda.get_device_name(0), "| platform:", "Kaggle" if ON_KAGGLE else "Colab")
dev = 'cuda'

# ---------------- model settings ----------------
# lr_bb: CNNs 1e-4, ConvNeXt 5e-5 (as script 09), transformers 3e-5 (as the ViT in GCAF)
ZOO = {
  'resnet50':    dict(name='resnet50.a1_in1k',                               lr_bb=1e-4, drop_path=0.05, kw={}),
  'densenet121': dict(name='densenet121.tv_in1k',                            lr_bb=1e-4, drop_path=None, kw={}),
  'effb3':       dict(name='efficientnet_b3.ra2_in1k',                       lr_bb=1e-4, drop_path=0.2,  kw={}),
  'effv2s':      dict(name='tf_efficientnetv2_s.in21k_ft_in1k',              lr_bb=1e-4, drop_path=0.2,  kw={}),
  'convnext_s':  dict(name='convnext_small.fb_in22k_ft_in1k_384',            lr_bb=5e-5, drop_path=0.2,  kw={}),
  'swin_s':      dict(name='swin_small_patch4_window7_224.ms_in22k_ft_in1k', lr_bb=3e-5, drop_path=0.2,
                      kw=dict(img_size=384, window_size=12)),   # pretrained 224 weights resized to 384
}
BB = ZOO[MODEL]
C = dict(power=0.5, lr_new=5e-4, wd=0.05, ls=0.1, drop=0.3, epochs=25, min_ep=10,
         patience=6, ema=0.999)                                  # identical to script 08
print("Model:", MODEL, BB['name'], "| recipe:", C, "| batch", BS, "| image", IMG)

# ---------------- paths ----------------
if ON_KAGGLE:
    OUT = '/kaggle/working'
    meta_path = glob.glob('/kaggle/input/**/HAM10000_metadata.csv', recursive=True)[0]
    ISIC_DIRS = sorted({os.path.dirname(p) for p in
                        glob.glob('/kaggle/input/**/*Task3_Test_GroundTruth*', recursive=True)})
else:
    from google.colab import drive
    import kagglehub
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/skin_lesion/phase3a'
    root_dl = kagglehub.dataset_download('kmader/skin-cancer-mnist-ham10000')
    meta_path = glob.glob(f'{root_dl}/**/HAM10000_metadata.csv', recursive=True)[0]
    ISIC_DIRS = ['/content/drive/MyDrive/skin_lesion/isic2018']
os.makedirs(OUT, exist_ok=True)
root = os.path.dirname(meta_path)

# ---------------- HAM10000 + the two splits (identical to all earlier runs) ----------------
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(root, '**', '*.jpg'), recursive=True)}
df = pd.read_csv(meta_path)
df['path'] = df['image_id'].map(paths)
assert df['path'].isna().sum() == 0, "some HAM10000 images are missing"

f = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=11)
         .split(df, df['dx'], groups=df['lesion_id']))
df['splitB'] = 'train'; df.loc[f[0][1], 'splitB'] = 'test'; df.loc[f[1][1], 'splitB'] = 'val'
assert df['splitB'].value_counts().to_dict() == {'train': 7149, 'test': 1443, 'val': 1423}

tr2, rest = train_test_split(df.index, test_size=0.30, stratify=df['dx'], random_state=42)
va2, te2 = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, 'dx'], random_state=42)
df['splitA2'] = 'train'; df.loc[va2, 'splitA2'] = 'val'; df.loc[te2, 'splitA2'] = 'test'

for s in ('splitA2', 'splitB'):                                   # how much each split leaks
    train_les = set(df.loc[df[s] == 'train', 'lesion_id'])
    te = df[df[s] == 'test']
    print(f"{s}: {df[s].value_counts().to_dict()} | test images whose lesion is also in train: "
          f"{te['lesion_id'].isin(train_les).sum()} / {len(te)} ({100 * te['lesion_id'].isin(train_les).mean():.1f}%)")
if not os.path.exists(f'{OUT}/ham_splits_phase3a.csv'):
    df[['image_id', 'lesion_id', 'dx', 'splitA2', 'splitB']].to_csv(f'{OUT}/ham_splits_phase3a.csv', index=False)

CLASSES = sorted(df['dx'].unique())
df['y'] = df['dx'].map({c: i for i, c in enumerate(CLASSES)})
Y_ALL = df['y'].values
MEL = CLASSES.index('mel')

# metadata: age, sex, body site (same encoding as script 08; NOT dx_type)
META_COLS = list(pd.get_dummies(df[['sex', 'localization']].fillna('unknown'), dtype=float).columns)
AGE_MED = df['age'].median()
def encode_meta(d):
    m = pd.get_dummies(d[['sex', 'localization']].fillna('unknown'), dtype=float)
    m = m.reindex(columns=META_COLS, fill_value=0.0)
    m['age'] = d['age'].fillna(AGE_MED) / 100.0
    m['age_missing'] = d['age'].isna().astype(float)
    return m.values.astype(np.float32)
M_ALL = encode_meta(df); META_DIM = M_ALL.shape[1]

def load(p):
    return np.array(Image.open(p).convert('RGB').resize((IMG, IMG), Image.BICUBIC))
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(load, df['path'])))
print("Images:", IMGS.shape, f"({IMGS.nbytes / 1e9:.1f} GB in RAM) | metadata features:", META_DIM)

# ---------------- augmentation + loaders ----------------
train_tf = T.Compose([
    T.ToPILImage(),
    T.RandomResizedCrop(IMG, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5),
    T.RandomApply([T.RandomRotation(30)], p=0.5),
    T.RandomApply([T.ColorJitter(0.2, 0.3, 0.1, 0.02)], p=0.5),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.3),
    T.ToTensor()])
test_tf = T.Compose([T.ToPILImage(), T.ToTensor()])

class DS(Dataset):
    def __init__(s, imgs, meta, ys, idx, tf):
        s.imgs, s.meta, s.ys, s.idx, s.tf = imgs, meta, ys, np.array(idx), tf
    def __len__(s): return len(s.idx)
    def __getitem__(s, i):
        j = s.idx[i]
        return s.tf(s.imgs[j]), torch.from_numpy(s.meta[j]), int(s.ys[j])

def get_loaders(split_col, seed, workers=2):
    tr = np.where(df[split_col] == 'train')[0]
    va = np.where(df[split_col] == 'val')[0]
    te = np.where(df[split_col] == 'test')[0]
    counts = np.bincount(Y_ALL[tr], minlength=len(CLASSES))
    w = counts[Y_ALL[tr]] ** (-C['power'])
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(tr), replacement=True, generator=g)
    mk = lambda ix, t, **k: DataLoader(DS(IMGS, M_ALL, Y_ALL, ix, t), batch_size=BS,
                                       num_workers=workers, pin_memory=True, **k)
    return mk(tr, train_tf, sampler=sampler, drop_last=True), mk(va, test_tf), mk(te, test_tf)

# ---------------- model: backbone + metadata branch (as script 08) ----------------
class Net(nn.Module):
    def __init__(s, n_classes=7, meta_out=128, meta_drop=0.1):
        super().__init__()
        kw = dict(BB['kw'])
        if BB['drop_path'] is not None:
            kw['drop_path_rate'] = BB['drop_path']
        s.bb = timm.create_model(BB['name'], pretrained=PRETRAINED, num_classes=0, **kw)
        cfg = timm.data.resolve_data_config({}, model=s.bb)
        s.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))
        s.meta = nn.Sequential(nn.Linear(META_DIM, 64), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(64, meta_out), nn.ReLU())
        s.meta_drop = meta_drop
        s.drop = nn.Dropout(C['drop'])
        s.head = nn.Linear(s.bb.num_features + meta_out, n_classes)
    def forward(s, x, m):
        feat = s.bb((x - s.mean) / s.std)
        if s.training and s.meta_drop > 0:
            m = m * (torch.rand(m.size(0), 1, device=m.device) > s.meta_drop).float()
        return s.head(s.drop(torch.cat([feat, s.meta(m)], 1)))

# ---------------- evaluation helpers ----------------
@torch.no_grad()
def predict(model, dl, tta=False):
    model.eval(); P, Y = [], []
    for x, m, y in dl:
        x, m = x.to(dev), m.to(dev)
        views = (x, x.flip(3), x.flip(2), x.flip(2).flip(3)) if tta else (x,)
        with torch.autocast('cuda', dtype=torch.float16):
            p = sum(torch.softmax(model(v, m).float(), 1) for v in views) / len(views)
        P.append(p.cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

def metrics(P, Y):
    P = np.nan_to_num(P, nan=1.0 / len(CLASSES))
    pred = P.argmax(1)
    fpr, tpr, _ = roc_curve((Y == MEL).astype(int), P[:, MEL])
    sens_at = lambda spec: float(tpr[np.searchsorted(fpr, 1 - spec, side='right') - 1])
    return dict(acc=float(accuracy_score(Y, pred)), bal_acc=float(balanced_accuracy_score(Y, pred)),
                macro_f1=float(f1_score(Y, pred, average='macro')),
                weighted_f1=float(f1_score(Y, pred, average='weighted')),
                mel_recall=float(recall_score(Y, pred, labels=[MEL], average='macro')),
                mel_sens_spec90=sens_at(0.90),
                macro_auc=float(roc_auc_score(Y, P, multi_class='ovr', average='macro')))

RESULTS = f'{OUT}/results_phase3a.json'
def save_result(tag, res):
    allres = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    allres[tag] = res
    json.dump(allres, open(RESULTS, 'w'), indent=2)

# ---------------- external ISIC 2018 test set ----------------
def load_isic2018():
    for d in ISIC_DIRS:
        gts = glob.glob(f'{d}/**/*Task3_Test_GroundTruth*', recursive=True)
        if not gts: continue
        img_paths = {os.path.splitext(os.path.basename(p))[0]: p
                     for p in glob.glob(f'{d}/**/*.jpg', recursive=True)}
        if not img_paths:                                       # images still zipped
            zips = glob.glob(f'{d}/**/*Test_Images*.zip', recursive=True)
            if not zips: continue
            local = '/tmp/isic2018_test'
            if not glob.glob(f'{local}/**/*.jpg', recursive=True):
                zipfile.ZipFile(zips[0]).extractall(local)
            img_paths = {os.path.splitext(os.path.basename(p))[0]: p
                         for p in glob.glob(f'{local}/**/*.jpg', recursive=True)}
        gt = pd.read_csv(gts[0], sep=None, engine='python')
        gt.columns = [c.strip() for c in gt.columns]
        gt['dx'] = gt['dx'].str.strip().str.lower()
        gt['path'] = gt['image_id'].map(img_paths)
        gt = gt[gt['path'].notna()].reset_index(drop=True)
        for c in ['sex', 'localization', 'age']:
            if c not in gt.columns: gt[c] = np.nan
        if not os.path.exists(f'{OUT}/isic2018_order_phase3a.csv'):
            keep = [c for c in ['image_id', 'lesion_id', 'dx'] if c in gt.columns]
            gt[keep].to_csv(f'{OUT}/isic2018_order_phase3a.csv', index=False)
        with ThreadPoolExecutor(8) as ex:
            ext_imgs = np.stack(list(ex.map(load, gt['path'])))
        ext_y = gt['dx'].map({c: i for i, c in enumerate(CLASSES)}).values
        print(f"ISIC 2018 external test loaded: {len(gt)} images")
        return ext_imgs, encode_meta(gt), ext_y
    print("WARNING: ISIC 2018 files not found -> external test skipped. Add the ISIC 2018 dataset to the notebook.")
    return None

# ---------------- evaluate the old checkpoints ----------------
EXT = load_isic2018()
assert EXT is not None, "ISIC 2018 test files are needed for this script"
ext_imgs, ext_meta, ext_y = EXT
dl_ext = DataLoader(DS(ext_imgs, ext_meta, ext_y, np.arange(len(ext_y)), test_tf), batch_size=32, num_workers=2)
OLD_TEST_ACC = {'nm_convnext_s_384_splitB_s0': 0.8607}      # reported earlier, for the reproduction check

for model_key, tag in CHECKPOINTS:
    hits = glob.glob(f'/kaggle/input/**/{tag}.pt', recursive=True)
    if not hits:
        print(f"\n{tag}: checkpoint {tag}.pt not found in the inputs -> skipped"); continue
    done = f'{OUT}/metrics_{tag}.json'
    if os.path.exists(done):
        print(f"\n{tag}: already done -> skipped"); continue
    print(f"\n========== {tag} (evaluation only) ==========")
    BB = ZOO[model_key]
    model = Net().to(dev)
    model.load_state_dict(torch.load(hits[0], map_location='cpu', weights_only=True))
    _, va, te = get_loaders('splitB', 0)
    Pv, Yv = predict(model, va, tta=True)
    P, Y = predict(model, te, tta=True)
    res = dict(model=model_key, split='splitB', seed=int(tag[-1]), eval_only=True,
               checkpoint=os.path.basename(hits[0]), val=metrics(Pv, Yv), test=metrics(P, Y))
    print("Split B test (recomputed):", {k: round(v, 4) for k, v in res['test'].items()})
    if tag in OLD_TEST_ACC:
        print(f"   earlier reported test acc {OLD_TEST_ACC[tag]:.4f} -> difference {res['test']['acc'] - OLD_TEST_ACC[tag]:+.4f}")
    old_probs = glob.glob(f'/kaggle/input/**/probs_test_{tag}.npy', recursive=True)
    if old_probs:
        diff = np.abs(np.load(old_probs[0]) - P).max()
        print(f"   max difference vs saved test probabilities: {diff:.5f} (should be close to 0)")
    Pe, Ye = predict(model, dl_ext, tta=True)
    np.save(f'{OUT}/probs_isic2018_{tag}.npy', Pe)
    res['isic2018'] = metrics(Pe, Ye)
    print("EXTERNAL (ISIC 2018):", {k: round(v, 4) for k, v in res['isic2018'].items()}, flush=True)
    json.dump(res, open(done, 'w'), indent=2)
    save_result(tag, res)
    del model; gc.collect(); torch.cuda.empty_cache()

print("\nfinished. New files: probs_isic2018_<tag>.npy, metrics_<tag>.json, results_phase3a.json")
