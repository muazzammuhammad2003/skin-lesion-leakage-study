# ======================================================================
#  NEW MODEL (replaces FM6): one strong modern backbone at 384 px
#  + metadata branch + v4 training recipe (EMA, label smoothing, warm-up,
#  softer class balancing, flip-TTA).  Internal test = Split B (lesion-level).
#  External test = ISIC 2018 (runs automatically if the files are available).
#  Works on Kaggle and Colab.
# ======================================================================
BACKBONE = 'convnext_s'     # <- this file's backbone
SPLITS   = ['splitB']
SEEDS    = [0]
IMG      = 384            # input resolution (FM6 used 224)
BS       = 16             # lower to 8 if "CUDA out of memory"
# ======================================================================

import os, glob, json, copy, time, zipfile, subprocess, sys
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

assert torch.cuda.is_available(), "No GPU! Kaggle: Settings->Accelerator->GPU | Colab: Runtime->Change runtime type->T4"
print("GPU:", torch.cuda.get_device_name(0), "| platform:", "Kaggle" if ON_KAGGLE else "Colab")
dev = 'cuda'

# ---------------- backbone settings ----------------
BB = {
  'effv2s':     dict(name='tf_efficientnetv2_s.in21k_ft_in1k',         lr_bb=1e-4, size=384, drop_path=0.2),
  'convnext_s': dict(name='convnext_small.fb_in22k_ft_in1k_384',       lr_bb=5e-5, size=384, drop_path=0.2),
  'eva02_s':    dict(name='eva02_small_patch14_336.mim_in22k_ft_in1k', lr_bb=3e-5, size=336, drop_path=0.1),
}[BACKBONE]
C = dict(power=0.5, lr_new=5e-4, wd=0.05, ls=0.1, drop=0.3, epochs=25, min_ep=10,
         patience=6, ema=0.999)
print("Backbone:", BACKBONE, BB, C)

# ---------------- paths ----------------
if ON_KAGGLE:
    OUT = '/kaggle/working'
    meta_path = glob.glob('/kaggle/input/**/HAM10000_metadata.csv', recursive=True)[0]
    ISIC_DIRS = [os.path.dirname(p) for p in
                 glob.glob('/kaggle/input/**/*Task3_Test_GroundTruth*', recursive=True)]
else:
    from google.colab import drive
    import kagglehub
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/skin_lesion'
    root_dl = kagglehub.dataset_download('kmader/skin-cancer-mnist-ham10000')
    meta_path = glob.glob(f'{root_dl}/**/HAM10000_metadata.csv', recursive=True)[0]
    ISIC_DIRS = [f'{OUT}/isic2018']
os.makedirs(OUT, exist_ok=True)
root = os.path.dirname(meta_path)

# ---------------- HAM10000 + splits (identical to all earlier runs) ----------------
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(root, '**', '*.jpg'), recursive=True)}
df = pd.read_csv(meta_path)
df['path'] = df['image_id'].map(paths)
assert df['path'].isna().sum() == 0
f = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=11)
         .split(df, df['dx'], groups=df['lesion_id']))
df['splitB'] = 'train'; df.loc[f[0][1], 'splitB'] = 'test'; df.loc[f[1][1], 'splitB'] = 'val'
assert df['splitB'].value_counts().to_dict() == {'train': 7149, 'test': 1443, 'val': 1423}

CLASSES = sorted(df['dx'].unique())
df['y'] = df['dx'].map({c: i for i, c in enumerate(CLASSES)})
Y_ALL = df['y'].values
MEL = CLASSES.index('mel')

# metadata: age, sex, body site  (NOT dx_type)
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
print("Images:", IMGS.shape, f"({IMGS.nbytes/1e9:.1f} GB in RAM) | metadata features:", META_DIM)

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

def get_loaders(split_col, workers=2):
    tr = np.where(df[split_col] == 'train')[0]
    va = np.where(df[split_col] == 'val')[0]
    te = np.where(df[split_col] == 'test')[0]
    counts = np.bincount(Y_ALL[tr], minlength=len(CLASSES))
    w = counts[Y_ALL[tr]] ** (-C['power'])
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(tr), replacement=True)
    mk = lambda ix, t, **k: DataLoader(DS(IMGS, M_ALL, Y_ALL, ix, t), batch_size=BS,
                                       num_workers=workers, pin_memory=True, **k)
    return mk(tr, train_tf, sampler=sampler, drop_last=True), mk(va, test_tf), mk(te, test_tf)

# ---------------- model: backbone + metadata branch ----------------
class Net(nn.Module):
    def __init__(s, n_classes=7, meta_out=128, meta_drop=0.1):
        super().__init__()
        s.bb = timm.create_model(BB['name'], pretrained=True, num_classes=0,
                                 drop_path_rate=BB['drop_path'])
        cfg = timm.data.resolve_data_config({}, model=s.bb)
        s.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))
        s.size = BB['size']
        s.meta = nn.Sequential(nn.Linear(META_DIM, 64), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(64, meta_out), nn.ReLU())
        s.meta_drop = meta_drop
        s.drop = nn.Dropout(C['drop'])
        s.head = nn.Linear(s.bb.num_features + meta_out, n_classes)
    def forward(s, x, m):
        if x.shape[-1] != s.size:
            x = F.interpolate(x, size=(s.size, s.size), mode='bilinear', align_corners=False, antialias=True)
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
    pred = P.argmax(1)
    fpr, tpr, _ = roc_curve((Y == MEL).astype(int), P[:, MEL])
    sens_at = lambda spec: float(tpr[np.searchsorted(fpr, 1 - spec, side='right') - 1])
    return dict(acc=float(accuracy_score(Y, pred)), bal_acc=float(balanced_accuracy_score(Y, pred)),
                macro_f1=float(f1_score(Y, pred, average='macro')),
                weighted_f1=float(f1_score(Y, pred, average='weighted')),
                mel_recall=float(recall_score(Y, pred, labels=[MEL], average='macro')),
                mel_sens_spec90=sens_at(0.90),
                macro_auc=float(roc_auc_score(Y, P, multi_class='ovr', average='macro')))

def save_result(tag, res):
    rf = f'{OUT}/results_newmodel.json'
    allres = json.load(open(rf)) if os.path.exists(rf) else {}
    allres[tag] = res
    json.dump(allres, open(rf, 'w'), indent=2)

# ---------------- external ISIC 2018 test set (optional) ----------------
def load_isic2018():
    for d in ISIC_DIRS:
        gts = glob.glob(f'{d}/*Task3_Test_GroundTruth*')
        if not gts: continue
        img_paths = {os.path.splitext(os.path.basename(p))[0]: p
                     for p in glob.glob(f'{d}/**/*.jpg', recursive=True)}
        if not img_paths:                                   # images still zipped
            zips = glob.glob(f'{d}/*Test_Images*.zip')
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
        with ThreadPoolExecutor(8) as ex:
            ext_imgs = np.stack(list(ex.map(load, gt['path'])))
        ext_y = gt['dx'].map({c: i for i, c in enumerate(CLASSES)}).values
        print(f"ISIC 2018 external test loaded: {len(gt)} images")
        return ext_imgs, encode_meta(gt), ext_y
    print("ISIC 2018 files not found -> external test skipped "
          "(Colab: put them in skin_lesion/isic2018/)")
    return None

# ---------------- training ----------------
EMA_CLS = getattr(timm.utils, 'ModelEmaV3', None) or timm.utils.ModelEmaV2

def run(split_col, seed, ext=None):
    tag = f'nm_{BACKBONE}_{IMG}_{split_col}_s{seed}'
    print(f"\n========== {tag} ==========")
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = get_loaders(split_col)
    model = Net().to(dev)
    ema = EMA_CLS(model, decay=C['ema'])
    opt = torch.optim.AdamW([
        {'params': model.bb.parameters(), 'lr': BB['lr_bb']},
        {'params': [p for n, p in model.named_parameters() if not n.startswith('bb.')], 'lr': C['lr_new']}],
        weight_decay=C['wd'])
    E = C['epochs']; total, warm = E * len(tr), len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                    else 0.5 * (1 + np.cos(np.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler('cuda')
    lossf = nn.CrossEntropyLoss(label_smoothing=C['ls'])
    ckpt = f'{OUT}/{tag}.pt'
    best, wait = -1, 0
    for ep in range(E):
        model.train(); t0 = time.time()
        for x, m, y in tr:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lossf(model(x.to(dev), m.to(dev)), y.to(dev))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ema.update(model); sched.step()
        mv = metrics(*predict(ema.module, va))
        print(f"ep {ep+1:02d} loss {loss.item():.3f} val acc {mv['acc']:.4f} macroF1 {mv['macro_f1']:.4f} "
              f"bal_acc {mv['bal_acc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ep + 1 < C['min_ep']:
            continue
        if mv['macro_f1'] > best:
            best, wait = mv['macro_f1'], 0
            torch.save(ema.module.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= C['patience']: break
    model.load_state_dict(torch.load(ckpt))
    Pv, _ = predict(model, va, tta=True)
    P, Y = predict(model, te, tta=True)
    np.save(f'{OUT}/probs_val_{tag}.npy', Pv)
    np.save(f'{OUT}/probs_test_{tag}.npy', P)
    print(classification_report(Y, P.argmax(1), target_names=CLASSES, digits=3))
    res = metrics(P, Y); save_result(tag, res)
    print("INTERNAL (Split B test):", {k: round(v, 4) for k, v in res.items()}, flush=True)

    if ext is not None:
        ext_imgs, ext_meta, ext_y = ext
        dl = DataLoader(DS(ext_imgs, ext_meta, ext_y, np.arange(len(ext_y)), test_tf),
                        batch_size=32, num_workers=2)
        Pe, Ye = predict(model, dl, tta=True)
        np.save(f'{OUT}/probs_isic2018_{tag}.npy', Pe)
        rese = metrics(Pe, Ye); save_result(tag + '_ISIC2018', rese)
        print("EXTERNAL (ISIC 2018):", {k: round(v, 4) for k, v in rese.items()}, flush=True)
    return res

# ---------------- RUN ----------------
EXT = load_isic2018()
for split in SPLITS:
    for seed in SEEDS:
        run(split, seed, EXT)

print("\nAll new-model results so far:")
print(pd.DataFrame(json.load(open(f'{OUT}/results_newmodel.json'))).T.round(4))
