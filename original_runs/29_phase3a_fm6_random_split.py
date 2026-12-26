# ======================================================================
#  PHASE 3a - FM6 (base paper model) for the leakage benchmark
#
#  Same FM6 v4 recipe as scripts 01-03 (DenseNet-201 + ResNetV2-50 + ViT-B/16,
#  224 px, metadata branch, EMA, min 12 epochs, 3-view TTA). Nothing in the
#  model or training is changed. Added only:
#    - the random split A2 (70/15/15, same as script 27),
#    - the ISIC 2018 external test for every run,
#    - output files in the same format as script 27 (results_phase3a.json).
#
#  Runs needed: A2 seeds 0,1,2 (new) and B seed 0 (its old files are missing).
#  B seeds 1,2 already exist (fm6_v4_splitB_s1/s2 + ISIC 2018 probs).
#  A finished run is skipped when the script is started again.
# ======================================================================
VERSION = 'v4'
RUNS    = [('splitA2', 0), ('splitA2', 1), ('splitA2', 2), ('splitB', 0)]
# ======================================================================

import os, glob, json, copy, time, zipfile, subprocess, sys, gc
ON_KAGGLE = 'KAGGLE_KERNEL_RUN_TYPE' in os.environ
if not ON_KAGGLE:
    subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'timm', 'kagglehub'])

import numpy as np, pandas as pd
import torch, torch.nn as nn, timm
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
    OUT = '/content/drive/MyDrive/skin_lesion'
    root_dl = kagglehub.dataset_download('kmader/skin-cancer-mnist-ham10000')
    meta_path = glob.glob(f'{root_dl}/**/HAM10000_metadata.csv', recursive=True)[0]
    ISIC_DIRS = ['/content/drive/MyDrive/skin_lesion/isic2018']
os.makedirs(OUT, exist_ok=True)
root = os.path.dirname(meta_path)

# ---------------- data + all splits ----------------
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(root, '**', '*.jpg'), recursive=True)}
df = pd.read_csv(meta_path)
df['path'] = df['image_id'].map(paths)
assert df['path'].isna().sum() == 0

f = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=11)
         .split(df, df['dx'], groups=df['lesion_id']))
df['splitB'] = 'train'; df.loc[f[0][1], 'splitB'] = 'test'; df.loc[f[1][1], 'splitB'] = 'val'
assert df['splitB'].value_counts().to_dict() == {'train': 7149, 'test': 1443, 'val': 1423}

tr_i, te_i = train_test_split(df.index, test_size=0.2, stratify=df['dx'], random_state=42)
df['splitA'] = 'train'; df.loc[te_i, 'splitA'] = 'test'

tr2, rest = train_test_split(df.index, test_size=0.30, stratify=df['dx'], random_state=42)
va2, te2 = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, 'dx'], random_state=42)
df['splitA2'] = 'train'; df.loc[va2, 'splitA2'] = 'val'; df.loc[te2, 'splitA2'] = 'test'

CLASSES = sorted(df['dx'].unique())
df['y'] = df['dx'].map({c: i for i, c in enumerate(CLASSES)})
Y_ALL = df['y'].values
MEL = CLASSES.index('mel')

# metadata: age, sex, body site  (NOT dx_type -> it leaks the label)
# (same values as scripts 01-03, written as a function so ISIC 2018 uses the same columns)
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
    return np.array(Image.open(p).convert('RGB').resize((224, 224), Image.BILINEAR))
with ThreadPoolExecutor(8) as ex:
    IMGS = np.stack(list(ex.map(load, df['path'])))
print("Images:", IMGS.shape, "| metadata features:", META_DIM)

# ---------------- version settings ----------------
CFGS = {
  'v1': dict(meta=False, aug='paper',  power=1.0, lr_bb=1e-4, lr_new=1e-4, wd=1e-4, ls=0.0,
             drop=0.0, drop_path=0.0, warmup=False, epochs=25, patience=5, tta=False),
  'v2': dict(meta=False, aug='strong', power=0.5, lr_bb=2e-5, lr_new=5e-4, wd=0.05, ls=0.1,
             drop=0.3, drop_path=0.1, warmup=True,  epochs=30, patience=10, tta=True),
}
CFGS['v3'] = dict(CFGS['v2'], meta=True)
CFGS['v4'] = dict(CFGS['v3'], ema=0.999, min_ep=12, patience=8)   # NEW
C = CFGS[VERSION]; print("Version", VERSION, C)

# ---------------- augmentation + loaders ----------------
paper_tf = T.Compose([
    T.ToPILImage(),
    T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5),
    T.RandomApply([T.RandomRotation(20)], p=0.5),
    T.RandomApply([T.ColorJitter(brightness=0.2)], p=0.5),
    T.RandomApply([T.ColorJitter(contrast=0.3)], p=0.5),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.5),
    T.ToTensor()])
strong_tf = T.Compose([
    T.ToPILImage(),
    T.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5),
    T.RandomApply([T.RandomRotation(20)], p=0.5),
    T.RandomApply([T.ColorJitter(0.2, 0.3, 0.1, 0.02)], p=0.5),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.5),
    T.ToTensor()])
test_tf = T.Compose([T.ToPILImage(), T.ToTensor()])

class HAM(Dataset):
    def __init__(s, idx, tf, imgs=None, meta=None, ys=None):
        s.idx, s.tf = np.array(idx), tf
        s.imgs = IMGS if imgs is None else imgs
        s.meta = M_ALL if meta is None else meta
        s.ys = Y_ALL if ys is None else ys
    def __len__(s): return len(s.idx)
    def __getitem__(s, i):
        j = s.idx[i]
        return s.tf(s.imgs[j]), torch.from_numpy(s.meta[j]), int(s.ys[j])

def get_loaders(split_col, bs=16, workers=2):
    tr = np.where(df[split_col] == 'train')[0]
    has_val = (df[split_col] == 'val').any()
    va = np.where(df[split_col] == ('val' if has_val else 'test'))[0]
    te = np.where(df[split_col] == 'test')[0]
    counts = np.bincount(Y_ALL[tr], minlength=len(CLASSES))
    w = counts[Y_ALL[tr]] ** (-C['power'])
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(tr), replacement=True)
    tf = paper_tf if C['aug'] == 'paper' else strong_tf
    mk = lambda ix, t, **k: DataLoader(HAM(ix, t), batch_size=bs, num_workers=workers,
                                       pin_memory=True, **k)
    return mk(tr, tf, sampler=sampler), mk(va, test_tf), mk(te, test_tf)

# ---------------- FM6 model ----------------
class SepConvBN(nn.Module):
    def __init__(s, cin, cout):
        super().__init__()
        s.dw = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False)
        s.pw = nn.Conv2d(cin, cout, 1, bias=False)
        s.bn = nn.BatchNorm2d(cout)
    def forward(s, x): return s.bn(s.pw(s.dw(x)))

class Normalize(nn.Module):
    def __init__(s, m):
        super().__init__()
        cfg = timm.data.resolve_data_config({}, model=m)
        s.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))
    def forward(s, x): return (x - s.mean) / s.std

class FM6(nn.Module):
    def __init__(s, n_classes=7, drop=0.0, drop_path=0.0, use_meta=False,
                 meta_out=128, meta_drop=0.1):
        super().__init__()
        s.dn  = timm.create_model('densenet201.tv_in1k', pretrained=True, num_classes=0)
        s.rn  = timm.create_model('resnetv2_50.a1h_in1k', pretrained=True, num_classes=0)
        s.vit = timm.create_model('vit_base_patch16_224.augreg2_in21k_ft_in1k', pretrained=True,
                                  num_classes=0, drop_path_rate=drop_path)
        s.n_dn, s.n_rn, s.n_vit = Normalize(s.dn), Normalize(s.rn), Normalize(s.vit)
        s.sep_dn, s.sep_rn = SepConvBN(1920, 2048), SepConvBN(2048, 2048)
        s.pool_vit = nn.MaxPool2d(2)
        s.drop = nn.Dropout(drop)
        s.use_meta, s.meta_drop = use_meta, meta_drop
        if use_meta:
            s.meta = nn.Sequential(nn.Linear(META_DIM, 64), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(64, meta_out), nn.ReLU())
        s.head = nn.Linear(2048 + 2048 + 768 + (meta_out if use_meta else 0), n_classes)
    def forward(s, x, m):
        fd = s.sep_dn(s.dn.forward_features(s.n_dn(x)))
        fr = s.sep_rn(s.rn.forward_features(s.n_rn(x)))
        tok = s.vit.forward_features(s.n_vit(x))[:, 1:]
        fv = s.pool_vit(tok.transpose(1, 2).reshape(x.size(0), 768, 14, 14))
        feat = torch.cat([fd, fr, fv], 1).mean(dim=(2, 3))
        if s.use_meta:
            if s.training and s.meta_drop > 0:
                m = m * (torch.rand(m.size(0), 1, device=m.device) > s.meta_drop).float()
            feat = torch.cat([feat, s.meta(m)], 1)
        return s.head(s.drop(feat))

# ---------------- train / evaluate ----------------
def predict(model, dl, tta=False):
    model.eval(); P, Y = [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for x, m, y in dl:
            x, m = x.to(dev), m.to(dev)
            views = (x, x.flip(3), x.flip(2)) if tta else (x,)
            P.append((sum(torch.softmax(model(v, m).float(), 1) for v in views) / len(views)).cpu())
            Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

def metrics(P, Y):                                   # same metrics as script 27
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

# ---------------- external ISIC 2018 test set (same loader as script 27) ----------------
def load_isic2018():
    for d in ISIC_DIRS:
        gts = glob.glob(f'{d}/**/*Task3_Test_GroundTruth*', recursive=True)
        if not gts: continue
        img_paths = {os.path.splitext(os.path.basename(p))[0]: p
                     for p in glob.glob(f'{d}/**/*.jpg', recursive=True)}
        if not img_paths:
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
        with ThreadPoolExecutor(8) as ex:
            ext_imgs = np.stack(list(ex.map(load, gt['path'])))     # 224 px, same as training
        ext_y = gt['dx'].map({c: i for i, c in enumerate(CLASSES)}).values
        print(f"ISIC 2018 external test loaded: {len(gt)} images")
        return ext_imgs, encode_meta(gt), ext_y
    print("WARNING: ISIC 2018 files not found -> external test skipped. Add the ISIC 2018 dataset to the notebook.")
    return None

EMA_CLS = getattr(timm.utils, 'ModelEmaV3', None) or timm.utils.ModelEmaV2

def run(split_col, seed, ext=None):
    tag = f'fm6_{VERSION}_{split_col}_s{seed}'
    done = f'{OUT}/metrics_{tag}.json'
    old = glob.glob(f'/kaggle/input/**/metrics_{tag}.json', recursive=True) if ON_KAGGLE else []
    if os.path.exists(done) or old:
        print(f"\n{tag}: already finished -> skipped"); return
    print(f"\n========== {tag} ==========")
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = get_loaders(split_col)
    model = FM6(drop=C['drop'], drop_path=C['drop_path'], use_meta=C['meta']).to(dev)
    ema = EMA_CLS(model, decay=C['ema']) if C.get('ema') else None          # NEW
    is_bb = lambda n: n.split('.')[0] in ('dn', 'rn', 'vit')
    opt = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if is_bb(n)], 'lr': C['lr_bb']},
        {'params': [p for n, p in model.named_parameters() if not is_bb(n)], 'lr': C['lr_new']}],
        weight_decay=C['wd'])
    E = C['epochs']
    if C['warmup']:
        total, warm = E * len(tr), len(tr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                        else 0.5 * (1 + np.cos(np.pi * (s - warm) / (total - warm))))
        step_per_batch = True
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E)
        step_per_batch = False
    scaler = torch.amp.GradScaler('cuda')
    lossf = nn.CrossEntropyLoss(label_smoothing=C['ls'])
    ckpt = f'{OUT}/{tag}.pt'
    best, wait, log, t_run = -1, 0, [], 0.0
    for ep in range(E):
        model.train(); t0 = time.time()
        for x, m, y in tr:
            opt.zero_grad()
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lossf(model(x.to(dev), m.to(dev)), y.to(dev))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if ema is not None: ema.update(model)                            # NEW
            if step_per_batch: sched.step()
        if not step_per_batch: sched.step()
        evm = ema.module if ema is not None else model                       # NEW: evaluate EMA weights
        mv = metrics(*predict(evm, va))
        sec = time.time() - t0; t_run += sec
        log.append(dict(epoch=ep + 1, last_batch_loss=float(loss.item()), val_acc=mv['acc'],
                        val_macro_f1=mv['macro_f1'], val_bal_acc=mv['bal_acc'], seconds=round(sec)))
        pd.DataFrame(log).to_csv(f'{OUT}/epoch_log_{tag}.csv', index=False)
        print(f"ep {ep+1:02d} loss {loss.item():.3f} val macroF1 {mv['macro_f1']:.4f} "
              f"bal_acc {mv['bal_acc']:.4f} acc {mv['acc']:.4f} ({sec:.0f}s)", flush=True)
        if ep + 1 < C.get('min_ep', 1):                                      # NEW: no save/stop before min_ep
            continue
        if mv['macro_f1'] > best:
            best, wait = mv['macro_f1'], 0
            torch.save(evm.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= C['patience']: break
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    Pv, Yv = predict(model, va, tta=C['tta'])
    P, Y = predict(model, te, tta=C['tta'])
    np.save(f'{OUT}/probs_val_{tag}.npy', Pv)
    np.save(f'{OUT}/probs_test_{tag}.npy', P)
    print(classification_report(Y, P.argmax(1), target_names=CLASSES, digits=3))
    min_ep = C.get('min_ep', 1)
    res = dict(model='fm6', split=split_col, seed=seed, epochs_run=len(log),
               best_epoch=int(np.argmax([r['val_macro_f1'] if r['epoch'] >= min_ep else -1 for r in log]) + 1),
               train_minutes=round(t_run / 60, 1), val=metrics(Pv, Yv), test=metrics(P, Y))
    print(f"INTERNAL ({split_col} test):", {k: round(v, 4) for k, v in res['test'].items()}, flush=True)
    if ext is not None:
        ext_imgs, ext_meta, ext_y = ext
        dl = DataLoader(HAM(np.arange(len(ext_y)), test_tf, ext_imgs, ext_meta, ext_y),
                        batch_size=32, num_workers=2)
        Pe, Ye = predict(model, dl, tta=C['tta'])
        np.save(f'{OUT}/probs_isic2018_{tag}.npy', Pe)
        res['isic2018'] = metrics(Pe, Ye)
        print("EXTERNAL (ISIC 2018):", {k: round(v, 4) for k, v in res['isic2018'].items()}, flush=True)
    json.dump(res, open(done, 'w'), indent=2)
    save_result(tag, res)
    print(f"{tag} finished in {t_run / 60:.0f} min of training")
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return res

# ---------------- RUN ----------------
for s_ in ('splitA2', 'splitB'):                   # leakage check, as in script 27
    train_les = set(df.loc[df[s_] == 'train', 'lesion_id']); te_ = df[df[s_] == 'test']
    print(f"{s_}: test images whose lesion is also in train: {te_['lesion_id'].isin(train_les).sum()} / {len(te_)}")
EXT = load_isic2018()
for split, seed in RUNS:
    run(split, seed, EXT)

if os.path.exists(RESULTS):
    rows = []
    for tag, r in json.load(open(RESULTS)).items():
        row = dict(tag=tag, test_acc=r['test']['acc'], test_macro_f1=r['test']['macro_f1'], minutes=r['train_minutes'])
        if 'isic2018' in r: row.update(ext_acc=r['isic2018']['acc'], ext_macro_f1=r['isic2018']['macro_f1'])
        rows.append(row)
    print("\nAll FM6 results in this folder:")
    print(pd.DataFrame(rows).set_index('tag').round(4).to_string())
