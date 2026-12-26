# ======================================================================
#  PHASE 3 - GCAF-DermNet ABLATION of the fusion parts (gate and cross-attention)
#
#  Same model, recipe, split B and ISIC 2018 test as script 30 (and scripts 10-12).
#  One part of the fusion is switched off:
#    ABLATION = 'fixed_gate' : the learned per-image gate is replaced by fixed
#                              equal weights (0.5 CNN + 0.5 transformer)
#    ABLATION = 'no_xattn'   : the cross-attention is removed; each branch is
#                              mean-pooled on its own, the learned gate is kept
#  Full GCAF on split B (all parts on) = gcaf_splitB_s0/1/2 (86.19 %), already done.
#  Safe to re-run: finished runs are skipped.
# ======================================================================
ABLATION = 'fixed_gate'      # 'fixed_gate'  or  'no_xattn'
SPLITS = ['splitB']
SEEDS  = [0, 1, 2]
OLD_SPLITB = []
assert ABLATION in ('fixed_gate', 'no_xattn'), ABLATION
print('Ablation:', ABLATION)
IMG    = 384          # input size for both branches
BS     = 12           # lower to 8 if "CUDA out of memory" (then for all A2 seeds)
# ======================================================================

import os, glob, json, copy, time, zipfile, subprocess, sys, gc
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

# ---------------- branch settings ----------------
CNN = dict(name='tf_efficientnetv2_s.in21k_ft_in1k',         lr=1e-4, size=384, drop_path=0.2)
VIT = dict(name='vit_small_patch16_384.augreg_in21k_ft_in1k',  lr=3e-5, size=384, drop_path=0.1)
C = dict(clip=1.0, power=0.5, lr_new=5e-4, wd=0.05, ls=0.1, drop=0.3, epochs=20, min_ep=8,
         patience=5, ema=0.999, d=256, heads=4, aux_w=0.3)
print("GCAF-DermNet |", CNN['name'], "+", VIT['name'], "|", C)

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

tr2, rest = train_test_split(df.index, test_size=0.30, stratify=df['dx'], random_state=42)
va2, te2 = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, 'dx'], random_state=42)
df['splitA2'] = 'train'; df.loc[va2, 'splitA2'] = 'val'; df.loc[te2, 'splitA2'] = 'test'
for s_ in ('splitA2', 'splitB'):                   # leakage check, as in script 27
    train_les = set(df.loc[df[s_] == 'train', 'lesion_id']); te_ = df[df[s_] == 'test']
    print(f"{s_}: {df[s_].value_counts().to_dict()} | test images whose lesion is also in train: "
          f"{te_['lesion_id'].isin(train_les).sum()} / {len(te_)}")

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

# ---------------- GCAF-DermNet model ----------------
class Branch(nn.Module):
    """backbone + its own normalisation + input size"""
    def __init__(s, cfg):
        super().__init__()
        s.net = timm.create_model(cfg['name'], pretrained=True, num_classes=0,
                                  drop_path_rate=cfg['drop_path'])
        dc = timm.data.resolve_data_config({}, model=s.net)
        s.register_buffer('mean', torch.tensor(dc['mean']).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor(dc['std']).view(1, 3, 1, 1))
        s.size = cfg['size']
    def prep(s, x):
        if x.shape[-1] != s.size:
            x = F.interpolate(x, size=(s.size, s.size), mode='bilinear', align_corners=False, antialias=True)
        return (x - s.mean) / s.std

class CrossAttn(nn.Module):
    """tokens of one branch attend to the tokens of the other branch"""
    def __init__(s, d, heads):
        super().__init__()
        s.attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
    def forward(s, q, kv):
        h = s.n1(q + s.attn(q, kv, kv, need_weights=False)[0])
        return s.n2(h + s.ff(h))

class GCAFDermNet(nn.Module):
    def __init__(s, n_classes=7, meta_out=64, meta_drop=0.1):
        super().__init__()
        d = C['d']
        s.cnn, s.vit = Branch(CNN), Branch(VIT)
        s.proj_c = nn.Linear(s.cnn.net.num_features, d)     # 1280 -> d
        s.proj_v = nn.Linear(s.vit.net.num_features, d)     # 384  -> d
        s.c2v, s.v2c = CrossAttn(d, C['heads']), CrossAttn(d, C['heads'])
        s.meta = nn.Sequential(nn.Linear(META_DIM, 64), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(64, meta_out), nn.ReLU())
        s.meta_drop = meta_drop
        s.gate = nn.Sequential(nn.Linear(2 * d + meta_out, 128), nn.ReLU(), nn.Linear(128, 2))
        s.drop = nn.Dropout(C['drop'])
        s.head = nn.Linear(d + meta_out, n_classes)
        s.aux_c, s.aux_v = nn.Linear(d, n_classes), nn.Linear(d, n_classes)   # deep supervision
    def forward(s, x, m, return_all=False):
        fc = s.cnn.net.forward_features(s.cnn.prep(x))               # B x 1280 x h x w
        tc = s.proj_c(fc.flatten(2).transpose(1, 2).float())          # B x (h*w) x d
        fv = s.vit.net.forward_features(s.vit.prep(x))               # B x (1+N) x 384
        tv = s.proj_v(fv[:, s.vit.net.num_prefix_tokens:].float())   # B x N x d
        with torch.autocast('cuda', enabled=False):                   # fusion in float32
            tc, tv, m = tc.float(), tv.float(), m.float()
            if ABLATION == 'no_xattn':       # ablation: no cross-attention
                c, v = tc.mean(1), tv.mean(1)
            else:
                c = s.c2v(tc, tv).mean(1)    # local texture, informed by global context
                v = s.v2c(tv, tc).mean(1)    # global shape, informed by local texture
            if s.training and s.meta_drop > 0:
                m = m * (torch.rand(m.size(0), 1, device=m.device) > s.meta_drop).float()
            mm = s.meta(m)
            if ABLATION == 'fixed_gate':     # ablation: fixed equal branch weights
                g = torch.full((c.size(0), 2), 0.5, device=c.device)
            else:
                g = torch.softmax(s.gate(torch.cat([c, v, mm], 1)), 1)   # per-image branch weights
            fused = g[:, :1] * c + g[:, 1:] * v
            out = s.head(s.drop(torch.cat([fused, mm], 1)))
            if return_all:
                return out, s.aux_c(c), s.aux_v(v), g
            return out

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

RESULTS = f'{OUT}/results_phase3a.json'
def save_result(tag, res):
    allres = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    allres[tag] = res
    json.dump(allres, open(RESULTS, 'w'), indent=2)

# ---------------- external ISIC 2018 test set (optional) ----------------
def load_isic2018():
    for d in ISIC_DIRS:
        gts = glob.glob(f'{d}/**/*Task3_Test_GroundTruth*', recursive=True)
        if not gts: continue
        img_paths = {os.path.splitext(os.path.basename(p))[0]: p
                     for p in glob.glob(f'{d}/**/*.jpg', recursive=True)}
        if not img_paths:                                   # images still zipped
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
    tag = f'gcaf_{ABLATION}_{split_col}_s{seed}'
    done = f'{OUT}/metrics_{tag}.json'
    old = glob.glob(f'/kaggle/input/**/metrics_{tag}.json', recursive=True) if ON_KAGGLE else []
    if os.path.exists(done) or old:
        print(f"\n{tag}: already finished -> skipped"); return
    print(f"\n========== {tag} ==========")
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = get_loaders(split_col)
    model = GCAFDermNet().to(dev)
    print(f"GCAF-DermNet parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f} M")
    ema = EMA_CLS(model, decay=C['ema'])
    opt = torch.optim.AdamW([
        {'params': model.cnn.parameters(), 'lr': CNN['lr']},
        {'params': model.vit.parameters(), 'lr': VIT['lr']},
        {'params': [p for n, p in model.named_parameters()
                    if not (n.startswith('cnn.') or n.startswith('vit.'))], 'lr': C['lr_new']}],
        weight_decay=C['wd'])
    E = C['epochs']; total, warm = E * len(tr), len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                    else 0.5 * (1 + np.cos(np.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler('cuda')
    lossf = nn.CrossEntropyLoss(label_smoothing=C['ls'])
    ckpt = f'{OUT}/{tag}.pt'
    best, wait, log, t_run = -1, 0, [], 0.0
    for ep in range(E):
        model.train(); t0 = time.time(); n_bad = 0
        for x, m, y in tr:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                y = y.to(dev)
                out, oc, ov, _ = model(x.to(dev), m.to(dev), return_all=True)
                loss = lossf(out, y) + C['aux_w'] * (lossf(oc, y) + lossf(ov, y))
            if not torch.isfinite(loss):
                n_bad += 1; opt.zero_grad(set_to_none=True); sched.step(); continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), C['clip'])
            scaler.step(opt); scaler.update()
            ema.update(model); sched.step()
        Pv_, Yv_ = predict(ema.module, va)
        if not np.isfinite(Pv_).all():
            print(f"ep {ep+1:02d}: WARNING non-finite predictions ({(~np.isfinite(Pv_)).any(1).sum()} images)")
            Pv_ = np.nan_to_num(Pv_, nan=1.0 / len(CLASSES))
        mv = metrics(Pv_, Yv_)
        if n_bad: print(f"   skipped {n_bad} non-finite batches")
        sec = time.time() - t0; t_run += sec
        log.append(dict(epoch=ep + 1, last_batch_loss=float(loss.item()), val_acc=mv['acc'],
                        val_macro_f1=mv['macro_f1'], val_bal_acc=mv['bal_acc'], skipped_batches=n_bad, seconds=round(sec)))
        pd.DataFrame(log).to_csv(f'{OUT}/epoch_log_{tag}.csv', index=False)
        print(f"ep {ep+1:02d} loss {loss.item():.3f} val acc {mv['acc']:.4f} macroF1 {mv['macro_f1']:.4f} "
              f"bal_acc {mv['bal_acc']:.4f} ({sec:.0f}s)", flush=True)
        if ep + 1 < C['min_ep']:
            continue
        if mv['macro_f1'] > best:
            best, wait = mv['macro_f1'], 0
            torch.save(ema.module.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= C['patience']: break
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    res = evaluate(model, tag, split_col, ext)
    res.update(seed=seed, epochs_run=len(log),
               best_epoch=int(np.argmax([r['val_macro_f1'] if r['epoch'] >= C['min_ep'] else -1 for r in log]) + 1),
               train_minutes=round(t_run / 60, 1))
    json.dump(res, open(done, 'w'), indent=2); save_result(tag, res)
    print(f"{tag} finished in {t_run / 60:.0f} min of training")
    del model, ema, opt; gc.collect(); torch.cuda.empty_cache()
    return res

def evaluate(model, tag, split_col, ext):
    _, va, te = get_loaders(split_col)
    Pv, Yv = predict(model, va, tta=True)
    P, Y = predict(model, te, tta=True)
    np.save(f'{OUT}/probs_val_{tag}.npy', Pv)
    np.save(f'{OUT}/probs_test_{tag}.npy', P)
    print(classification_report(Y, P.argmax(1), target_names=CLASSES, digits=3))
    res = dict(model='gcaf_' + ABLATION, split=split_col, val=metrics(Pv, Yv), test=metrics(P, Y))
    print(f"INTERNAL ({split_col} test):", {k: round(v, 4) for k, v in res['test'].items()}, flush=True)

    # gate weights per true class (interpretability): how much each class relies on CNN vs transformer
    model.eval(); G, YY = [], []
    with torch.no_grad():
        for x, m, y in te:
            with torch.autocast('cuda', dtype=torch.float16):
                _, _, _, g = model(x.to(dev), m.to(dev), return_all=True)
            G.append(g.float().cpu()); YY.append(y)
    G, YY = torch.cat(G).numpy(), torch.cat(YY).numpy()
    gate_tab = pd.DataFrame({'CNN_weight': [G[YY == i, 0].mean() for i in range(len(CLASSES))],
                             'Transformer_weight': [G[YY == i, 1].mean() for i in range(len(CLASSES))]},
                            index=CLASSES).round(3)
    print("\nMean gate weights per class (test set):\n", gate_tab)
    gate_tab.to_csv(f'{OUT}/gate_weights_{tag}.csv')

    if ext is not None:
        ext_imgs, ext_meta, ext_y = ext
        dl = DataLoader(DS(ext_imgs, ext_meta, ext_y, np.arange(len(ext_y)), test_tf),
                        batch_size=32, num_workers=2)
        Pe, Ye = predict(model, dl, tta=True)
        np.save(f'{OUT}/probs_isic2018_{tag}.npy', Pe)
        res['isic2018'] = metrics(Pe, Ye)
        print("EXTERNAL (ISIC 2018):", {k: round(v, 4) for k, v in res['isic2018'].items()}, flush=True)
    return res

def eval_old_checkpoint(tag, ext):
    """ISIC 2018 (and a reproduction check) for an old Split B checkpoint. No training."""
    done = f'{OUT}/metrics_{tag}.json'
    hits = glob.glob(f'/kaggle/input/**/{tag}.pt', recursive=True) if ON_KAGGLE else []
    if os.path.exists(done):
        print(f"\n{tag}: already done -> skipped"); return
    if not hits:
        print(f"\n{tag}: checkpoint {tag}.pt not attached -> skipped"); return
    print(f"\n========== {tag} (old checkpoint, evaluation only) ==========")
    model = GCAFDermNet().to(dev)
    model.load_state_dict(torch.load(hits[0], map_location='cpu', weights_only=True))
    res = evaluate(model, tag, 'splitB', ext)
    res.update(seed=int(tag[-1]), eval_only=True, checkpoint=os.path.basename(hits[0]))
    old_p = glob.glob(f'/kaggle/input/**/probs_test_{tag}.npy', recursive=True)
    if old_p:
        P = np.load(f'{OUT}/probs_test_{tag}.npy')
        print(f"   max difference vs saved test probabilities: {np.abs(np.load(old_p[0]) - P).max():.5f} (should be close to 0)")
    json.dump(res, open(done, 'w'), indent=2); save_result(tag, res)
    del model; gc.collect(); torch.cuda.empty_cache()

# ---------------- RUN ----------------
EXT = load_isic2018()
for tag in OLD_SPLITB:                       # quick, no training
    eval_old_checkpoint(tag, EXT)
for split in SPLITS:
    for seed in SEEDS:
        run(split, seed, EXT)

if os.path.exists(RESULTS):
    rows = []
    for tag, r in json.load(open(RESULTS)).items():
        row = dict(tag=tag, test_acc=r['test']['acc'], test_macro_f1=r['test']['macro_f1'],
                   minutes=r.get('train_minutes', 0))
        if 'isic2018' in r: row.update(ext_acc=r['isic2018']['acc'], ext_macro_f1=r['isic2018']['macro_f1'])
        rows.append(row)
    print("\nAll GCAF results in this folder:")
    print(pd.DataFrame(rows).set_index('tag').round(4).to_string())
