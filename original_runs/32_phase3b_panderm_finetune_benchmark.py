# ======================================================================
#  PHASE 3a/3b - PanDerm_Base FINE-TUNED in the leakage benchmark
#
#  Same training recipe, splits, metadata branch, EMA, early stopping on
#  VALIDATION macro F1, 4-flip TTA and ISIC 2018 test as script 27. The only
#  change is the backbone: the PanDerm_Base dermatology foundation model
#  (ViT-B/16) instead of an ImageNet model. PanDerm runs at its native 224 px
#  (at 384 px one run would take about 4 hours on a T4).
#  Learning rate of the backbone = 3e-5, the rule used for all transformers in
#  script 27 (Swin-S, ViT in GCAF).
#
#  Needs Internet ON (PanDerm code from GitHub + weights from the official
#  Google Drive link), or attach both as Kaggle datasets.
#  Safe to stop and re-run: finished runs are skipped, unfinished runs continue.
#  Licence: PanDerm is CC-BY-NC-ND 4.0 -> fine-tuned weights are not shared publicly.
# ======================================================================
MODEL  = 'panderm_b'
SPLITS = ['splitB']          # session 1: splitB (needed for Part B); session 2: ['splitA2']
SEEDS  = [0, 1, 2]
IMG    = 224
BS     = 16
PANDERM_GDRIVE_ID = '17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB'      # PanDerm_Base, official README
# ======================================================================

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
  'panderm_b':   dict(name='PanDerm_Base (ViT-B/16)',                        lr_bb=3e-5, drop_path=0.2, kw={}),
}
BB = ZOO[MODEL]
C = dict(power=0.5, lr_new=5e-4, wd=0.05, ls=0.1, drop=0.3, epochs=25, min_ep=10,
         patience=6, ema=0.999)                                  # identical to script 08
print("Model:", MODEL, BB['name'], "| recipe:", C, "| batch", BS, "| image", IMG)

# ---------------- PanDerm code ----------------
code = glob.glob('/kaggle/input/**/classification/models/modeling_finetune.py', recursive=True)
if not code:
    if not os.path.exists('/tmp/_panderm_repo'):
        r = subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/SiyuanYan1/PanDerm',
                            '/tmp/_panderm_repo'], capture_output=True, text=True)
        assert r.returncode == 0, ("Could not download the PanDerm code. Turn Internet ON "
                                   "(notebook Settings -> Internet) or attach the PanDerm repo as a dataset.\n" + r.stderr)
    code = ['/tmp/_panderm_repo/classification/models/modeling_finetune.py']
sys.path.insert(0, os.path.dirname(code[0]))
from modeling_finetune import panderm_base_patch16_224_finetune
print("PanDerm code:", code[0])

# ---------------- PanDerm weights ----------------
ck = [p for p in glob.glob('/kaggle/input/**/*.pth', recursive=True) if 'panderm' in os.path.basename(p).lower()]
if not ck:
    subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'gdown'])
    import gdown
    dst = '/tmp/_panderm_base.pth'
    if not os.path.exists(dst):
        gdown.download(id=PANDERM_GDRIVE_ID, output=dst, quiet=False)
    assert os.path.exists(dst) and os.path.getsize(dst) > 100e6, (
        "PanDerm weights could not be downloaded. Download them from the PanDerm GitHub page "
        "(PanDerm_Base Google Drive link) and attach them as a Kaggle dataset.")
    ck = [dst]
print("PanDerm weights:", ck[0], f"({os.path.getsize(ck[0]) / 1e6:.0f} MB)")

def load_panderm(path, img_size, drop_path):
    """Builds PanDerm_Base and loads the pretrained encoder, following the key handling
    of the official run_class_finetuning.py (encoder. prefix, norm -> fc_norm, drop decoder/teacher)."""
    model = panderm_base_patch16_224_finetune(
        pretrained=False, num_classes=7, drop_rate=0., drop_path_rate=drop_path, attn_drop_rate=0.,
        drop_block_rate=None, use_mean_pooling=True, init_scale=0.001, use_rel_pos_bias=True,
        init_values=0.1, lin_probe=False, img_size=img_size)
    raw = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('model', 'module', 'state_dict'):
        if isinstance(raw, dict) and key in raw and isinstance(raw[key], dict):
            raw = raw[key]; break
    sd = {k[len('encoder.'):]: v for k, v in raw.items() if k.startswith('encoder.')}
    if not sd:                                    # weights saved without the encoder. prefix
        sd = dict(raw)
    sd = {k: v for k, v in sd.items() if not k.startswith(('decoder.', 'teacher.'))}
    sd = {('fc_norm.' + k[5:] if k.startswith('norm.') else k): v for k, v in sd.items()}
    if 'rel_pos_bias.relative_position_bias_table' in sd:          # shared -> per block
        t = sd.pop('rel_pos_bias.relative_position_bias_table')
        for i in range(len(model.blocks)):
            sd[f'blocks.{i}.attn.relative_position_bias_table'] = t.clone()
    sd = {k: v for k, v in sd.items() if 'relative_position_index' not in k and not k.startswith('head.')}
    own = model.state_dict()
    shape_bad = [k for k, v in sd.items() if k in own and own[k].shape != v.shape]
    sd = {k: v for k, v in sd.items() if k not in shape_bad}
    res = model.load_state_dict(sd, strict=False)
    # relative_position_bias_table: not in the PanDerm checkpoint (pretrained without it). PanDerm's code
    # creates these tables as zeros, and a zero table adds nothing to attention, so the model behaves
    # exactly like the pretrained encoder (the official fine-tuning starts the same way).
    rel = [k for k in own if 'relative_position_bias_table' in k and k not in sd]
    assert all(float(own[k].abs().max()) == 0.0 for k in rel), "relative position tables are not zero"
    if rel: print(f"PanDerm: {len(rel)} relative-position tables not in checkpoint -> kept at zero (no effect)")
    backbone = [k for k in own if not k.startswith('head.') and 'relative_position_index' not in k
                and k != 'pos_embed' and k not in rel]
    loaded = [k for k in backbone if k in sd]
    print(f"PanDerm: loaded {len(loaded)} / {len(backbone)} backbone tensors | shape mismatch: {shape_bad[:5]} "
          f"| unused checkpoint keys: {res.unexpected_keys[:5]}")
    missing = [k for k in backbone if k not in sd]
    if missing: print("   not loaded:", missing[:10])
    assert len(loaded) >= 0.95 * len(backbone), "PanDerm weights did not load correctly - send this log"
    model.head = torch.nn.Identity()
    return model


class PanDermFeatures(torch.nn.Module):
    """PanDerm encoder returning the 768-d pooled feature (mean of patch tokens + LayerNorm)."""
    def __init__(s, drop_path):
        super().__init__()
        s.enc = load_panderm(ck[0], IMG, drop_path)
        s.num_features = 768
    def forward(s, x):
        return s.enc.forward_features(x, is_train=False)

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
        if MODEL == 'panderm_b':
            s.bb = PanDermFeatures(BB['drop_path'])
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)    # official PanDerm fine-tune setting
        else:
            s.bb = timm.create_model(BB['name'], pretrained=True, num_classes=0, **kw)
            cfg = timm.data.resolve_data_config({}, model=s.bb)
            mean, std = cfg['mean'], cfg['std']
        s.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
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

# ---------------- one training run ----------------
EMA_CLS = getattr(timm.utils, 'ModelEmaV3', None) or timm.utils.ModelEmaV2

def run(split_col, seed, ext=None):
    tag = f'nm_{MODEL}_{IMG}_{split_col}_s{seed}'
    done = f'{OUT}/metrics_{tag}.json'
    old = glob.glob(f'/kaggle/input/**/probs_test_{tag}.npy', recursive=True) if ON_KAGGLE else []
    if os.path.exists(done) or old:
        print(f"\n{tag}: already finished -> skipped ({done if os.path.exists(done) else old[0]})")
        return
    print(f"\n========== {tag} ==========")
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = get_loaders(split_col, seed)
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

    ckpt, last = f'{OUT}/{tag}.pt', f'{OUT}/{tag}_last.pt'
    best, wait, start, stopped, log, t_run = -1.0, 0, 0, False, [], 0.0
    if os.path.exists(last):                                    # continue an interrupted run
        st = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model']); ema.module.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); scaler.load_state_dict(st['scaler'])
        best, wait, start, stopped, log, t_run = st['best'], st['wait'], st['epoch'] + 1, st['stopped'], st['log'], st['t_run']
        torch.set_rng_state(st['rng_torch']); np.random.set_state(st['rng_np'])
        print(f"continuing from epoch {start + 1} (best validation macro F1 {best:.4f})")
        del st; gc.collect()

    for ep in range(start, E):
        if stopped:
            break
        model.train(); t0 = time.time(); losses = []
        for x, m, y in tr:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lossf(model(x.to(dev), m.to(dev)), y.to(dev))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ema.update(model); sched.step()
            losses.append(loss.item())
        mv = metrics(*predict(ema.module, va))
        sec = time.time() - t0; t_run += sec
        log.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)), val_acc=mv['acc'],
                        val_macro_f1=mv['macro_f1'], val_bal_acc=mv['bal_acc'], seconds=round(sec)))
        pd.DataFrame(log).to_csv(f'{OUT}/epoch_log_{tag}.csv', index=False)
        print(f"ep {ep + 1:02d} loss {np.mean(losses):.3f} val acc {mv['acc']:.4f} macroF1 {mv['macro_f1']:.4f} "
              f"bal_acc {mv['bal_acc']:.4f} ({sec:.0f}s)", flush=True)
        if ep + 1 >= C['min_ep']:                               # early stopping on validation macro F1
            if mv['macro_f1'] > best:
                best, wait = mv['macro_f1'], 0
                torch.save(ema.module.state_dict(), ckpt)
            else:
                wait += 1
                stopped = wait >= C['patience']
        torch.save({'model': model.state_dict(), 'ema': ema.module.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': ep, 'best': best,
                    'wait': wait, 'stopped': stopped, 'log': log, 't_run': t_run,
                    'rng_torch': torch.get_rng_state(), 'rng_np': np.random.get_state()}, last + '.tmp')
        os.replace(last + '.tmp', last)
        gc.collect(); torch.cuda.empty_cache()

    # ---- final evaluation of the checkpoint chosen on validation ----
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    Pv, Yv = predict(model, va, tta=True)
    P, Y = predict(model, te, tta=True)
    np.save(f'{OUT}/probs_val_{tag}.npy', Pv)
    np.save(f'{OUT}/probs_test_{tag}.npy', P)
    print(classification_report(Y, P.argmax(1), target_names=CLASSES, digits=3))
    res = dict(model=MODEL, split=split_col, seed=seed, epochs_run=len(log),
               best_epoch=int(np.argmax([r['val_macro_f1'] if r['epoch'] >= C['min_ep'] else -1 for r in log]) + 1),
               train_minutes=round(t_run / 60, 1), val=metrics(Pv, Yv), test=metrics(P, Y))
    print(f"INTERNAL ({split_col} test):", {k: round(v, 4) for k, v in res['test'].items()}, flush=True)
    if ext is not None:
        ext_imgs, ext_meta, ext_y = ext
        dl = DataLoader(DS(ext_imgs, ext_meta, ext_y, np.arange(len(ext_y)), test_tf),
                        batch_size=32, num_workers=2)
        Pe, Ye = predict(model, dl, tta=True)
        np.save(f'{OUT}/probs_isic2018_{tag}.npy', Pe)
        res['isic2018'] = metrics(Pe, Ye)
        print("EXTERNAL (ISIC 2018):", {k: round(v, 4) for k, v in res['isic2018'].items()}, flush=True)
    json.dump(res, open(done, 'w'), indent=2)
    save_result(tag, res)
    if os.path.exists(last):
        os.remove(last)
    print(f"{tag} finished in {t_run / 60:.0f} min of training")
    del model, ema, opt; gc.collect(); torch.cuda.empty_cache()

# ---------------- RUN ----------------
EXT = load_isic2018()
for split in SPLITS:
    for seed in SEEDS:
        run(split, seed, EXT)

if os.path.exists(RESULTS):
    rows = []
    for tag, r in json.load(open(RESULTS)).items():
        row = dict(tag=tag, test_acc=r['test']['acc'], test_bal_acc=r['test']['bal_acc'],
                   test_macro_f1=r['test']['macro_f1'], minutes=r['train_minutes'])
        if 'isic2018' in r:
            row.update(ext_acc=r['isic2018']['acc'], ext_macro_f1=r['isic2018']['macro_f1'])
        rows.append(row)
    print("\nAll Phase 3a results in this folder:")
    print(pd.DataFrame(rows).set_index('tag').round(4).to_string())
