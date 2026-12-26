# ======================================================================
#  PHASE 3b - PART B: MULTI-PHOTO LESION MODEL (the new method of the paper)
#
#  One model looks at ALL dermoscopic photos of the same lesion and gives
#  ONE diagnosis per lesion.
#    backbone      : Swin-S, 384 px (chosen on validation in Part A)
#    photo head    : a diagnosis for every single photo
#    lesion head   : learned (gated) attention over the photos of a lesion  (N1)
#    consistency   : photos of the same lesion should agree (loss)          (N2)
#    photo dropout : random 1..P_MAX photos per lesion in training           (N3)
#    disagreement  : spread between the photos of a lesion is saved for referral (N4)
#
#  Training data : HAM10000 (lesion split B, same as Part A) + BCN20000
#                  (lesion split made the same way). No lesion is in two subsets.
#  Tests         : HAM10000 test, BCN20000 test, ISIC 2018 (external).
#  Every run also reports the simple baselines from the SAME model:
#    first = one photo per lesion, avg = mean of photo probabilities
#    (Hekler 2023 style), max, vote - so the comparison is paired.
#
#  Model choice and early stopping use VALIDATION only (lesion-level macro F1
#  of the attention head; for the single-photo baseline, of the simple average). Test sets and ISIC 2018 are never used for tuning.
#  Safe to stop and re-run: finished runs are skipped, unfinished ones continue.
# ======================================================================

# ------------------------------ SETTINGS ------------------------------
SEEDS      = [0, 1]          # about 2.5-3.5 h per seed on a T4 -> 2 seeds per session
TRAIN_ON   = 'ham+bcn'       # 'ham+bcn' (main) | 'ham' | 'bcn'  (cross-dataset runs)
P_MAX      = 4               # max photos of one lesion per training step; 1 = single-photo BASELINE
PHOTO_DROP = True            # N3: random 1..P_MAX photos per lesion (False = always P_MAX)
LOSS_CONS  = 0.5             # N2: weight of the consistency loss (0 = ablation)
W_PHOTO    = 0.5             # weight of the photo-level loss
BCN_METASTASIS = 'drop'      # 'drop' or 'mel'    (melanoma metastasis, 633 images)
BCN_SCC        = 'akiec'     # 'akiec' or 'drop'  (squamous cell carcinoma, 559 images)
                             # scar (314 images) and unlabelled images are always dropped
IMG = 384
BS  = 16                     # photos per training step (lowered to 8 if "CUDA out of memory")
#
#  RUN PLAN (change only the lines above):
#   main  : P_MAX=4, PHOTO_DROP=True,  LOSS_CONS=0.5, TRAIN_ON='ham+bcn', seeds 0-4
#   base  : P_MAX=1, PHOTO_DROP=False, LOSS_CONS=0,   TRAIN_ON='ham+bcn', seeds 0-4
#           (normal single-photo model; its 'avg' result = the simple-average method)
#   no N2 : P_MAX=4, PHOTO_DROP=True,  LOSS_CONS=0,   TRAIN_ON='ham+bcn', seeds 0-2
#   cross : main settings with TRAIN_ON='ham' and TRAIN_ON='bcn',         seeds 0-2
#  Inputs needed: HAM10000, ISIC 2018 test, bcn20000-zip. GPU T4 on.
# ======================================================================

import os, glob, json, time, zipfile, gc, sys
T_START = time.time()
ON_KAGGLE = 'KAGGLE_KERNEL_RUN_TYPE' in os.environ
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
import torchvision.transforms as T
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score, roc_curve, classification_report)

assert torch.cuda.is_available(), "No GPU! Kaggle: Settings -> Accelerator -> GPU T4 x2"
print("GPU:", torch.cuda.get_device_name(0))
dev = 'cuda'

BB = dict(name='swin_small_patch4_window7_224.ms_in22k_ft_in1k', lr_bb=3e-5, drop_path=0.2,
          kw=dict(img_size=384, window_size=12))
C = dict(power=0.5, lr_new=5e-4, wd=0.05, ls=0.1, drop=0.3, epochs=20, min_ep=8, patience=5,
         ema=0.999, clip=1.0)
assert TRAIN_ON in ('ham+bcn', 'ham', 'bcn') and P_MAX >= 1
CFG = f"{TRAIN_ON.replace('+', '')}_p{P_MAX}{'d' if PHOTO_DROP and P_MAX > 1 else 'f'}_c{LOSS_CONS:g}"
SELECT = 'attn' if P_MAX > 1 else 'avg'   # head used for early stopping (baseline = simple average)
print("Part B config:", CFG, "| early stopping on validation", SELECT, "| recipe:", C, "| batch", BS, "photos | image", IMG)

# ------------------------------ paths ------------------------------
OUT = '/kaggle/working'
os.makedirs(OUT, exist_ok=True)
ham_meta = glob.glob('/kaggle/input/**/HAM10000_metadata.csv', recursive=True)[0]
bcn_meta = (glob.glob('/kaggle/input/**/metadata_bcn20000.csv', recursive=True) or
            glob.glob('/kaggle/input/**/bcn20000/**/metadata.csv', recursive=True))
assert bcn_meta, "BCN20000 not found: add the dataset 'bcn20000-zip' as input"
bcn_meta = bcn_meta[0]
ISIC_DIRS = sorted({os.path.dirname(p) for p in
                    glob.glob('/kaggle/input/**/*Task3_Test_GroundTruth*', recursive=True)})
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
K, MEL = len(CLASSES), CLASSES.index('mel')
CI = {c: i for i, c in enumerate(CLASSES)}

# ------------------------------ HAM10000 (split B, identical to Part A) ------------------------------
root = os.path.dirname(ham_meta)
paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(root, '**', '*.jpg'), recursive=True)}
ham = pd.read_csv(ham_meta)
ham['path'] = ham['image_id'].map(paths)
assert ham['path'].isna().sum() == 0, "some HAM10000 images are missing"
f = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=11)
         .split(ham, ham['dx'], groups=ham['lesion_id']))
ham['split'] = 'train'; ham.loc[f[0][1], 'split'] = 'test'; ham.loc[f[1][1], 'split'] = 'val'
assert ham['split'].value_counts().to_dict() == {'train': 7149, 'test': 1443, 'val': 1423}
ham = pd.DataFrame(dict(src='ham', image_id=ham['image_id'], lesion=('ham_' + ham['lesion_id']),
                        dx=ham['dx'], split=ham['split'], path=ham['path']))

# ------------------------------ BCN20000 (labels mapped to the 7 HAM classes) ------------------------------
bm = pd.read_csv(bcn_meta)
bdir = os.path.dirname(bcn_meta)
bpaths = {os.path.splitext(os.path.basename(p))[0]: p
          for p in glob.glob(os.path.join(bdir, '**', '*.jpg'), recursive=True)}
def bcn_label(r):
    if pd.isna(r.get('diagnosis_1')):
        return None                                           # unlabelled image
    d2 = str(r.get('diagnosis_2', '')).lower(); d3 = str(r.get('diagnosis_3', '')).lower()
    if 'vascular' in d2: return 'vasc'
    if d3.startswith('nevus'): return 'nv'
    if 'melanoma metastasis' in d3: return 'mel' if BCN_METASTASIS == 'mel' else None
    if d3.startswith('melanoma'): return 'mel'
    if 'basal cell' in d3: return 'bcc'
    if 'seborrheic' in d3 or 'solar lentigo' in d3: return 'bkl'
    if 'actinic' in d3: return 'akiec'
    if 'squamous' in d3: return 'akiec' if BCN_SCC == 'akiec' else None
    if 'dermatofibroma' in d3: return 'df'
    return None                                               # scar and anything else
bm['dx'] = bm.apply(bcn_label, axis=1)
print("BCN20000 rows:", len(bm), "| used:", bm['dx'].notna().sum(),
      "| dropped:", bm['dx'].isna().sum(), "(unlabelled, scar"
      + (", metastasis" if BCN_METASTASIS == 'drop' else "") + (", scc" if BCN_SCC == 'drop' else "") + ")")
bm = bm[bm['dx'].notna()].reset_index(drop=True)
bm['path'] = bm['isic_id'].map(bpaths)
assert bm['path'].isna().sum() == 0, "some BCN20000 images are missing"
f = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=11)
         .split(bm, bm['dx'], groups=bm['lesion_id']))
bm['split'] = 'train'; bm.loc[f[0][1], 'split'] = 'test'; bm.loc[f[1][1], 'split'] = 'val'
bcn = pd.DataFrame(dict(src='bcn', image_id=bm['isic_id'], lesion=('bcn_' + bm['lesion_id']),
                        dx=bm['dx'], split=bm['split'], path=bm['path']))
print("BCN20000 classes:", bcn['dx'].value_counts().to_dict())

# ------------------------------ ISIC 2018 (external) ------------------------------
def find_isic2018():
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
        if 'lesion_id' not in gt.columns:
            print("WARNING: ISIC 2018 file has no lesion_id -> every image counted as its own lesion")
            gt['lesion_id'] = gt['image_id']
        return pd.DataFrame(dict(src='isic', image_id=gt['image_id'], lesion=('isic_' + gt['lesion_id'].astype(str)),
                                 dx=gt['dx'], split='ext', path=gt['path']))
    print("WARNING: ISIC 2018 not found -> external test skipped. Add the ISIC 2018 dataset.")
    return None
isic = find_isic2018()

ALL = pd.concat([d for d in (ham, bcn, isic) if d is not None], ignore_index=True)
ALL['y'] = ALL['dx'].map(CI)
assert ALL['y'].notna().all()
ALL['y'] = ALL['y'].astype(int)
if not os.path.exists(f'{OUT}/partB_splits.csv'):
    ALL[['src', 'image_id', 'lesion', 'dx', 'split']].to_csv(f'{OUT}/partB_splits.csv', index=False)
for s in ('ham', 'bcn'):
    d = ALL[ALL.src == s]
    tr_les = set(d.loc[d.split == 'train', 'lesion'])
    les_n = d.groupby('lesion').size()
    print(f"{s}: images {d.split.value_counts().to_dict()} | lesions {d.groupby('split').lesion.nunique().to_dict()} "
          f"| lesions with >=2 photos: {(les_n >= 2).sum()} / {len(les_n)} "
          f"| test lesions also in train: {d.loc[d.split == 'test', 'lesion'].isin(tr_les).sum()}")

def load(p):
    return np.array(Image.open(p).convert('RGB').resize((IMG, IMG), Image.BICUBIC))
t0 = time.time()
IMGS = np.empty((len(ALL), IMG, IMG, 3), dtype=np.uint8)   # filled in place (no double memory)
def _fill(i): IMGS[i] = load(ALL['path'].iat[i])
with ThreadPoolExecutor(8) as ex:
    list(ex.map(_fill, range(len(ALL))))
print(f"Images in RAM: {IMGS.shape} ({IMGS.nbytes / 1e9:.1f} GB, {time.time() - t0:.0f}s)")
Y_ALL = ALL['y'].values

def lesion_groups(mask):
    """list of photo-index arrays (one per lesion) + lesion keys + lesion labels"""
    d = ALL[mask]
    g = d.groupby('lesion', sort=True).indices
    keys = sorted(g)
    idx = [d.index.values[g[k]] for k in keys]
    return idx, np.array(keys), np.array([Y_ALL[i[0]] for i in idx])

train_srcs = ['ham', 'bcn'] if TRAIN_ON == 'ham+bcn' else [TRAIN_ON]
TR = lesion_groups(ALL.src.isin(train_srcs) & (ALL.split == 'train'))
VA = lesion_groups(ALL.src.isin(train_srcs) & (ALL.split == 'val'))     # validation: training sources only
EVAL_SETS = {'val': VA,
             'ham_test': lesion_groups((ALL.src == 'ham') & (ALL.split == 'test')),
             'bcn_test': lesion_groups((ALL.src == 'bcn') & (ALL.split == 'test'))}
if isic is not None:
    EVAL_SETS['isic2018'] = lesion_groups(ALL.src == 'isic')
print("train lesions:", len(TR[0]), "| val lesions:", len(VA[0]),
      "|", {k: len(v[0]) for k, v in EVAL_SETS.items()})

# ------------------------------ lesion bags for training ------------------------------
train_tf = T.Compose([
    T.ToPILImage(),
    T.RandomResizedCrop(IMG, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5),
    T.RandomApply([T.RandomRotation(30)], p=0.5),
    T.RandomApply([T.ColorJitter(0.2, 0.3, 0.1, 0.02)], p=0.5),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.3),
    T.ToTensor()])

class BagBatches:
    """each step: lesions drawn with square-root class balancing; for each lesion 1..P_MAX of
    its photos (photo dropout); lesions packed until BS photos are used"""
    def __init__(s, groups, labels, seed, epoch):
        s.groups, s.labels, s.seed, s.epoch = groups, labels, seed, epoch
    def plan(s):
        rng = np.random.RandomState(s.seed * 1000 + s.epoch)
        cnt = np.bincount(s.labels, minlength=K).astype(float)
        w = cnt[s.labels] ** (-C['power']); w /= w.sum()
        batches, batch, used = [], [], 0
        for L in rng.choice(len(s.groups), size=len(s.groups), replace=True, p=w):
            ph = s.groups[L]; kmax = min(len(ph), P_MAX)
            k = rng.randint(1, kmax + 1) if (PHOTO_DROP and kmax > 1) else kmax
            sel = tuple(int(i) for i in rng.choice(ph, size=k, replace=False))
            if used + k > BS and batch:
                batches.append(batch); batch, used = [], 0
            batch.append((int(s.labels[L]), sel)); used += k
        if used >= 2: batches.append(batch)                    # skip a last step with a single photo
        return batches
    def __iter__(s): return iter(s.plan())
    def __len__(s): return len(s.plan())

class BagDS(Dataset):
    def __len__(s): return len(Y_ALL)
    def __getitem__(s, item):
        y, sel = item
        return torch.stack([train_tf(IMGS[j]) for j in sel]), y

def collate(items):
    x = torch.cat([it[0] for it in items])
    b = torch.cat([torch.full((it[0].shape[0],), i, dtype=torch.long) for i, it in enumerate(items)])
    return x, b, torch.tensor([it[1] for it in items])

# ------------------------------ model ------------------------------
class MultiPhotoNet(nn.Module):
    def __init__(s, att_dim=128):
        super().__init__()
        kw = dict(BB['kw']); kw['drop_path_rate'] = BB['drop_path']
        s.bb = timm.create_model(BB['name'], pretrained=True, num_classes=0, **kw)
        cfg = timm.data.resolve_data_config({}, model=s.bb)
        s.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1))
        D = s.bb.num_features
        s.drop = nn.Dropout(C['drop'])
        s.photo_head = nn.Linear(D, K)
        s.att_V, s.att_U, s.att_w = nn.Linear(D, att_dim), nn.Linear(D, att_dim), nn.Linear(att_dim, 1)
        s.lesion_head = nn.Linear(D, K)
    def encode(s, x):
        return s.bb((x - s.mean) / s.std)
    def pool(s, f, b, nb):
        """gated attention over the photos of each lesion (b = lesion index of every photo)"""
        f = f.float()
        a = s.att_w(torch.tanh(s.att_V(f)) * torch.sigmoid(s.att_U(f))).squeeze(1).float()
        a = a - a.max()
        e = a.exp()
        w = e / torch.zeros(nb, device=f.device).index_add_(0, b, e)[b]
        z = torch.zeros(nb, f.size(1), device=f.device).index_add_(0, b, w[:, None] * f)
        return s.lesion_head(s.drop(z)), w
    def forward(s, x, b, nb):
        f = s.encode(x)
        les_logits, w = s.pool(f, b, nb)
        return s.photo_head(s.drop(f)), les_logits, w

def consistency(photo_logits, b, nb):
    """N2: mean KL(photo || lesion mean) over lesions with >= 2 photos in the step"""
    p = torch.softmax(photo_logits.float(), 1)
    cnt = torch.bincount(b, minlength=nb).float()
    m = torch.zeros(nb, K, device=p.device).index_add_(0, b, p) / cnt[:, None]
    kl = (p * (torch.log(p + 1e-8) - torch.log(m[b] + 1e-8))).sum(1)
    mask = cnt[b] >= 2
    return kl[mask].mean() if mask.any() else photo_logits.sum() * 0.0

# ------------------------------ evaluation ------------------------------
@torch.no_grad()
def embed(model, idx, tta):
    model.eval(); feats = []
    for i in range(0, len(idx), 32):
        x = torch.from_numpy(IMGS[idx[i:i + 32]]).to(dev).permute(0, 3, 1, 2).float().div_(255)
        views = (x, x.flip(3), x.flip(2), x.flip(2).flip(3)) if tta else (x,)
        with torch.autocast('cuda', dtype=torch.float16):
            feats.append((sum(model.encode(v).float() for v in views) / len(views)).cpu())
    return torch.cat(feats)

@torch.no_grad()
def evaluate(model, groups, tta):
    """all outputs for one evaluation set, at lesion level and photo level"""
    idx_list = groups[0]
    flat = np.concatenate(idx_list)
    b = np.concatenate([np.full(len(g), i) for i, g in enumerate(idx_list)])
    Fe = embed(model, flat, tta)
    P_photo = torch.softmax(model.photo_head(Fe.to(dev)).float(), 1).cpu().numpy()
    P_attn, W = [], []
    for s0 in range(0, len(idx_list), 512):                  # lesions in chunks
        sel = (b >= s0) & (b < s0 + 512)
        bb = torch.from_numpy(b[sel] - s0).to(dev)
        lg, w = model.pool(Fe[sel].to(dev), bb, int(bb.max()) + 1)
        P_attn.append(torch.softmax(lg.float(), 1).cpu()); W.append(w.cpu())
    P_attn, W = torch.cat(P_attn).numpy(), torch.cat(W).numpy()
    nL = len(idx_list)
    n_ph = np.bincount(b, minlength=nL)
    P_avg = np.zeros((nL, K)); np.add.at(P_avg, b, P_photo); P_avg /= n_ph[:, None]
    P_max = np.full((nL, K), -1.0); np.maximum.at(P_max, b, P_photo); P_max /= P_max.sum(1, keepdims=True)
    votes = np.zeros((nL, K)); np.add.at(votes, (b, P_photo.argmax(1)), 1.0)
    P_vote = votes + 1e-3 * P_avg; P_vote /= P_vote.sum(1, keepdims=True)  # ties -> mean probability
    rng = np.random.RandomState(0)
    first = np.array([rng.randint(n) for n in n_ph]) + np.concatenate([[0], np.cumsum(n_ph)[:-1]])
    P_first = P_photo[first]
    kl = (P_photo * (np.log(P_photo + 1e-8) - np.log(P_avg[b] + 1e-8))).sum(1)
    disagree = np.zeros(nL); np.add.at(disagree, b, kl); disagree /= n_ph
    return dict(y=groups[2], keys=groups[1], n_photos=n_ph, P_first=P_first, P_avg=P_avg, P_max=P_max,
                P_vote=P_vote, P_attn=P_attn, disagree=disagree,
                photo_index=flat, photo_lesion=b, P_photo=P_photo, attn_weight=W,
                y_photo=Y_ALL[flat])

def metrics(P, Y):
    P = np.nan_to_num(P, nan=1.0 / K); pred = P.argmax(1)
    out = dict(n=int(len(Y)), acc=float(accuracy_score(Y, pred)),
               bal_acc=float(balanced_accuracy_score(Y, pred)),
               macro_f1=float(f1_score(Y, pred, average='macro')),
               weighted_f1=float(f1_score(Y, pred, average='weighted')))
    if (Y == MEL).any() and (Y != MEL).any():
        fpr, tpr, _ = roc_curve((Y == MEL).astype(int), P[:, MEL])
        out['mel_recall'] = float(recall_score(Y, pred, labels=[MEL], average='macro'))
        out['mel_sens_spec90'] = float(tpr[np.searchsorted(fpr, 0.10, side='right') - 1])
    aucs = [roc_auc_score((Y == c).astype(int), P[:, c]) for c in range(K) if 0 < (Y == c).sum() < len(Y)]
    out['macro_auc'] = float(np.mean(aucs)) if aucs else float('nan')
    return out

METHODS = ['first', 'avg', 'max', 'vote', 'attn']
def summarise(R):
    res = {m: metrics(R[f'P_{m}'], R['y']) for m in METHODS}
    for grp, sel in (('single', R['n_photos'] == 1), ('multi', R['n_photos'] >= 2)):
        if sel.sum() > 0:
            res[grp] = {m: metrics(R[f'P_{m}'][sel], R['y'][sel]) for m in ('first', 'avg', 'attn')}
    res['photo_level'] = metrics(R['P_photo'], R['y_photo'])               # every photo on its own
    res['attn_to_photos'] = metrics(R['P_attn'][R['photo_lesion']], R['y_photo'])  # lesion answer given to each photo
    return res

RESULTS = f'{OUT}/results_phase3b.json'
def save_result(tag, res):
    allres = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    allres[tag] = res
    json.dump(allres, open(RESULTS, 'w'), indent=2)

# ------------------------------ one training run ------------------------------
EMA_CLS = getattr(timm.utils, 'ModelEmaV3', None) or timm.utils.ModelEmaV2

def run(seed):
    tag = f'mp_swin_s_{IMG}_{CFG}_s{seed}'
    done = f'{OUT}/metrics_{tag}.json'
    old = glob.glob(f'/kaggle/input/**/metrics_{tag}.json', recursive=True)
    if os.path.exists(done) or old:
        print(f"\n{tag}: already finished -> skipped"); return
    print(f"\n========== {tag} ==========")
    torch.manual_seed(seed); np.random.seed(seed)
    model = MultiPhotoNet().to(dev)
    ema = EMA_CLS(model, decay=C['ema'])
    opt = torch.optim.AdamW([
        {'params': model.bb.parameters(), 'lr': BB['lr_bb']},
        {'params': [p for n, p in model.named_parameters() if not n.startswith('bb.')], 'lr': C['lr_new']}],
        weight_decay=C['wd'])
    steps_ep = len(BagBatches(TR[0], TR[2], seed, 0))
    E = C['epochs']; total, warm = E * steps_ep, steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                    else 0.5 * (1 + np.cos(np.pi * min(1.0, (s - warm) / (total - warm)))))
    scaler = torch.amp.GradScaler('cuda')
    ce = nn.CrossEntropyLoss(label_smoothing=C['ls'])

    ckpt, last = f'{OUT}/{tag}.pt', f'{OUT}/{tag}_last.pt'
    best, wait, start, stopped, log, t_run = -1.0, 0, 0, False, [], 0.0
    if os.path.exists(last):
        st = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model']); ema.module.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); scaler.load_state_dict(st['scaler'])
        best, wait, start, stopped, log, t_run = st['best'], st['wait'], st['epoch'] + 1, st['stopped'], st['log'], st['t_run']
        print(f"continuing from epoch {start + 1} (best validation macro F1 {best:.4f})")
        del st; gc.collect()

    print(f"{steps_ep} steps per epoch")
    for ep in range(start, E):
        if stopped: break
        model.train(); t0 = time.time(); L1, L2, L3, nbad = [], [], [], 0
        dl = DataLoader(BagDS(), batch_sampler=BagBatches(TR[0], TR[2], seed, ep), collate_fn=collate,
                        num_workers=2, pin_memory=True)
        for x, b, y in dl:
            x, b, y = x.to(dev, non_blocking=True), b.to(dev), y.to(dev)
            nb = len(y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                photo_logits, les_logits, _ = model(x, b, nb)
                l_les = ce(les_logits.float(), y)
                l_ph = ce(photo_logits.float(), y[b])
                l_cons = consistency(photo_logits, b, nb) if LOSS_CONS > 0 else photo_logits.sum() * 0.0
                loss = l_les + W_PHOTO * l_ph + LOSS_CONS * l_cons
            if not torch.isfinite(loss):
                nbad += 1; opt.zero_grad(set_to_none=True); sched.step(); continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), C['clip'])
            scaler.step(opt); scaler.update(); ema.update(model); sched.step()
            L1.append(l_les.item()); L2.append(l_ph.item()); L3.append(l_cons.item())
        R = evaluate(ema.module, VA, tta=False)
        mv, mavg = metrics(R[f'P_{SELECT}'], R['y']), metrics(R['P_avg'], R['y'])
        sec = time.time() - t0; t_run += sec
        log.append(dict(epoch=ep + 1, loss_lesion=float(np.mean(L1)), loss_photo=float(np.mean(L2)),
                        loss_cons=float(np.mean(L3)), val_acc=mv['acc'], val_macro_f1=mv['macro_f1'],
                        val_bal_acc=mv['bal_acc'], val_avg_macro_f1=mavg['macro_f1'],
                        skipped=nbad, seconds=round(sec)))
        pd.DataFrame(log).to_csv(f'{OUT}/epoch_log_{tag}.csv', index=False)
        print(f"ep {ep + 1:02d} loss les {np.mean(L1):.3f} photo {np.mean(L2):.3f} cons {np.mean(L3):.3f} | "
              f"val (lesions) {SELECT} acc {mv['acc']:.4f} F1 {mv['macro_f1']:.4f} | avg F1 {mavg['macro_f1']:.4f} "
              f"({sec:.0f}s{', skipped ' + str(nbad) if nbad else ''})", flush=True)
        if ep + 1 >= C['min_ep']:
            if mv['macro_f1'] > best:
                best, wait = mv['macro_f1'], 0
                torch.save(ema.module.state_dict(), ckpt)
            else:
                wait += 1; stopped = wait >= C['patience']
        torch.save({'model': model.state_dict(), 'ema': ema.module.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': ep, 'best': best,
                    'wait': wait, 'stopped': stopped, 'log': log, 't_run': t_run}, last + '.tmp')
        os.replace(last + '.tmp', last)
        del dl; gc.collect(); torch.cuda.empty_cache()

    # ---- final evaluation of the checkpoint chosen on validation (4-flip TTA) ----
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    res = dict(model='mp_swin_s', config=CFG, train_on=TRAIN_ON, p_max=P_MAX, photo_drop=PHOTO_DROP,
               loss_cons=LOSS_CONS, w_photo=W_PHOTO, bcn_metastasis=BCN_METASTASIS, bcn_scc=BCN_SCC,
               selected_on=SELECT, seed=seed, epochs_run=len(log),
               best_epoch=int(np.argmax([r['val_macro_f1'] if r['epoch'] >= C['min_ep'] else -1 for r in log]) + 1),
               train_minutes=round(t_run / 60, 1))
    for name, groups in EVAL_SETS.items():
        R = evaluate(model, groups, tta=True)
        np.savez_compressed(f'{OUT}/outputs_{name}_{tag}.npz', **R)
        res[name] = summarise(R)
        r = res[name]
        print(f"\n{name}: {len(R['y'])} lesions ({(R['n_photos'] >= 2).sum()} with >=2 photos), "
              f"{len(R['y_photo'])} photos")
        for m in METHODS:
            print(f"   lesion-level {m:5s}: acc {r[m]['acc']:.4f}  bal_acc {r[m]['bal_acc']:.4f}  "
                  f"macroF1 {r[m]['macro_f1']:.4f}  mel_recall {r[m].get('mel_recall', float('nan')):.3f}")
        if 'multi' in r:
            print(f"   multi-photo lesions only: first {r['multi']['first']['acc']:.4f} | "
                  f"avg {r['multi']['avg']['acc']:.4f} | attn {r['multi']['attn']['acc']:.4f}")
        print(f"   photo-level: each photo {r['photo_level']['acc']:.4f} | lesion answer per photo "
              f"{r['attn_to_photos']['acc']:.4f}", flush=True)
        if name == 'ham_test':
            print(classification_report(R['y'], R['P_attn'].argmax(1), labels=list(range(K)),
                                        target_names=CLASSES, digits=3, zero_division=0))
    json.dump(res, open(done, 'w'), indent=2)
    save_result(tag, res)
    if os.path.exists(last): os.remove(last)
    print(f"{tag} finished in {t_run / 60:.0f} min of training")
    del model, ema, opt; gc.collect(); torch.cuda.empty_cache()

# ------------------------------ RUN ------------------------------
for seed in SEEDS:
    hours = (time.time() - T_START) / 3600
    if hours > 7.5:
        print(f"\nStopping before seed {seed}: {hours:.1f} h used (Kaggle limit 12 h). Run it in the next session.")
        break
    try:
        run(seed)
    except torch.cuda.OutOfMemoryError:
        if BS <= 8: raise
        print("CUDA out of memory -> retrying this seed with 8 photos per step")
        gc.collect(); torch.cuda.empty_cache(); BS = 8
        run(seed)

if os.path.exists(RESULTS):
    rows = []
    for tag, r in json.load(open(RESULTS)).items():
        for s in ('ham_test', 'bcn_test', 'isic2018'):
            if s in r:
                rows.append(dict(tag=tag, set=s, **{f'{m}_acc': r[s][m]['acc'] for m in METHODS},
                                 **{f'{m}_F1': r[s][m]['macro_f1'] for m in ('avg', 'attn')}))
    print("\nAll Part B results in this folder (lesion level):")
    print(pd.DataFrame(rows).set_index(['tag', 'set']).round(4).to_string())
