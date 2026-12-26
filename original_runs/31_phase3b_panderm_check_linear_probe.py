# ======================================================================
#  PHASE 3b - STEP 0: PanDerm check + linear probe (no fine-tuning)
#
#  1. Loads the PanDerm_Base foundation model (ViT-B/16, 224 px) and checks
#     that the pretrained weights really loaded.
#  2. Extracts frozen PanDerm features for all HAM10000 images and the
#     ISIC 2018 test set (saved, so later steps can reuse them).
#  3. Linear probe (logistic regression on the frozen features) on the random
#     split A2 and the lesion split B. C and class weighting are chosen on the
#     validation set only. Every probe is also tested on ISIC 2018.
#
#  Kaggle inputs: HAM10000, ISIC 2018 Task 3 test.
#  PanDerm weights: attach a Kaggle dataset with panderm_bb_data6_checkpoint-499.pth
#  (from the official PanDerm Google Drive link), or switch Internet ON in the
#  notebook settings and the script downloads it.
#  PanDerm code: downloaded from GitHub (Internet ON), or attach the repo as a dataset.
#  Licence: PanDerm is CC-BY-NC-ND 4.0 (research use; fine-tuned weights not shared).
# ======================================================================
IMG = 224
BS = 64
PANDERM_GDRIVE_ID = '17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB'      # PanDerm_Base (ViT-B/16), official README
SPLITS = ['splitA2', 'splitB']
# ======================================================================

import os, glob, json, time, zipfile, subprocess, sys
import numpy as np, pandas as pd
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score, roc_curve)

assert torch.cuda.is_available(), "No GPU! Kaggle: Settings -> Accelerator -> GPU T4 x2 or P100"
print("GPU:", torch.cuda.get_device_name(0))
dev = 'cuda'
OUT = '/kaggle/working'

# ---------------- PanDerm code ----------------
code = glob.glob('/kaggle/input/**/classification/models/modeling_finetune.py', recursive=True)
if not code:
    if not os.path.exists('/kaggle/working/_panderm_repo'):
        r = subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/SiyuanYan1/PanDerm',
                            '/kaggle/working/_panderm_repo'], capture_output=True, text=True)
        assert r.returncode == 0, ("Could not download the PanDerm code. Turn Internet ON "
                                   "(notebook Settings -> Internet) or attach the PanDerm repo as a dataset.\n" + r.stderr)
    code = ['/kaggle/working/_panderm_repo/classification/models/modeling_finetune.py']
sys.path.insert(0, os.path.dirname(code[0]))
from modeling_finetune import panderm_base_patch16_224_finetune
print("PanDerm code:", code[0])

# ---------------- PanDerm weights ----------------
ck = [p for p in glob.glob('/kaggle/input/**/*.pth', recursive=True) if 'panderm' in os.path.basename(p).lower()]
if not ck:
    subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'gdown'])
    import gdown
    dst = '/kaggle/working/_panderm_base.pth'
    if not os.path.exists(dst):
        gdown.download(id=PANDERM_GDRIVE_ID, output=dst, quiet=False)
    assert os.path.exists(dst) and os.path.getsize(dst) > 100e6, (
        "PanDerm weights could not be downloaded. Download them from the PanDerm GitHub page "
        "(PanDerm_Base Google Drive link) and attach them as a Kaggle dataset.")
    ck = [dst]
print("PanDerm weights:", ck[0], f"({os.path.getsize(ck[0]) / 1e6:.0f} MB)")

def load_panderm(path):
    """Builds PanDerm_Base and loads the pretrained encoder, following the key handling
    of the official run_class_finetuning.py (encoder. prefix, norm -> fc_norm, drop decoder/teacher)."""
    model = panderm_base_patch16_224_finetune(
        pretrained=False, num_classes=7, drop_rate=0., drop_path_rate=0.1, attn_drop_rate=0.,
        drop_block_rate=None, use_mean_pooling=True, init_scale=0.001, use_rel_pos_bias=True,
        init_values=0.1, lin_probe=False)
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
    backbone = [k for k in own if not k.startswith('head.') and 'relative_position_index' not in k and k != 'pos_embed']
    loaded = [k for k in backbone if k in sd]
    print(f"PanDerm: loaded {len(loaded)} / {len(backbone)} backbone tensors | shape mismatch: {shape_bad[:5]} "
          f"| unused checkpoint keys: {res.unexpected_keys[:5]}")
    missing = [k for k in backbone if k not in sd]
    if missing: print("   not loaded:", missing[:10])
    assert len(loaded) >= 0.95 * len(backbone), "PanDerm weights did not load correctly - send this log"
    return model.to(dev).eval()

model = load_panderm(ck[0])

# ---------------- HAM10000 + the two splits (identical to scripts 27-30) ----------------
meta_path = glob.glob('/kaggle/input/**/HAM10000_metadata.csv', recursive=True)[0]
root = os.path.dirname(meta_path)
paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(root, '**', '*.jpg'), recursive=True)}
df = pd.read_csv(meta_path)
df['path'] = df['image_id'].map(paths)
assert df['path'].isna().sum() == 0
f = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=11).split(df, df['dx'], groups=df['lesion_id']))
df['splitB'] = 'train'; df.loc[f[0][1], 'splitB'] = 'test'; df.loc[f[1][1], 'splitB'] = 'val'
assert df['splitB'].value_counts().to_dict() == {'train': 7149, 'test': 1443, 'val': 1423}
tr2, rest = train_test_split(df.index, test_size=0.30, stratify=df['dx'], random_state=42)
va2, te2 = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, 'dx'], random_state=42)
df['splitA2'] = 'train'; df.loc[va2, 'splitA2'] = 'val'; df.loc[te2, 'splitA2'] = 'test'
CLASSES = sorted(df['dx'].unique())
Y = df['dx'].map({c: i for i, c in enumerate(CLASSES)}).values
MEL = CLASSES.index('mel')

# ---------------- ISIC 2018 ----------------
def isic2018_table():
    for d in sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/*Task3_Test_GroundTruth*', recursive=True)}):
        gts = glob.glob(f'{d}/**/*Task3_Test_GroundTruth*', recursive=True)
        img_paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{d}/**/*.jpg', recursive=True)}
        if not img_paths:
            zips = glob.glob(f'{d}/**/*Test_Images*.zip', recursive=True)
            if not zips: continue
            zipfile.ZipFile(zips[0]).extractall('/tmp/isic2018_test')
            img_paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob('/tmp/isic2018_test/**/*.jpg', recursive=True)}
        gt = pd.read_csv(gts[0], sep=None, engine='python')
        gt.columns = [c.strip() for c in gt.columns]
        gt['dx'] = gt['dx'].str.strip().str.lower()
        gt['path'] = gt['image_id'].map(img_paths)
        return gt[gt['path'].notna()].reset_index(drop=True)
    raise SystemExit("ISIC 2018 files not found - add the ISIC 2018 dataset to the notebook")
ext = isic2018_table()
Y_EXT = ext['dx'].map({c: i for i, c in enumerate(CLASSES)}).values
print(f"HAM10000: {len(df)} images | ISIC 2018: {len(ext)} images")

# ---------------- frozen features ----------------
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)     # ImageNet mean/std,
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)      # as in the official fine-tune example

def load(p):
    return np.array(Image.open(p).convert('RGB').resize((IMG, IMG), Image.BICUBIC))

@torch.no_grad()
def features(paths_list):
    out = []
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(paths_list), BS):
            x = np.stack(list(ex.map(load, paths_list[i:i + BS])))
            x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float().div(255)
            x = (x - MEAN) / STD
            with torch.autocast('cuda', dtype=torch.float16):
                f1 = model.forward_features(x, is_train=False)
                f2 = model.forward_features(x.flip(3), is_train=False)          # + horizontal flip
            out.append(((f1.float() + f2.float()) / 2).cpu().numpy())
    return np.concatenate(out)

t0 = time.time()
F_HAM = features(list(df['path'])); F_EXT = features(list(ext['path']))
print(f"features: HAM {F_HAM.shape}, ISIC 2018 {F_EXT.shape} ({time.time() - t0:.0f}s)")
np.save(f'{OUT}/feats_ham10000_panderm_base.npy', F_HAM.astype(np.float16))
np.save(f'{OUT}/feats_isic2018_panderm_base.npy', F_EXT.astype(np.float16))
df[['image_id', 'lesion_id', 'dx', 'splitA2', 'splitB']].to_csv(f'{OUT}/ham_order_panderm_features.csv', index=False)
ext[[c for c in ['image_id', 'lesion_id', 'dx'] if c in ext.columns]].to_csv(f'{OUT}/isic2018_order_panderm_features.csv', index=False)

# ---------------- linear probe ----------------
def metrics(P, Yt):
    pred = P.argmax(1)
    fpr, tpr, _ = roc_curve((Yt == MEL).astype(int), P[:, MEL])
    sens_at = lambda spec: float(tpr[np.searchsorted(fpr, 1 - spec, side='right') - 1])
    return dict(acc=float(accuracy_score(Yt, pred)), bal_acc=float(balanced_accuracy_score(Yt, pred)),
                macro_f1=float(f1_score(Yt, pred, average='macro')),
                weighted_f1=float(f1_score(Yt, pred, average='weighted')),
                mel_recall=float(recall_score(Yt, pred, labels=[MEL], average='macro')),
                mel_sens_spec90=sens_at(0.90),
                macro_auc=float(roc_auc_score(Yt, P, multi_class='ovr', average='macro')))

RESULTS = f'{OUT}/results_phase3a.json'
allres = {}
for split in SPLITS:
    tr = np.where(df[split] == 'train')[0]; va = np.where(df[split] == 'val')[0]; te = np.where(df[split] == 'test')[0]
    sc = StandardScaler().fit(F_HAM[tr])
    Xtr, Xva, Xte, Xext = (sc.transform(a) for a in (F_HAM[tr], F_HAM[va], F_HAM[te], F_EXT))
    best = None
    for cw in (None, 'balanced'):
        for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=3000).fit(Xtr, Y[tr])
            f1v = f1_score(Y[va], clf.predict(Xva), average='macro')
            print(f"  {split} C={C:<6} class_weight={str(cw):9s} val macro F1 {f1v:.4f}")
            if best is None or f1v > best[0]:
                best = (f1v, C, cw, clf)
    _, C, cw, clf = best
    tag = f'panderm_base_linear_{split}'
    Pv, P, Pe = clf.predict_proba(Xva), clf.predict_proba(Xte), clf.predict_proba(Xext)
    for name, arr in (('val', Pv), ('test', P), ('isic2018', Pe)):
        np.save(f'{OUT}/probs_{name}_{tag}.npy', arr)
    res = dict(model='panderm_base_linear', split=split, seed=0, chosen_C=C, class_weight=str(cw),
               val=metrics(Pv, Y[va]), test=metrics(P, Y[te]), isic2018=metrics(Pe, Y_EXT))
    json.dump(res, open(f'{OUT}/metrics_{tag}.json', 'w'), indent=2)
    allres[tag] = res
    print(f"\n{tag}: chosen on validation C={C}, class_weight={cw}")
    print("  INTERNAL:", {k: round(v, 4) for k, v in res['test'].items()})
    print("  EXTERNAL (ISIC 2018):", {k: round(v, 4) for k, v in res['isic2018'].items()}, "\n")
json.dump(allres, open(RESULTS, 'w'), indent=2)

print("Summary (frozen PanDerm + linear classifier):")
print(pd.DataFrame({k: dict(test_acc=v['test']['acc'], test_macro_f1=v['test']['macro_f1'],
                            ext_acc=v['isic2018']['acc'], ext_macro_f1=v['isic2018']['macro_f1'])
                    for k, v in allres.items()}).T.round(4).to_string())
