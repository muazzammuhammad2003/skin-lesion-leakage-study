#!/usr/bin/env python3
"""Part A: train one benchmark model on HAM10000 split A2 (random, by photo) or split B (by lesion).

Models: resnet50, densenet121, efficientnet_b3, efficientnetv2_s, convnext_s, swin_s (shared recipe, Table 5),
gcaf, gcaf_fixed_gate, gcaf_mean_attention (GCAF-DermNet and its ablations, Section 6.3) and panderm_b.
All use photo + metadata. Model selection is on validation macro F1 of the EMA weights only. The selected checkpoint
is scored once on the split's test set and on the ISIC 2018 test set with four-flip TTA; per-photo predictions are
saved for the analysis scripts.

Example:
    python scripts/train_part_a.py --model swin_s --split b --seed 0 \
        --ham-dir data/HAM10000 --isic2018-dir data/ISIC2018_Task3_Test
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from skinlesion.config import CLASSES, CLASS_INDEX, GCAF, PANDERM, PART_A_MODELS, PART_A_RECIPE  # noqa: E402
from skinlesion.data import (encode_meta, image_cache, load_ham10000, load_isic2018, photo_loader,  # noqa: E402
                             sqrt_class_sampler, test_transform, train_transform)
from skinlesion.engine import fit, make_ema, set_seed, warmup_cosine  # noqa: E402
from skinlesion.metrics import metrics, predict_photos  # noqa: E402
from skinlesion.models import build_part_a_model  # noqa: E402

MODELS = list(PART_A_MODELS) + ['gcaf', 'gcaf_fixed_gate', 'gcaf_mean_attention', 'panderm_b']


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--split', required=True, choices=['a2', 'b'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ham-dir', required=True)
    ap.add_argument('--isic2018-dir', default=None)
    ap.add_argument('--out', default='runs/part_a')
    ap.add_argument('--pred-dir', default='predictions/part_a')
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--img-size', type=int, default=None, help='default 384 (224 for PanDerm-B at 224 px)')
    ap.add_argument('--panderm-weights', default=None, help='checkpoint from the PanDerm authors')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--no-pretrained', action='store_true', help='random initialisation (smoke tests only)')
    ap.add_argument('--epochs', type=int, default=None, help='override the recipe (smoke tests only)')
    return ap.parse_args()


def recipe(model_name, a):
    """Epochs, patience, batch size and optimiser groups for the chosen model."""
    r = dict(PART_A_RECIPE)
    if model_name.startswith('gcaf'):
        r.update(batch_size=GCAF['batch_size'], epochs=GCAF['epochs'], min_epochs=GCAF['min_epochs'],
                 patience=GCAF['patience'])
    if a.epochs:
        r.update(epochs=a.epochs, min_epochs=min(r['min_epochs'], a.epochs))
    return r


def optimiser(model, model_name, r):
    if model_name.startswith('gcaf'):
        groups = [{'params': list(p), 'lr': lr} for p, lr in model.backbone_groups()]
        old = {id(p) for g in groups for p in g['params']}
    elif model_name == 'panderm_b':
        groups = [{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': PANDERM['lr']}]
        old = {id(p) for p in model.encoder.parameters()}
    else:
        groups = [{'params': list(model.encoder.parameters()), 'lr': PART_A_MODELS[model_name]['lr']}]
        old = {id(p) for p in model.encoder.parameters()}
    groups.append({'params': [p for p in model.parameters() if id(p) not in old], 'lr': r['lr_new']})
    return torch.optim.AdamW(groups, weight_decay=r['weight_decay'])


def main():
    a = parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type != 'cuda':
        print('WARNING: no CUDA GPU found; training on CPU is only practical for smoke tests')
    size = a.img_size or (384 if a.model != 'panderm_b' else 224)
    r = recipe(a.model, a)
    tag = f'{a.model}_{size}_split{a.split}_s{a.seed}'
    set_seed(a.seed)

    # ------------------------------------------------------------------ data
    ham = load_ham10000(a.ham_dir)
    ham['y'] = ham['dx'].map(CLASS_INDEX)
    col = f'split_{a.split}'
    images = image_cache(ham['path'].tolist(), os.path.join(a.cache_dir, f'ham10000_{size}.u8'), size)
    meta, labels = encode_meta(ham), ham['y'].values
    tr, va, te = (np.where(ham[col] == s)[0] for s in ('train', 'val', 'test'))
    bs = r['batch_size']
    dl_tr = photo_loader(images, meta, labels, tr, train_transform(size), bs,
                         sampler=sqrt_class_sampler(labels[tr], r['sampling_power']),
                         workers=a.workers, drop_last=True)
    dl_va = photo_loader(images, meta, labels, va, test_transform(), bs, workers=a.workers)
    dl_te = photo_loader(images, meta, labels, te, test_transform(), bs, workers=a.workers)

    # ------------------------------------------------------------------ model
    model = build_part_a_model(a.model, size, pretrained=not a.no_pretrained,
                               panderm_weights=a.panderm_weights).to(dev)
    print(f'{a.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {size} px, '
          f'train/val/test photos {len(tr)}/{len(va)}/{len(te)}')
    ema = make_ema(model, r['ema_decay'])
    opt = optimiser(model, a.model, r)
    steps_per_epoch = len(dl_tr)
    sched = warmup_cosine(opt, r['epochs'] * steps_per_epoch, r['warmup_epochs'] * steps_per_epoch)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    ce = nn.CrossEntropyLoss(label_smoothing=r['label_smoothing'])
    is_gcaf = a.model.startswith('gcaf')

    def train_epoch(ep):
        model.train()
        losses, skipped = [], 0
        for x, m, y in dl_tr:
            opt.zero_grad(set_to_none=True)
            x, m, y = x.to(dev), m.to(dev), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                if is_gcaf:
                    out, out_c, out_v, _ = model(x, m, return_all=True)
                    loss = ce(out, y) + GCAF['aux_weight'] * (ce(out_c, y) + ce(out_v, y))
                else:
                    loss = ce(model(x, m).float(), y)
            if not torch.isfinite(loss):
                skipped += 1
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), r['grad_clip'])
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            sched.step()
            losses.append(loss.item())
        return dict(loss=float(np.mean(losses)) if losses else float('nan'), skipped=skipped)

    def validate():
        P, Y = predict_photos(ema.module, dl_va, dev, tta=False)
        mv = metrics(np.nan_to_num(P, nan=1.0 / len(CLASSES)), Y)
        return dict(acc=mv['acc'], macro_f1=mv['macro_f1'])

    log, best_path = fit(model, ema, opt, sched, scaler, train_epoch, validate, epochs=r['epochs'],
                         min_epochs=r['min_epochs'], patience=r['patience'], out_dir=a.out, tag=tag)

    # ------------------------------------------------------------------ final scoring, once
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    last = os.path.join(a.out, f'{tag}_last.pt')
    if os.path.exists(last):
        os.remove(last)
    pdir = os.path.join(a.pred_dir, a.model if size == 384 else f'{a.model}_{size}', f'split_{a.split}', f'seed{a.seed}')
    os.makedirs(pdir, exist_ok=True)
    res = {}

    def score(name, table, loader):
        P, Y = predict_photos(model, loader, dev, tta=True)
        df = pd.DataFrame(P, columns=[f'p_{c}' for c in CLASSES])
        df.insert(0, 'y', Y)
        df.insert(0, 'lesion_id', table['lesion_id'].values)
        df.insert(0, 'image_id', table['image_id'].values)
        df.to_csv(os.path.join(pdir, f'{name}.csv'), index=False)
        res[name] = metrics(P, Y)
        print(name, {k: round(v, 4) for k, v in res[name].items()})

    score('ham_test', ham.iloc[te], dl_te)
    if a.isic2018_dir:
        isic = load_isic2018(a.isic2018_dir)
        isic['y'] = isic['dx'].map(CLASS_INDEX)
        imgs18 = image_cache(isic['path'].tolist(), os.path.join(a.cache_dir, f'isic2018_{size}.u8'), size)
        dl18 = photo_loader(imgs18, encode_meta(isic), isic['y'].values, np.arange(len(isic)), test_transform(), bs,
                            workers=a.workers)
        score('isic2018', isic, dl18)
    json.dump(dict(model=a.model, split=a.split, seed=a.seed, img_size=size, metrics=res,
                   epochs_run=len(log)), open(os.path.join(pdir, 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
