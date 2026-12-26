#!/usr/bin/env python3
"""Part A: train one benchmark model on HAM10000 split A2 (random, by photo) or split B (by lesion).

Models: resnet50, densenet121, effb3, effv2s, convnext_s, swin_s (shared recipe, Table S1), gcaf, gcaf_fixed_gate and
gcaf_no_xattn (GCAF-DermNet and its ablations, Table S9). FM6 and PanDerm-B: see original_runs/29_* and 32_*.
All use photo + metadata. The checkpoint is chosen on the validation macro F1 of the EMA weights, without test-time
augmentation, and scored once on the test set of the split and on the ISIC 2018 test set with four-flip TTA.

Output, in the layout that scripts/partA_lesion_bootstrap.py reads:
    <out>/predictions_partA/{model}_{A2|B}_s{seed}.npz   P_test, P_isic2018 (photos x 7 classes)
    <out>/predictions_partA/row_order.csv                photo, lesion and diagnosis of every row

Example:
    python scripts/train_part_a.py --model swin_s --split B --seed 0 --ham-dir data/HAM10000 --isic2018-dir data/ISIC2018_Task3_Test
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
from skinlesion.config import CLASS_INDEX, GCAF, IMG_SIZE, PART_A_MODELS, PART_A_RECIPE  # noqa: E402
from skinlesion.data import (MetaEncoder, image_cache, load_ham10000, load_isic2018, photo_loader,  # noqa: E402
                             sqrt_class_sampler, test_transform, train_transform)
from skinlesion.engine import fit, make_ema, set_seed, warmup_cosine  # noqa: E402
from skinlesion.metrics import metrics, predict_photos  # noqa: E402
from skinlesion.models import build_part_a_model  # noqa: E402

MODELS = list(PART_A_MODELS) + ['gcaf', 'gcaf_fixed_gate', 'gcaf_no_xattn']


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--split', required=True, choices=['A2', 'B'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ham-dir', required=True)
    ap.add_argument('--isic2018-dir', required=True)
    ap.add_argument('--out', default='retrained/paper_results', help='kept apart from the published paper_results/')
    ap.add_argument('--work-dir', default='runs/part_a', help='checkpoints and epoch logs')
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--workers', type=int, default=2)
    # overrides for smoke tests only
    ap.add_argument('--img-size', type=int, default=None)
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--epochs', type=int, default=None)
    return ap.parse_args()


def recipe(model_name, epochs=None):
    """Epochs, patience, batch size and clipping of the chosen model."""
    r = dict(PART_A_RECIPE)
    if model_name.startswith('gcaf'):
        r.update({k: GCAF[k] for k in ('batch_size', 'epochs', 'min_epochs', 'patience', 'grad_clip')})
    if epochs:
        r.update(epochs=epochs, min_epochs=min(r['min_epochs'], epochs))
    return r


def optimiser(model, model_name, r):
    if model_name.startswith('gcaf'):
        groups = [{'params': list(model.cnn.parameters()), 'lr': GCAF['cnn']['lr']}, {'params': list(model.vit.parameters()), 'lr': GCAF['vit']['lr']}]
    else:
        groups = [{'params': list(model.encoder.parameters()), 'lr': PART_A_MODELS[model_name]['lr']}]
    old = {id(p) for g in groups for p in g['params']}
    groups.append({'params': [p for p in model.parameters() if id(p) not in old], 'lr': r['lr_new']})
    return torch.optim.AdamW(groups, weight_decay=r['weight_decay'])


def main():
    a = parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type != 'cuda':
        print('WARNING: no CUDA GPU found; training on CPU is only practical for smoke tests')
    size, r, tag = a.img_size or IMG_SIZE, recipe(a.model, a.epochs), f'{a.model}_{a.split}_s{a.seed}'
    set_seed(a.seed)

    # ------------------------------------------------------------------ data
    ham, isic = load_ham10000(a.ham_dir), load_isic2018(a.isic2018_dir)
    encode = MetaEncoder(ham)
    images = image_cache(ham['path'].tolist(), os.path.join(a.cache_dir, f'ham10000_{size}.u8'), size)
    meta, labels = encode(ham), ham['dx'].map(CLASS_INDEX).values
    tr, va, te = (np.where(ham[f'split_{a.split.lower()}'] == s)[0] for s in ('train', 'val', 'test'))
    bs = r['batch_size']
    dl_tr = photo_loader(images, meta, labels, tr, train_transform(size), bs, sampler=sqrt_class_sampler(labels[tr], r['sampling_power'], a.seed),
                         workers=a.workers, drop_last=True)
    dl_va = photo_loader(images, meta, labels, va, test_transform(), bs, workers=a.workers)
    dl_te = photo_loader(images, meta, labels, te, test_transform(), bs, workers=a.workers)
    imgs18 = image_cache(isic['path'].tolist(), os.path.join(a.cache_dir, f'isic2018_{size}.u8'), size)
    dl_18 = photo_loader(imgs18, encode(isic), isic['dx'].map(CLASS_INDEX).values, np.arange(len(isic)), test_transform(), 2 * bs, workers=a.workers)

    # ------------------------------------------------------------------ model
    model = build_part_a_model(a.model, encode.dim, size, pretrained=not a.no_pretrained).to(dev)
    print(f'{a.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {size} px, {encode.dim} metadata features, '
          f'train/val/test photos {len(tr)}/{len(va)}/{len(te)}')
    ema = make_ema(model, r['ema_decay'])
    opt = optimiser(model, a.model, r)
    sched = warmup_cosine(opt, r['epochs'] * len(dl_tr), r['warmup_epochs'] * len(dl_tr))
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
                    loss = ce(model(x, m), y)
            if not torch.isfinite(loss):
                skipped += 1
                sched.step()
                continue
            scaler.scale(loss).backward()
            if r['grad_clip']:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), r['grad_clip'])
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            sched.step()
            losses.append(loss.item())
        return dict(loss=float(np.mean(losses)) if losses else float('nan'), skipped=skipped)

    def validate():
        mv = metrics(*predict_photos(ema.module, dl_va, dev, tta=False))
        return dict(acc=mv['acc'], macro_f1=mv['macro_f1'])

    log, best_path = fit(model, ema, opt, sched, scaler, train_epoch, validate, epochs=r['epochs'],
                         min_epochs=r['min_epochs'], patience=r['patience'], out_dir=a.work_dir, tag=tag)

    # ------------------------------------------------------------------ final scoring, once
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    last = os.path.join(a.work_dir, f'{tag}_last.pt')
    if os.path.exists(last):
        os.remove(last)
    pdir = os.path.join(a.out, 'predictions_partA')
    os.makedirs(pdir, exist_ok=True)
    (P, Y), (P18, Y18) = predict_photos(model, dl_te, dev, tta=True), predict_photos(model, dl_18, dev, tta=True)
    np.savez_compressed(os.path.join(pdir, f'{tag}.npz'), P_test=P, P_isic2018=P18)
    res = dict(own_test=metrics(P, Y), isic2018=metrics(P18, Y18))
    print({k: {m: round(x, 4) for m, x in v.items()} for k, v in res.items()})
    json.dump(dict(model=a.model, split=a.split, seed=a.seed, img_size=size, epochs_run=len(log), metrics=res),
              open(os.path.join(a.work_dir, f'metrics_{tag}.json'), 'w'), indent=2)

    # row order of the prediction files (the same for every model)
    rows = [d[['image_id', 'lesion_id', 'dx']].reset_index(drop=True).rename_axis('row').reset_index().assign(set=s)
            for s, d in (('A2_test', ham[ham['split_a2'] == 'test']), ('B_test', ham[ham['split_b'] == 'test']), ('isic2018', isic))]
    pd.concat(rows)[['set', 'row', 'image_id', 'lesion_id', 'dx']].to_csv(os.path.join(pdir, 'row_order.csv'), index=False)


if __name__ == '__main__':
    main()
