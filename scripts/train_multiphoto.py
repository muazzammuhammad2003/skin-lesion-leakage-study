#!/usr/bin/env python3
"""Parts B and C: train one run of the lesion-level multi-photo model and score it on the three test sets.

Arms (Table 7):
    multi_main      photos per lesion 1-4, consistency weight 0.5, photo dropout, HAM10000 + BCN20000, seeds 0-4
    single_main     one photo per lesion (a standard photo classifier), HAM10000 + BCN20000, seeds 0-4
    no_consistency  as multi_main with consistency weight 0, seeds 0-1
    no_dropout      always min(n, 4) photos per lesion, seeds 0-1
    ham_only        as multi_main, HAM10000 (split B) only, seeds 0-2
    bcn_only        as multi_main, BCN20000 only, seeds 0-2

Model selection uses validation lesions of the training dataset(s) only. After training, the selected EMA weights are
scored once on the HAM10000 (split B) test lesions, the BCN20000 test lesions and the ISIC 2018 test set with
four-flip feature TTA. For each test lesion the three read-outs are saved: one photo (fixed random photo, seed 0),
simple average of the photo-head probabilities, and the attention head.

Example:
    python scripts/train_multiphoto.py --arm multi_main --seed 0 --ham-dir data/HAM10000 \
        --bcn-dir data/BCN20000 --isic2018-dir data/ISIC2018_Task3_Test
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from skinlesion.config import ARMS, CLASSES, CLASS_INDEX, META_DIM, PART_B_RECIPE as R  # noqa: E402
from skinlesion.data import (CatImages, LesionSet, LesionStepSampler, PhotoDataset, StepDataset,  # noqa: E402
                             check_no_overlap, image_cache, load_bcn20000, load_ham10000, load_isic2018,
                             prefix_lesions, test_transform, train_transform)
from skinlesion.engine import fit, make_ema, set_seed, warmup_cosine  # noqa: E402
from skinlesion.metrics import lesion_readouts, metrics, photo_features  # noqa: E402
from skinlesion.models import MultiPhotoModel, multiphoto_loss  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', required=True, choices=list(ARMS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--ham-dir', required=True)
    ap.add_argument('--bcn-dir', required=True)
    ap.add_argument('--bcn-csv', default=None)
    ap.add_argument('--bcn-diag-col', default=None)
    ap.add_argument('--isic2018-dir', required=True)
    ap.add_argument('--out', default='runs/part_bc')
    ap.add_argument('--pred-dir', default='predictions/part_bc')
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--eval-batch-size', type=int, default=24)
    # overrides for smoke tests only
    ap.add_argument('--backbone', default=None)
    ap.add_argument('--img-size', type=int, default=None)
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--epochs', type=int, default=None)
    return ap.parse_args()


def main():
    a = parse_args()
    arm = ARMS[a.arm]
    size = a.img_size or R['img_size']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type != 'cuda':
        print('WARNING: no CUDA GPU found; training on CPU is only practical for smoke tests')
    tag = f'{a.arm}_s{a.seed}'
    set_seed(a.seed)

    # ------------------------------------------------------------------ data
    ham = load_ham10000(a.ham_dir)
    bcn = load_bcn20000(a.bcn_dir, a.bcn_csv, a.bcn_diag_col)
    isic = load_isic2018(a.isic2018_dir)
    check_no_overlap(ham, bcn, isic)
    ham['split'], bcn['split'], isic['split'] = ham['split_b'], bcn['split_b'], 'test'
    cols = ['image_id', 'lesion_id', 'dx', 'source', 'split', 'path', 'n_photos']
    allp = pd.concat([ham[cols], bcn[cols], isic[cols + ['source_name', 'external']]], ignore_index=True)
    allp['y'] = allp['dx'].map(CLASS_INDEX)
    allp['row'] = np.arange(len(allp))
    arrays = [image_cache(d['path'].tolist(), os.path.join(a.cache_dir, f'{n}_{size}.u8'), size)
              for n, d in (('ham10000', ham), ('bcn20000', bcn), ('isic2018', isic))]
    images = CatImages(arrays)
    meta_dummy, labels = np.zeros((len(allp), META_DIM), np.float32), allp['y'].values   # Parts B/C use images only

    use = allp['source'].isin(arm['datasets'])
    train = LesionSet(prefix_lesions(allp[use & (allp['split'] == 'train')]))
    val = LesionSet(prefix_lesions(allp[use & (allp['split'] == 'val')]))
    print(f"arm {a.arm}, seed {a.seed}: train {len(train)} lesions / {int(train.n_photos.sum())} photos, "
          f"validation {len(val)} lesions / {int(val.n_photos.sum())} photos")
    tests = {name: LesionSet(allp[(allp['source'] == src) & (allp['split'] == 'test')])
             for name, src in (('ham', 'ham'), ('bcn', 'bcn'), ('isic2018', 'isic2018'))}

    mode = {'1-4': '1-4', '1': '1', 'all4': 'all4'}[arm['k']]
    sampler = LesionStepSampler(train, mode, R['photos_per_step'], R['max_photos_per_lesion'], R['sampling_power'])
    step_ds = StepDataset(images, train, train_transform(size))

    def eval_loader(lesions):
        return DataLoader(PhotoDataset(images, meta_dummy, labels, lesions.rows, test_transform()),
                          batch_size=a.eval_batch_size, num_workers=a.workers)

    # ------------------------------------------------------------------ model
    model = MultiPhotoModel(pretrained=not a.no_pretrained, backbone=a.backbone, size=size,
                            window_size=size // 32 if (a.backbone or R['backbone']).startswith('swin') else None).to(dev)
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {size} px')
    ema = make_ema(model, R['ema_decay'])
    opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': R['lr_backbone']},
                             {'params': model.new_layer_parameters(), 'lr': R['lr_new']}],
                            weight_decay=R['weight_decay'])
    epochs = a.epochs or R['epochs']
    spe = sampler.steps_per_epoch
    sched = warmup_cosine(opt, epochs * spe, R['warmup_epochs'] * spe)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    single = a.arm == 'single_main'

    def train_epoch(ep):
        model.train()
        step_ds.set_steps(sampler.epoch(np.random.default_rng([a.seed, ep])))
        loader = DataLoader(step_ds, batch_size=None, shuffle=False, num_workers=a.workers,
                            pin_memory=dev.type == 'cuda')
        losses, skipped = [], 0
        for x, group, y in loader:
            x, group, y = x.to(dev), group.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                f = model.features(x)
            photo_logits, lesion_logits, _ = model.heads(f, group, len(y))
            if single:                                         # standard photo classifier: photo head only
                loss = multiphoto_loss(photo_logits, lesion_logits, y, group, 0.0, R['label_smoothing'],
                                       photo_weight=1.0, lesion_weight=0.0)
            else:
                loss = multiphoto_loss(photo_logits, lesion_logits, y, group, arm['lam'], R['label_smoothing'],
                                       photo_weight=R['photo_head_weight'])
            if not torch.isfinite(loss):
                skipped += 1
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), R['grad_clip'])
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            sched.step()
            losses.append(loss.item())
        return dict(loss=float(np.mean(losses)) if losses else float('nan'), skipped=skipped)

    # UNSPECIFIED: validation lesion macro F1 is read from the attention head (multi-photo arms) or from the
    # simple average (single-photo arm, which has no trained attention head).
    sel = 'avg' if single else 'att'

    def validate():
        feats = photo_features(ema.module, eval_loader(val), dev, tta=False)
        out, _ = lesion_readouts(ema.module, feats, val, dev)
        mv = metrics(out[sel], val.y)
        return dict(acc=mv['acc'], macro_f1=mv['macro_f1'])

    log, best_path = fit(model, ema, opt, sched, scaler, train_epoch, validate, epochs=epochs,
                         min_epochs=min(R['min_epochs'], epochs), patience=R['patience'], out_dir=a.out, tag=tag)

    # ------------------------------------------------------------------ final scoring, once
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    last = os.path.join(a.out, f'{tag}_last.pt')
    if os.path.exists(last):
        os.remove(last)
    pdir = os.path.join(a.pred_dir, a.arm, f'seed{a.seed}')
    os.makedirs(pdir, exist_ok=True)
    summary = {}
    for name, lesions in tests.items():
        feats = photo_features(model, eval_loader(lesions), dev, tta=True)          # four-flip TTA on features
        out, p_photo = lesion_readouts(model, feats, lesions, dev, R['one_photo_seed'])
        df = pd.DataFrame({'lesion_id': lesions.lesion_ids, 'y': lesions.y, 'n_photos': lesions.n_photos})
        if name == 'isic2018':
            ext = lesions.table['external'].values
            df['external'] = [bool(ext[g[0]]) for g in lesions.groups]
        for key in ('one', 'avg', 'att'):
            probs = out[key] if not (single and key == 'att') else np.full_like(out[key], np.nan)
            for j, c in enumerate(CLASSES):
                df[f'p_{key}_{c}'] = probs[:, j]
        df.to_csv(os.path.join(pdir, f'{name}.csv'), index=False)
        ph = pd.DataFrame(p_photo, columns=[f'p_{c}' for c in CLASSES])
        ph.insert(0, 'y', lesions.table['y'].values)
        ph.insert(0, 'lesion_id', lesions.table['lesion_id'].values)
        ph.insert(0, 'image_id', lesions.table['image_id'].values)
        ph.to_csv(os.path.join(pdir, f'{name}_photos.csv'), index=False)
        summary[name] = {k: metrics(out[k], lesions.y) for k in ('one', 'avg') + (() if single else ('att',))}
        summary[name]['photo'] = metrics(p_photo, lesions.table['y'].values)
        print(name, {k: round(v['acc'], 4) for k, v in summary[name].items()})
    json.dump(dict(arm=a.arm, seed=a.seed, epochs_run=len(log), metrics=summary),
              open(os.path.join(pdir, 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
