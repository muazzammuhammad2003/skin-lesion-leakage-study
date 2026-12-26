#!/usr/bin/env python3
"""Parts B and C: train one run of the lesion-level multi-photo model and score it on the three test sets.

Arms (Table 5):
    main      multi-photo model: 1-4 photos per lesion, consistency weight 0.5, photo dropout, HAM10000 + BCN20000, seeds 0-4
    base      single-photo model: one photo per lesion, no consistency loss, HAM10000 + BCN20000, seeds 0-4
    nocons    as main with consistency weight 0, seeds 0-1
    nodrop    as main with always min(n, 4) photos per lesion, seeds 0-1
    hamonly   as main, HAM10000 (split B) only, seeds 0-2
    bcnonly   as main, BCN20000 only, seeds 0-2

The checkpoint is chosen on the validation lesions of the training dataset(s) only: lesion-level macro F1 of the attention
head (arms trained on several photos) or of the simple average (single-photo model), without test-time augmentation. The
chosen EMA weights are scored once, with four-flip feature TTA, on the validation lesions, the HAM10000 (split B) and
BCN20000 test lesions and the ISIC 2018 test set.

Output, in the layout that the analysis scripts read:
    <out>/predictions/{arm}_s{seed}_{ham_test|bcn_test|isic2018}.npz, <out>/predictions_val/{arm}_s{seed}_val.npz,
    <out>/run_metrics/{arm}_s{seed}.json

Example:
    python scripts/train_multiphoto.py --arm main --seed 0 --ham-dir data/HAM10000 --bcn-dir data/BCN20000 \
        --isic2018-dir data/ISIC2018_Task3_Test
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from skinlesion.config import ARMS, CLASS_INDEX, PART_B_RECIPE as R  # noqa: E402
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
    ap.add_argument('--bcn-csv', default=None, help='BCN20000 metadata table (default: first csv under --bcn-dir)')
    ap.add_argument('--isic2018-dir', required=True)
    ap.add_argument('--out', default='retrained/paper_results', help='kept apart from the published paper_results/')
    ap.add_argument('--work-dir', default='runs/part_bc', help='checkpoints and epoch logs')
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--eval-batch-size', type=int, default=32)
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
    bcn = load_bcn20000(a.bcn_dir, a.bcn_csv)
    isic = load_isic2018(a.isic2018_dir)
    check_no_overlap(ham, bcn, isic)
    ham['split'], bcn['split'], isic['split'] = ham['split_b'], bcn['split_b'], 'test'
    isic['source'] = 'isic'
    cols = ['image_id', 'lesion_id', 'dx', 'source', 'split', 'path']
    allp = prefix_lesions(pd.concat([ham[cols], bcn[cols], isic[cols]], ignore_index=True))
    allp['row'] = np.arange(len(allp))
    arrays = [image_cache(d['path'].tolist(), os.path.join(a.cache_dir, f'{n}_{size}.u8'), size)
              for n, d in (('ham10000', ham), ('bcn20000', bcn), ('isic2018', isic))]
    images = CatImages(arrays)
    labels = allp['dx'].map(CLASS_INDEX).values
    no_meta = np.zeros((len(allp), 1), np.float32)                     # Parts B and C use photos only

    use = allp['source'].isin(arm['datasets'])
    train = LesionSet(allp[use & (allp['split'] == 'train')])
    val = LesionSet(allp[use & (allp['split'] == 'val')])
    tests = {name: LesionSet(allp[(allp['source'] == src) & (allp['split'] == 'test')])
             for name, src in (('ham_test', 'ham'), ('bcn_test', 'bcn'), ('isic2018', 'isic'))}
    sampler = LesionStepSampler(train, arm['k'], R['photos_per_step'], R['max_photos_per_lesion'], R['sampling_power'], a.seed)
    print(f"arm {a.arm}, seed {a.seed}: train {len(train)} lesions / {int(train.n_photos.sum())} photos, validation "
          f"{len(val)} lesions / {int(val.n_photos.sum())} photos, {sampler.steps_per_epoch} steps per epoch")
    step_ds = StepDataset(images, train, train_transform(size))

    def eval_loader(lesions):
        return DataLoader(PhotoDataset(images, no_meta, labels, lesions.rows, test_transform()),
                          batch_size=a.eval_batch_size, num_workers=a.workers)

    # ------------------------------------------------------------------ model
    model = MultiPhotoModel(pretrained=not a.no_pretrained, backbone=a.backbone, size=size).to(dev)
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {size} px')
    ema = make_ema(model, R['ema_decay'])
    opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': R['lr_backbone']},
                             {'params': model.new_layer_parameters(), 'lr': R['lr_new']}],
                            weight_decay=R['weight_decay'])
    epochs = a.epochs or R['epochs']
    spe = sampler.steps_per_epoch
    sched = warmup_cosine(opt, epochs * spe, R['warmup_epochs'] * spe)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')

    def train_epoch(ep):
        model.train()
        step_ds.set_steps(sampler.epoch(ep))
        loader = DataLoader(step_ds, batch_size=None, shuffle=False, num_workers=a.workers,
                            pin_memory=dev.type == 'cuda')
        losses, skipped = [], 0
        for x, group, y in loader:
            x, group, y = x.to(dev), group.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                photo_logits, lesion_logits, _ = model(x, group, len(y))
            loss = multiphoto_loss(photo_logits, lesion_logits, y, group, arm['lam'], R['label_smoothing'], R['photo_head_weight'])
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

    def validate():
        out = lesion_readouts(ema.module, photo_features(ema.module, eval_loader(val), dev, tta=False), val, dev)
        mv = metrics(out[f"P_{arm['select']}"], val.y)
        return dict(acc=mv['acc'], macro_f1=mv['macro_f1'])

    t0 = time.time()
    log, best_path = fit(model, ema, opt, sched, scaler, train_epoch, validate, epochs=epochs,
                         min_epochs=min(R['min_epochs'], epochs), patience=R['patience'], out_dir=a.work_dir, tag=tag)

    # ------------------------------------------------------------------ final scoring, once
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    last = os.path.join(a.work_dir, f'{tag}_last.pt')
    if os.path.exists(last):
        os.remove(last)
    for d in ('predictions', 'predictions_val', 'run_metrics'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    ep_min = min(R['min_epochs'], epochs)
    summary = dict(arm=a.arm, seed=a.seed, train_on='+'.join(arm['datasets']), p_max=1 if arm['k'] == '1' else R['max_photos_per_lesion'],
                   photo_drop=arm['k'] == '1-4', loss_cons=arm['lam'], selected_on=arm['select'], steps_per_epoch=spe, epochs_run=len(log),
                   best_epoch=int(max((r for r in log if r['epoch'] >= ep_min), key=lambda r: r['val_macro_f1'])['epoch']),
                   train_minutes=round((time.time() - t0) / 60, 1))
    for name, lesions in dict(val=val, **tests).items():
        out = lesion_readouts(model, photo_features(model, eval_loader(lesions), dev, tta=True), lesions, dev)
        np.savez_compressed(os.path.join(a.out, 'predictions_val' if name == 'val' else 'predictions', f'{tag}_{name}.npz'), **out)
        one = float(np.mean(np.bincount(out['photo_lesion'], out['P_photo'].argmax(1) == out['y_photo']) / out['n_photos']))
        summary[name] = dict(one_photo_acc=one, average=metrics(out['P_avg'], out['y']), attention=metrics(out['P_attn'], out['y']),
                             photo_level=metrics(out['P_photo'], out['y_photo']))
        print(name, f"one photo {one:.4f} | average {summary[name]['average']['acc']:.4f} | attention {summary[name]['attention']['acc']:.4f}")
    json.dump(summary, open(os.path.join(a.out, 'run_metrics', f'{tag}.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
