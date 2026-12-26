"""Training utilities shared by Part A and Parts B/C: seeds, EMA, warm-up + cosine schedule, early stopping with resume."""
import gc
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_ema(model, decay):                                    # exponential moving average of the weights
    ema_cls = getattr(timm.utils, 'ModelEmaV3', None) or timm.utils.ModelEmaV2
    return ema_cls(model, decay=decay)


def warmup_cosine(opt, total_steps, warmup_steps):
    """Linear warm-up, then cosine decay to zero."""
    def f(s):
        if s < warmup_steps:
            return (s + 1) / warmup_steps
        return 0.5 * (1 + np.cos(np.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def fit(model, ema, opt, sched, scaler, train_epoch, validate, *, epochs, min_epochs, patience,
        out_dir, tag, monitor='macro_f1'):
    """Run epochs with early stopping on the validation ``monitor`` of the EMA weights.

    train_epoch(epoch) -> dict(loss=..., skipped=...)   (one pass of training steps)
    validate()         -> dict with ``monitor``          (evaluates ema.module on the validation set)
    The best EMA weights (after at least ``min_epochs``) are saved to <out_dir>/<tag>.pt; the full state is saved
    every epoch to <tag>_last.pt, so an interrupted run resumes where it stopped. Returns the epoch log.
    """
    os.makedirs(out_dir, exist_ok=True)
    best_path, last_path = os.path.join(out_dir, f'{tag}.pt'), os.path.join(out_dir, f'{tag}_last.pt')
    log_path = os.path.join(out_dir, f'epoch_log_{tag}.csv')
    best, wait, start, stopped, log = -1.0, 0, 0, False, []
    if os.path.exists(last_path):
        st = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        ema.module.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        scaler.load_state_dict(st['scaler'])
        best, wait, start, stopped, log = st['best'], st['wait'], st['epoch'] + 1, st['stopped'], st.get('log', [])
        torch.set_rng_state(st['rng_torch'])
        np.random.set_state(st['rng_np'])
        print(f'resuming from epoch {start + 1} (best validation {monitor} {best:.4f})')
        del st
        gc.collect()
    for ep in range(start, epochs):
        if stopped:
            break
        t0 = time.time()
        tr = train_epoch(ep)
        va = validate()
        log.append(dict(epoch=ep + 1, train_loss=tr['loss'], skipped_batches=tr.get('skipped', 0),
                        seconds=round(time.time() - t0), **{f'val_{k}': v for k, v in va.items()}))
        print(f"epoch {ep + 1:02d} | train loss {tr['loss']:.3f} | "
              + ' '.join(f'val {k} {v:.4f}' for k, v in va.items()) + f' | {time.time() - t0:.0f}s', flush=True)
        pd.DataFrame(log).to_csv(log_path, index=False)
        if ep + 1 >= min_epochs:
            if va[monitor] > best:
                best, wait = va[monitor], 0
                torch.save(ema.module.state_dict(), best_path)
            else:
                wait += 1
                stopped = wait >= patience
        torch.save({'model': model.state_dict(), 'ema': ema.module.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'epoch': ep, 'best': best,
                    'wait': wait, 'stopped': stopped, 'log': log, 'rng_torch': torch.get_rng_state(),
                    'rng_np': np.random.get_state()}, last_path + '.tmp')
        os.replace(last_path + '.tmp', last_path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not os.path.exists(best_path):                       # fewer than min_epochs ran: keep the last EMA weights
        torch.save(ema.module.state_dict(), best_path)
    return log, best_path
