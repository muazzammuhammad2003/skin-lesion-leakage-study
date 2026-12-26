"""Classification metrics and prediction helpers."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from .config import MEL, N_CLASSES


def metrics(P, Y):
    """P: N x 7 class probabilities, Y: N labels. Macro F1 averages the classes present in the labels or predictions."""
    P = np.nan_to_num(P, nan=1.0 / N_CLASSES)
    pred = P.argmax(1)
    out = dict(acc=float(accuracy_score(Y, pred)), balanced_acc=float(balanced_accuracy_score(Y, pred)),
               macro_f1=float(f1_score(Y, pred, average='macro')))
    if (Y == MEL).any() and (Y != MEL).any():
        out['mel_recall'] = float(recall_score(Y, pred, labels=[MEL], average='macro'))
        out['mel_auc'] = float(roc_auc_score((Y == MEL).astype(int), P[:, MEL]))
    return out


def _flips(x):                                                 # original, horizontal, vertical, both
    return x, x.flip(3), x.flip(2), x.flip(2).flip(3)


@torch.no_grad()
def predict_photos(model, loader, device, tta=True):
    """Softmax probabilities of a photo + metadata model, averaged over four flips when tta=True."""
    model.eval()
    device = torch.device(device)
    P, Y = [], []
    for x, m, y in loader:
        x, m = x.to(device), m.to(device)
        views = _flips(x) if tta else (x,)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            p = sum(torch.softmax(model(v, m).float(), 1) for v in views) / len(views)
        P.append(p.cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


@torch.no_grad()
def photo_features(model, loader, device, tta=True):
    """Encoder features of every photo; with tta=True the features of four flips are averaged before the heads."""
    model.eval()
    device = torch.device(device)
    feats = []
    for x, _, _ in loader:
        x = x.to(device)
        views = _flips(x) if tta else (x,)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            feats.append((sum(model.features(v).float() for v in views) / len(views)).cpu())
    return torch.cat(feats)


@torch.no_grad()
def lesion_readouts(model, feats, lesions, device):
    """All outputs of one evaluation set, in the format of paper_results/predictions/*.npz.

    P_photo      photo-head probabilities of every photo; photo_lesion: lesion position of every photo
    P_avg        mean of the photo probabilities of a lesion (read-out 'simple average')
    P_max        largest photo probability of every class, rescaled to sum to 1 (other pooling rule, Table S12)
    P_vote       majority vote of the photos, ties broken by the mean probability (other pooling rule, Table S12)
    P_attn       lesion head on the attention-pooled feature (read-out 'attention'); attn_weight: weight of every photo
    P_first      the photo head on one photo per lesion drawn once with a fixed generator (sensitivity analysis)
    The read-out 'one photo' of the paper is the share of the photos of a lesion that P_photo classifies correctly.
    Photos are ordered by lesion.
    """
    model.eval()
    device = torch.device(device)
    order = np.concatenate(lesions.groups)
    b = np.repeat(np.arange(len(lesions)), lesions.n_photos)
    f, group, L = feats[order].to(device), torch.from_numpy(b).to(device), len(lesions)
    photo_logits, lesion_logits, w = model.heads(f, group, L)
    p_photo = torch.softmax(photo_logits.float(), 1).cpu().numpy()
    p_avg = np.zeros((L, N_CLASSES))
    np.add.at(p_avg, b, p_photo)
    p_avg /= lesions.n_photos[:, None]
    p_max = np.zeros((L, N_CLASSES))
    np.maximum.at(p_max, b, p_photo)
    p_max /= p_max.sum(1, keepdims=True)
    votes = np.zeros((L, N_CLASSES))
    np.add.at(votes, (b, p_photo.argmax(1)), 1.0)
    p_vote = votes + 1e-3 * p_avg
    p_vote /= p_vote.sum(1, keepdims=True)
    first = lesions.fixed_photo(0) + np.concatenate([[0], np.cumsum(lesions.n_photos)[:-1]])
    return dict(y=lesions.y, keys=np.array(lesions.lesion_ids), n_photos=lesions.n_photos, P_first=p_photo[first], P_avg=p_avg,
                P_max=p_max, P_vote=p_vote, P_attn=torch.softmax(lesion_logits.float(), 1).cpu().numpy(), photo_index=lesions.rows[order], photo_lesion=b,
                P_photo=p_photo, attn_weight=w.cpu().numpy(), y_photo=lesions.y[b])
