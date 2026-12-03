"""Classification metrics and prediction helpers."""
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from .config import MEL, N_CLASSES


def metrics(P, Y):
    """P: N x 7 class probabilities, Y: N labels. Macro F1 averages the classes present in the labels or predictions."""
    pred = P.argmax(1)
    out = dict(acc=float(accuracy_score(Y, pred)),
               bal_acc=float(balanced_accuracy_score(Y, pred)),
               macro_f1=float(f1_score(Y, pred, average='macro')),
               mel_recall=float(recall_score(Y, pred, labels=[MEL], average='macro')))
    try:
        out['macro_auc'] = float(roc_auc_score(Y, P, multi_class='ovr', average='macro', labels=list(range(N_CLASSES))))
    except ValueError:                                     # a class is missing from Y
        out['macro_auc'] = float('nan')
    return out


@torch.no_grad()
def predict_photos(model, loader, device, tta=True):
    """Softmax probabilities of a photo (+ metadata) model, averaged over four flips when tta=True.

    Four-flip TTA: original, horizontal flip, vertical flip and both (Section 4.2).
    """
    model.eval()
    device = torch.device(device)
    P, Y = [], []
    for x, m, y in loader:
        x, m = x.to(device), m.to(device)
        views = (x, x.flip(3), x.flip(2), x.flip(2).flip(3)) if tta else (x,)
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
        views = (x, x.flip(3), x.flip(2), x.flip(2).flip(3)) if tta else (x,)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            f = sum(model.features(v) for v in views) / len(views)
        feats.append(f.float().cpu())
    return torch.cat(feats)


@torch.no_grad()
def lesion_readouts(model, feats, lesions, device, one_photo_seed=0):
    """The three lesion decisions of Section 4.2 from photo features.

    one: the photo head on one photo per lesion (a fixed random choice, the same for every model);
    avg: the mean of the photo-head probabilities over all photos of the lesion;
    att: the lesion head on the attention-pooled feature.
    Returns (probs dict of L x 7 arrays, photo probabilities N x 7).
    """
    model.eval()
    device = torch.device(device)
    group = torch.from_numpy(lesions.photo_lesion).to(device)
    L = len(lesions)
    photo_logits, lesion_logits, _ = model.heads(feats.to(device), group, L)
    p_photo = torch.softmax(photo_logits, 1)
    cnt = torch.zeros(L, device=device).index_add_(0, group, torch.ones(len(group), device=device))
    p_avg = torch.zeros(L, p_photo.size(1), device=device).index_add_(0, group, p_photo) / cnt[:, None]
    one_rows = torch.from_numpy(lesions.one_photo_rows(one_photo_seed)).to(device)
    out = dict(one=p_photo[one_rows].cpu().numpy(), avg=p_avg.cpu().numpy(),
               att=torch.softmax(lesion_logits, 1).cpu().numpy())
    return out, p_photo.cpu().numpy()
