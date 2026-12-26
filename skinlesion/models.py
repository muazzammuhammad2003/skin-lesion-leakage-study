"""Models: Part A backbones with a metadata branch, GCAF-DermNet and the multi-photo model of Parts B and C.

FM6 and PanDerm-B are trained with original_runs/29_phase3a_fm6_random_split.py and
original_runs/32_phase3b_panderm_finetune_benchmark.py (the latter loads the model code of the PanDerm authors).
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GCAF, META_DROP, META_OUT, N_CLASSES, PART_A_MODELS, PART_A_RECIPE, PART_B_RECIPE


# ----------------------------------------------------------------------------- shared pieces
class Encoder(nn.Module):
    """A timm backbone with its own input normalisation; inputs are RGB in [0, 1] at ``size`` pixels."""

    def __init__(self, name, size, drop_path=None, pretrained=True, **kwargs):
        super().__init__()
        kw = dict(pretrained=pretrained, num_classes=0, **kwargs)
        if drop_path is not None:
            kw['drop_path_rate'] = drop_path
        if name.startswith(('swin', 'vit', 'deit')):
            kw['img_size'] = size
        self.net = timm.create_model(name, **kw)
        dc = timm.data.resolve_data_config({}, model=self.net)
        self.register_buffer('mean', torch.tensor(dc['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(dc['std']).view(1, 3, 1, 1))
        self.size = size
        self.out_dim = self.net.num_features

    def prep(self, x):
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False, antialias=True)
        return (x - self.mean) / self.std

    def forward(self, x):                      # pooled feature vector, B x out_dim
        return self.net(self.prep(x))


def _meta_drop(m, p, training):
    """Zero the metadata of a random share p of the training samples (Table S1)."""
    if training and p > 0:
        m = m * (torch.rand(m.size(0), 1, device=m.device) > p).float()
    return m


# ----------------------------------------------------------------------------- Part A: backbone + metadata branch
class PhotoMetaModel(nn.Module):
    """Photo encoder and metadata branch, concatenated -> dropout -> linear classifier (shared recipe, Table S1)."""

    def __init__(self, model, meta_dim, size=384, pretrained=True, n_classes=N_CLASSES):
        super().__init__()
        s = PART_A_MODELS[model]
        extra = dict(window_size=size // 32) if s['timm'].startswith('swin') else {}
        self.encoder = Encoder(s['timm'], size, s['drop_path'], pretrained, **extra)
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, META_OUT), nn.ReLU())
        self.drop = nn.Dropout(PART_A_RECIPE['dropout'])
        self.head = nn.Linear(self.encoder.out_dim + META_OUT, n_classes)

    def forward(self, x, m):
        f = self.encoder(x)
        m = _meta_drop(m.float(), META_DROP, self.training)
        return self.head(self.drop(torch.cat([f, self.meta(m)], 1)))


# ----------------------------------------------------------------------------- GCAF-DermNet (Part A benchmark and ablation)
class CrossAttn(nn.Module):
    """Tokens of one branch (queries) attend to the tokens of the other (keys, values)."""

    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))

    def forward(self, q, kv):
        h = self.n1(q + self.attn(q, kv, kv, need_weights=False)[0])
        return self.n2(h + self.ff(h))


class GCAFDermNet(nn.Module):
    """EfficientNetV2-S + ViT-S/16 joined by bidirectional cross-attention, a metadata branch and a per-image gate.

    ``gate='fixed'``      -> the gate is fixed at 50/50 (ablation, Section 4.3, Table S9).
    ``fusion='mean'``     -> cross-attention is replaced by a mean of the branch tokens (same ablation).
    forward(x, m) gives class logits; with return_all=True it also gives the two auxiliary logits
    (training only) and the gate weights (g_cnn, g_vit).
    """

    def __init__(self, meta_dim, pretrained=True, gate='learned', fusion='cross_attention', size=None, n_classes=N_CLASSES):
        super().__init__()
        assert gate in ('learned', 'fixed') and fusion in ('cross_attention', 'mean')
        g = GCAF
        d, meta_out = g['d'], g['meta_out']
        self.cnn = Encoder(g['cnn']['timm'], size or g['cnn']['size'], g['cnn']['drop_path'], pretrained)
        self.vit = Encoder(g['vit']['timm'], size or g['vit']['size'], g['vit']['drop_path'], pretrained)
        self.proj_c = nn.Linear(self.cnn.out_dim, d)
        self.proj_v = nn.Linear(self.vit.out_dim, d)
        self.fusion, self.gate_mode = fusion, gate
        self.c2v, self.v2c = CrossAttn(d, g['heads']), CrossAttn(d, g['heads'])
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, meta_out), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(2 * d + meta_out, 128), nn.ReLU(), nn.Linear(128, 2))
        self.drop = nn.Dropout(g['dropout'])
        self.head = nn.Linear(d + meta_out, n_classes)
        self.aux_c, self.aux_v = nn.Linear(d, n_classes), nn.Linear(d, n_classes)

    def forward(self, x, m, return_all=False):
        fc = self.cnn.net.forward_features(self.cnn.prep(x))                       # B x C x h x w
        tc = self.proj_c(fc.flatten(2).transpose(1, 2).float())                     # B x (h*w) x d
        fv = self.vit.net.forward_features(self.vit.prep(x))                       # B x (1+N) x D
        tv = self.proj_v(fv[:, self.vit.net.num_prefix_tokens:].float())           # B x N x d
        with torch.autocast(x.device.type, enabled=False):                          # fusion in float32
            tc, tv, m = tc.float(), tv.float(), m.float()
            if self.fusion == 'cross_attention':
                c, v = self.c2v(tc, tv).mean(1), self.v2c(tv, tc).mean(1)
            else:
                c, v = tc.mean(1), tv.mean(1)
            mm = self.meta(_meta_drop(m, META_DROP, self.training))
            if self.gate_mode == 'learned':
                g = torch.softmax(self.gate(torch.cat([c, v, mm], 1)), 1)
            else:
                g = torch.full((c.size(0), 2), 0.5, device=c.device)
            fused = g[:, :1] * c + g[:, 1:] * v
            out = self.head(self.drop(torch.cat([fused, mm], 1)))
            if return_all:
                return out, self.aux_c(c), self.aux_v(v), g
            return out


def build_part_a_model(name, meta_dim, size=384, pretrained=True):
    """name: a key of PART_A_MODELS, 'gcaf', 'gcaf_fixed_gate' or 'gcaf_no_xattn'."""
    if name == 'gcaf':
        return GCAFDermNet(meta_dim, pretrained, size=size)
    if name == 'gcaf_fixed_gate':
        return GCAFDermNet(meta_dim, pretrained, gate='fixed', size=size)
    if name == 'gcaf_no_xattn':
        return GCAFDermNet(meta_dim, pretrained, fusion='mean', size=size)
    return PhotoMetaModel(name, meta_dim, size, pretrained)


# ----------------------------------------------------------------------------- Parts B and C: multi-photo lesion model
def group_softmax(score, group, n_groups):
    """Softmax of ``score`` (P,) within each group (the photos of one lesion)."""
    e = torch.exp(score - score.max())
    den = torch.zeros(n_groups, device=score.device, dtype=score.dtype).index_add_(0, group, e)
    return e / den[group]


class MultiPhotoModel(nn.Module):
    """Shared Swin-S encoder, a photo head, gated attention pooling (Ilse et al.) and a lesion head (Figure 2).

    Photo i of a lesion has feature f_i. Photo head: linear -> p_i. Attention score w^T (tanh(V f_i) * sigmoid(U f_i));
    weights a_i = softmax over the photos of the lesion; lesion feature z = sum_i a_i f_i; lesion head: linear.
    The single-photo model is the same network, trained with one photo per lesion.
    """

    def __init__(self, pretrained=True, backbone=None, size=None, n_classes=N_CLASSES):
        super().__init__()
        r = PART_B_RECIPE
        name, size = backbone or r['backbone'], size or r['img_size']
        extra = dict(window_size=size // 32) if name.startswith('swin') else {}               # 12 at 384 px
        self.encoder = Encoder(name, size, r['drop_path'], pretrained, **extra)
        D, A = self.encoder.out_dim, r['attn_dim']
        self.drop = nn.Dropout(r['dropout'])
        self.photo_head = nn.Linear(D, n_classes)
        self.att_V, self.att_U, self.att_w = nn.Linear(D, A), nn.Linear(D, A), nn.Linear(A, 1)
        self.lesion_head = nn.Linear(D, n_classes)

    def new_layer_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('encoder.')]

    def features(self, x):                                              # B x D
        return self.encoder(x)

    def heads(self, f, group, n_groups):
        """Photo logits (P x C), lesion logits (G x C) and attention weights (P,) from photo features."""
        f = f.float()
        a = group_softmax(self.att_w(torch.tanh(self.att_V(f)) * torch.sigmoid(self.att_U(f))).squeeze(1).float(), group, n_groups)
        z = torch.zeros(n_groups, f.size(1), device=f.device).index_add_(0, group, a[:, None] * f)
        return self.photo_head(self.drop(f)), self.lesion_head(self.drop(z)), a

    def forward(self, x, group, n_groups):
        return self.heads(self.features(x), group, n_groups)


def multiphoto_loss(photo_logits, lesion_logits, y, group, lam, label_smoothing=0.1, photo_weight=0.5):
    """L = CE(y, lesion head) + 0.5 * CE(y, photo head) + lam * KL(p_i || p_bar)   (Section 3.2).

    Within a training step the first term is averaged over the lesions and the other two over the photos; the consistency
    term uses the photos of lesions with two or more photos in the step. Label smoothing 0.1 in both cross-entropies.
    """
    G = lesion_logits.size(0)
    loss = F.cross_entropy(lesion_logits.float(), y, label_smoothing=label_smoothing)
    loss = loss + photo_weight * F.cross_entropy(photo_logits.float(), y[group], label_smoothing=label_smoothing)
    if lam > 0:
        p = torch.softmax(photo_logits.float(), 1)
        cnt = torch.bincount(group, minlength=G).float()
        pbar = torch.zeros(G, p.size(1), device=p.device).index_add_(0, group, p) / cnt[:, None]
        kl = (p * (torch.log(p + 1e-8) - torch.log(pbar[group] + 1e-8))).sum(1)
        multi = cnt[group] >= 2
        if multi.any():
            loss = loss + lam * kl[multi].mean()
    return loss
