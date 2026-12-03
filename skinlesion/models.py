"""Models: Part A benchmarks (photo + metadata), GCAF-DermNet, PanDerm-B and the Part B/C multi-photo model."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GCAF, META_DIM, META_DROP, N_CLASSES, PANDERM, PART_A_RECIPE, PART_B_RECIPE


# ----------------------------------------------------------------------------- shared pieces
class Encoder(nn.Module):
    """A timm backbone with its own input normalisation; inputs are RGB in [0, 1] at ``size`` pixels."""

    def __init__(self, name, size, drop_path=0.0, pretrained=True, **kwargs):
        super().__init__()
        kw = dict(pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, **kwargs)
        if name.startswith(('swin', 'vit', 'deit')) or 'eva' in name:
            kw['img_size'] = size
        try:
            self.net = timm.create_model(name, **kw)
        except TypeError:                          # some timm models (DenseNet) have no stochastic depth
            kw.pop('drop_path_rate')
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


def _batch_meta_drop(m, p, training):
    """Zero the metadata of a random share p of the training samples (Table 5)."""
    if training and p > 0:
        m = m * (torch.rand(m.size(0), 1, device=m.device) > p).float()
    return m


# ----------------------------------------------------------------------------- Part A: backbone + metadata branch
class PhotoMetaModel(nn.Module):
    """Photo encoder + metadata MLP -> dropout -> linear classifier (shared Part A recipe, Table 5)."""

    def __init__(self, timm_name, size=384, pretrained=True, meta_dim=META_DIM, n_classes=N_CLASSES, **enc_kw):
        super().__init__()
        r = PART_A_RECIPE
        extra = dict(window_size=size // 32) if timm_name.startswith('swin') else {}
        self.encoder = Encoder(timm_name, size, r['drop_path'], pretrained, **extra, **enc_kw)
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU())
        self.drop = nn.Dropout(r['dropout'])
        self.head = nn.Linear(self.encoder.out_dim + 64, n_classes)

    def backbone_parameters(self):
        return self.encoder.parameters()

    def forward(self, x, m):
        m = _batch_meta_drop(m.float(), META_DROP, self.training)
        f = self.encoder(x).float()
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
    """EfficientNetV2-S + ViT-S/16 joined by bidirectional cross-attention, a metadata MLP and a per-image gate.

    ``gate='fixed'``      -> the gate is fixed at 50/50 (GCAF ablation, Section 6.3, Table 11).
    ``fusion='mean'``     -> cross-attention is replaced by a mean of the branch tokens (same ablation).
    forward(x, m) gives class logits; with return_all=True it also gives the two auxiliary logits
    (training only) and the gate weights (g_cnn, g_vit).
    """

    def __init__(self, pretrained=True, gate='learned', fusion='cross_attention', size=None,
                 cnn_name=None, vit_name=None, meta_dim=META_DIM, n_classes=N_CLASSES):
        super().__init__()
        assert gate in ('learned', 'fixed') and fusion in ('cross_attention', 'mean')
        g = GCAF
        d, meta_out = g['d'], g['meta_out']
        self.cnn = Encoder(cnn_name or g['cnn']['timm'], size or g['cnn']['size'], g['cnn']['drop_path'], pretrained)
        self.vit = Encoder(vit_name or g['vit']['timm'], size or g['vit']['size'], g['vit']['drop_path'], pretrained)
        self.proj_c = nn.Linear(self.cnn.out_dim, d)
        self.proj_v = nn.Linear(self.vit.out_dim, d)
        self.fusion, self.gate_mode = fusion, gate
        if fusion == 'cross_attention':
            self.c2v, self.v2c = CrossAttn(d, g['heads']), CrossAttn(d, g['heads'])
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, meta_out), nn.ReLU())
        if gate == 'learned':
            self.gate = nn.Sequential(nn.Linear(2 * d + meta_out, 128), nn.ReLU(), nn.Linear(128, 2))
        self.drop = nn.Dropout(g['dropout'])
        self.head = nn.Linear(d + meta_out, n_classes)
        self.aux_c, self.aux_v = nn.Linear(d, n_classes), nn.Linear(d, n_classes)

    def backbone_groups(self):
        return [(self.cnn.parameters(), GCAF['cnn']['lr']), (self.vit.parameters(), GCAF['vit']['lr'])]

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
            m = _batch_meta_drop(m, META_DROP, self.training)
            mm = self.meta(m)
            if self.gate_mode == 'learned':
                g = torch.softmax(self.gate(torch.cat([c, v, mm], 1)), 1)
            else:
                g = torch.full((c.size(0), 2), 0.5, device=c.device)
            fused = g[:, :1] * c + g[:, 1:] * v
            out = self.head(self.drop(torch.cat([fused, mm], 1)))
            if return_all:
                return out, self.aux_c(c), self.aux_v(v), g
            return out


# ----------------------------------------------------------------------------- PanDerm-B (Part A foundation model)
def _sincos_pos_embed(dim, grid, cls_token=True):
    """Fixed 2-D sine-cosine position embedding for a grid x grid patch layout."""
    def one_d(d, pos):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2.0))
        out = torch.einsum('m,d->md', pos.reshape(-1).double(), omega)
        return torch.cat([out.sin(), out.cos()], 1)
    gh, gw = torch.meshgrid(torch.arange(grid, dtype=torch.float32), torch.arange(grid, dtype=torch.float32), indexing='ij')
    emb = torch.cat([one_d(dim // 2, gh), one_d(dim // 2, gw)], 1).float()
    return torch.cat([torch.zeros(1, dim), emb], 0) if cls_token else emb


class PanDermB(PhotoMetaModel):
    """PanDerm-B: a ViT-B/16 with fixed sine-cosine position embeddings, fine-tuned end to end.

    The weights come from the PanDerm authors' release (``weights`` = path to the checkpoint). The
    fixed embedding is recomputed for the requested input size, which is why one checkpoint runs at
    224 px and at 384 px. Check the printed missing / unexpected keys against the authors' release:
    the key names of their checkpoint were not available when this code was written.
    """

    def __init__(self, size=224, weights=None, meta_dim=META_DIM, n_classes=N_CLASSES):
        nn.Module.__init__(self)
        p = PANDERM
        self.encoder = Encoder('vit_base_patch16_224', size, PART_A_RECIPE['drop_path'], pretrained=False)
        self.encoder.mean.copy_(torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))   # UNSPECIFIED: ImageNet statistics
        self.encoder.std.copy_(torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if weights:
            state = torch.load(weights, map_location='cpu', weights_only=False)
            state = state.get('model', state.get('state_dict', state))
            state = {k.replace('module.', '').replace('encoder.', ''): v for k, v in state.items()}
            state.pop('pos_embed', None)
            miss, unexp = self.encoder.net.load_state_dict(state, strict=False)
            print('PanDerm-B weights loaded; missing keys:', miss, '| unexpected keys:', unexp)
        pe = _sincos_pos_embed(p['dim'], size // p['patch'])
        self.encoder.net.pos_embed = nn.Parameter(pe.unsqueeze(0), requires_grad=False)   # fixed embedding
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU())
        self.drop = nn.Dropout(PART_A_RECIPE['dropout'])
        self.head = nn.Linear(p['dim'] + 64, n_classes)


def build_part_a_model(name, size=384, pretrained=True, panderm_weights=None):
    """name: a key of PART_A_MODELS, 'gcaf', 'gcaf_fixed_gate', 'gcaf_mean_attention' or 'panderm_b'."""
    from .config import PART_A_MODELS
    if name == 'gcaf':
        return GCAFDermNet(pretrained, size=size)
    if name == 'gcaf_fixed_gate':
        return GCAFDermNet(pretrained, gate='fixed', size=size)
    if name == 'gcaf_mean_attention':
        return GCAFDermNet(pretrained, fusion='mean', size=size)
    if name == 'panderm_b':
        return PanDermB(size, panderm_weights)
    return PhotoMetaModel(PART_A_MODELS[name]['timm'], size, pretrained)


# ----------------------------------------------------------------------------- Parts B and C: multi-photo lesion model
def group_softmax(score, group, n_groups):
    """Softmax of ``score`` (P,) within each group (the photos of one lesion)."""
    mx = torch.full((n_groups,), -float('inf'), device=score.device, dtype=score.dtype)
    mx = mx.scatter_reduce(0, group, score, 'amax', include_self=True)
    e = torch.exp(score - mx[group])
    den = torch.zeros(n_groups, device=score.device, dtype=score.dtype).index_add_(0, group, e)
    return e / den[group]


class MultiPhotoModel(nn.Module):
    """Shared Swin-S encoder, a photo head, gated attention pooling [Ilse et al.] and a lesion head (Figure 2).

    Photo i of a lesion has feature f_i. Photo head: linear -> p_i. Attention score
    w^T (tanh(V f_i) * sigmoid(U f_i)); weights a_i = softmax over the photos of the lesion;
    lesion feature z = sum_i a_i f_i; lesion head: linear.
    """

    def __init__(self, pretrained=True, backbone=None, size=None, window_size=None, n_classes=N_CLASSES):
        super().__init__()
        r = PART_B_RECIPE
        name, size = backbone or r['backbone'], size or r['img_size']
        extra = {}
        if name.startswith('swin'):
            extra['window_size'] = window_size or r['window_size']
        self.encoder = Encoder(name, size, r['drop_path'], pretrained, **extra)
        D, A = self.encoder.out_dim, r['attn_dim']
        self.drop = nn.Dropout(r['dropout'])
        self.photo_head = nn.Linear(D, n_classes)
        self.att_V, self.att_U, self.att_w = nn.Linear(D, A), nn.Linear(D, A), nn.Linear(A, 1)
        self.lesion_head = nn.Linear(D, n_classes)

    def new_layer_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('encoder.')]

    def features(self, x):                                              # B x D
        return self.encoder(x).float()

    def heads(self, f, group, n_groups):
        """Photo logits (P x C), lesion logits (G x C) and attention weights (P,) from photo features."""
        f = self.drop(f.float())
        photo_logits = self.photo_head(f)
        s = self.att_w(torch.tanh(self.att_V(f)) * torch.sigmoid(self.att_U(f))).squeeze(1)
        a = group_softmax(s, group, n_groups)
        z = torch.zeros(n_groups, f.size(1), device=f.device, dtype=f.dtype).index_add_(0, group, a[:, None] * f)
        return photo_logits, self.lesion_head(z), a

    def forward(self, x, group, n_groups):
        return self.heads(self.features(x), group, n_groups)


def multiphoto_loss(photo_logits, lesion_logits, y, group, lam, label_smoothing=0.1, photo_weight=0.5,
                    lesion_weight=1.0):
    """L = CE(y, lesion head) + 0.5 * mean_i CE(y, p_i) + lam * mean_i KL(p_i || p_bar)   (Section 4.2).

    The photo terms are averaged over the photos of each lesion and then over lesions; the consistency term
    applies only to lesions with two or more photos. All cross-entropies use label smoothing 0.1.
    For the single-photo model, call with lesion_weight=0, photo_weight=1 and lam=0.
    """
    G = lesion_logits.size(0)
    cnt = torch.zeros(G, device=y.device).index_add_(0, group, torch.ones_like(group, dtype=torch.float))
    ce_lesion = F.cross_entropy(lesion_logits, y, label_smoothing=label_smoothing)
    ce_i = F.cross_entropy(photo_logits, y[group], label_smoothing=label_smoothing, reduction='none')
    ce_photo = (torch.zeros(G, device=y.device).index_add_(0, group, ce_i) / cnt).mean()
    loss = lesion_weight * ce_lesion + photo_weight * ce_photo
    if lam > 0:
        logp = F.log_softmax(photo_logits, 1)
        p = logp.exp()
        pbar = torch.zeros(G, p.size(1), device=p.device).index_add_(0, group, p) / cnt[:, None]
        kl_i = (p * (logp - torch.log(pbar[group].clamp_min(1e-8)))).sum(1)
        kl = torch.zeros(G, device=y.device).index_add_(0, group, kl_i) / cnt
        multi = cnt >= 2
        if multi.any():
            loss = loss + lam * kl[multi].mean()
    return loss
