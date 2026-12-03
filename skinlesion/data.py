"""Datasets, splits, image cache and samplers.

HAM10000 gets two splits of the same 10,015 photos (Section 3.3): A2 (random, by photo) and
B (by lesion). BCN20000 is mapped to the seven HAM10000 classes (Table 3) and split by lesion
with the procedure of split B (Section 3.4). The ISIC 2018 Task 3 test set is used for testing only.
"""
import glob
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import (AGE_MEDIAN, AUG, BCN_EXPECTED, BCN_LABEL_MAP, BCN_LESION_SPLIT, CLASSES, CLASS_INDEX,
                     HAM_SITE, IMG_SIZE, ISIC2018_EXPECTED, META_COLS, SPLIT_A2, SPLIT_B)

IMAGE_EXT = ('.jpg', '.jpeg', '.png')
# The split sizes of Table 2 are asserted for the real HAM10000. Set SKINLESION_STRICT_SPLITS=0 only to run the
# code on the small synthetic data of tests/.
STRICT = os.environ.get('SKINLESION_STRICT_SPLITS', '1') != '0'


# ----------------------------------------------------------------------------- file helpers
def find_file(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f'{pattern} not found under {root}')
    return hits[0]


def image_index(root):
    """image id (file stem) -> path, searched recursively."""
    out = {}
    for p in glob.glob(os.path.join(root, '**', '*'), recursive=True):
        stem, ext = os.path.splitext(os.path.basename(p))
        if ext.lower() in IMAGE_EXT:
            out[stem] = p
    return out


def _first_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ----------------------------------------------------------------------------- metadata (Table 5)
def add_site(d):
    d = d.copy()
    if 'site' not in d.columns:
        d['site'] = d['localization'].map(HAM_SITE) if 'localization' in d.columns else np.nan
    d['site'] = d['site'].fillna('unknown')
    return d


def encode_meta(d):
    """Sex and body site one-hot ('unknown' when missing), age / 100 (median imputed), age-missing flag."""
    d = add_site(d)
    for c in ('sex', 'age'):
        if c not in d.columns:
            d[c] = np.nan
    m = pd.get_dummies(d[['sex', 'site']].fillna('unknown'), dtype=float)
    m = m.reindex(columns=META_COLS, fill_value=0.0)
    m['age'] = d['age'].fillna(AGE_MEDIAN) / 100.0
    m['age_missing'] = d['age'].isna().astype(float)
    return m.values.astype(np.float32)


# ----------------------------------------------------------------------------- HAM10000
def load_ham10000(ham_dir):
    """HAM10000 photos with metadata and the two splits (columns split_a2, split_b)."""
    ham = pd.read_csv(find_file(ham_dir, 'HAM10000_metadata.csv'))
    paths = image_index(ham_dir)
    ham['path'] = ham['image_id'].map(paths)
    if ham['path'].isna().any():
        raise FileNotFoundError(f"{ham['path'].isna().sum()} HAM10000 images not found under {ham_dir}")
    ham = add_site(ham)
    ham['source'] = 'ham'
    ham['split_a2'] = split_a2(ham)
    ham['split_b'] = split_b(ham)
    ham['n_photos'] = ham.groupby('lesion_id')['image_id'].transform('size')
    train_lesions = set(ham.loc[ham['split_a2'] == 'train', 'lesion_id'])
    ham['a2_leaked'] = ham['lesion_id'].isin(train_lesions) & (ham['split_a2'] != 'train')
    return ham


def split_a2(ham):
    """Split A2: by photo, 70 / 15 / 15 %, stratified by class (random seed 42; Table 2)."""
    s = SPLIT_A2
    idx = np.arange(len(ham))
    tr, rest = train_test_split(idx, test_size=1 - s['fractions'][0], stratify=ham['dx'],
                                random_state=s['seed'])
    va, te = train_test_split(rest, test_size=0.5, stratify=ham['dx'].values[rest], random_state=s['seed'])
    out = pd.Series('train', index=ham.index)
    out.iloc[va] = 'val'
    out.iloc[te] = 'test'
    assert not STRICT or out.value_counts().to_dict() == s['sizes'], f'split A2 differs from Table 2: {out.value_counts().to_dict()}'
    return out


def split_b(ham):
    """Split B: StratifiedGroupKFold, 7 folds grouped by lesion; fold 0 = test, fold 1 = validation."""
    s = SPLIT_B
    folds = list(StratifiedGroupKFold(n_splits=s['n_splits'], shuffle=True, random_state=s['seed'])
                 .split(ham, ham['dx'], groups=ham['lesion_id']))
    out = pd.Series('train', index=ham.index)
    out.iloc[folds[s['test_fold']][1]] = 'test'
    out.iloc[folds[s['val_fold']][1]] = 'val'
    assert not STRICT or out.value_counts().to_dict() == s['sizes'], f'split B differs from Table 2: {out.value_counts().to_dict()}'
    for part in ('train', 'val', 'test'):                          # no lesion in two subsets
        others = set(ham.loc[out != part, 'lesion_id'])
        assert not set(ham.loc[out == part, 'lesion_id']) & others
    return out


# ----------------------------------------------------------------------------- BCN20000
def load_bcn20000(bcn_dir, csv_path=None, diag_col=None, verbose=True):
    """BCN20000 mapped to the seven HAM10000 classes (Table 3) and split by lesion.

    ``csv_path`` is the metadata table with an image id, a lesion id and a diagnosis column
    (the ISIC-archive export of BCN20000). Photos with no label, melanoma metastasis and scar
    are removed.
    """
    csv_path = csv_path or find_file(bcn_dir, '*.csv')
    raw = pd.read_csv(csv_path)
    id_col = _first_col(raw, ['isic_id', 'image_id', 'image', 'bcn_filename', 'filename'])
    les_col = _first_col(raw, ['lesion_id', 'lesion', 'bcn_lesion_id'])
    if id_col is None or les_col is None:
        raise ValueError(f'{csv_path} needs an image-id and a lesion-id column; found {list(raw.columns)}')
    dcols = [diag_col] if diag_col else ['diagnosis', 'dx', 'diagnosis_3', 'diagnosis_2', 'diagnosis_1']
    best, best_frac = None, 0.0
    for c in dcols:
        if c in raw.columns:
            frac = raw[c].astype(str).str.strip().str.lower().isin(BCN_LABEL_MAP).mean()
            if frac > best_frac:
                best, best_frac = c, frac
    if best is None:
        raise ValueError(f'no diagnosis column that maps to the HAM10000 classes in {csv_path}; '
                         f'pass --bcn-diag-col (columns: {list(raw.columns)})')
    d = pd.DataFrame({'image_id': raw[id_col].astype(str).str.replace(r'\.(jpg|jpeg|png)$', '', regex=True),
                      'lesion_id': raw[les_col].astype(str),
                      'diagnosis': raw[best].astype(str).str.strip().str.lower()})
    for src, dst in (('age_approx', 'age'), ('sex', 'sex')):
        d[dst] = raw[src].values if src in raw.columns else np.nan
    d['dx'] = d['diagnosis'].map(BCN_LABEL_MAP)
    removed = d['dx'].isna()
    if verbose:
        print(f'BCN20000: {len(d)} photos in the table; removed {removed.sum()} '
              f'({d.loc[removed, "diagnosis"].value_counts(dropna=False).to_dict()})')
    d = d[~removed].copy()
    paths = image_index(bcn_dir)
    d['path'] = d['image_id'].map(paths)
    if d['path'].isna().any():
        raise FileNotFoundError(f"{d['path'].isna().sum()} BCN20000 images not found under {bcn_dir}")
    d['source'] = 'bcn'
    d['site'] = 'unknown'
    d = d.reset_index(drop=True)
    d['n_photos'] = d.groupby('lesion_id')['image_id'].transform('size')
    d['split_b'] = split_bcn(d)
    if verbose:
        print(f"BCN20000 after mapping: {len(d)} photos, {d['lesion_id'].nunique()} lesions "
              f"(paper: {BCN_EXPECTED['photos']} / {BCN_EXPECTED['lesions']}); per class: "
              f"{d['dx'].value_counts().to_dict()}")
        sizes = d.groupby('split_b')['lesion_id'].nunique().to_dict()
        print(f"BCN20000 lesions per split {sizes} (paper: {BCN_LESION_SPLIT['lesions']})")
    return d


def split_bcn(d):
    """Lesion-level split with the procedure of split B (Section 3.4)."""
    s = BCN_LESION_SPLIT
    folds = list(StratifiedGroupKFold(n_splits=s['n_splits'], shuffle=True, random_state=s['seed'])
                 .split(d, d['dx'], groups=d['lesion_id']))
    out = pd.Series('train', index=d.index)
    out.iloc[folds[s['test_fold']][1]] = 'test'
    out.iloc[folds[s['val_fold']][1]] = 'val'
    return out


# ----------------------------------------------------------------------------- ISIC 2018 Task 3 test
def load_isic2018(isic_dir, extract_to='/tmp/isic2018_test', verbose=True):
    """ISIC 2018 Task 3 test set. Needs the ground-truth file with a diagnosis, ideally with lesion ids and sources."""
    gt = pd.read_csv(find_file(isic_dir, '*Task3_Test_GroundTruth*'), sep=None, engine='python')
    gt.columns = [c.strip() for c in gt.columns]
    if 'image_id' not in gt.columns and 'image' in gt.columns:
        gt = gt.rename(columns={'image': 'image_id'})
    if 'dx' not in gt.columns:                                    # one-hot challenge format
        onehot = [c for c in gt.columns if c.upper() in {x.upper() for x in CLASSES}]
        gt['dx'] = [onehot[i].lower() for i in gt[onehot].values.argmax(1)]
    gt['dx'] = gt['dx'].astype(str).str.strip().str.lower()
    les = _first_col(gt, ['lesion_id', 'lesion'])
    if les is None:
        les = next((c for c in gt.columns if 'lesion' in c.lower()), None)
    if les is None:
        print('WARNING: no lesion id column in the ISIC 2018 ground-truth file; every photo is treated as its own lesion')
        gt['lesion_id'] = gt['image_id']
    else:
        gt['lesion_id'] = gt[les].astype(str)
    src = _first_col(gt, ['dataset', 'source', 'image_source'])
    gt['source_name'] = gt[src].astype(str) if src else 'unknown'
    gt['external'] = gt['source_name'].str.lower().eq('external')
    paths = image_index(isic_dir)
    if not paths:
        z = find_file(isic_dir, '*Test_Images*.zip')
        if not image_index(extract_to):
            zipfile.ZipFile(z).extractall(extract_to)
        paths = image_index(extract_to)
    gt['path'] = gt['image_id'].map(paths)
    missing = gt['path'].isna().sum()
    if missing and verbose:
        print(f'ISIC 2018: {missing} images not found and skipped (paper: 1 of 1,512 not found)')
    gt = gt[gt['path'].notna()].reset_index(drop=True)
    gt['source'] = 'isic2018'
    gt['n_photos'] = gt.groupby('lesion_id')['image_id'].transform('size')
    if verbose:
        print(f"ISIC 2018 test: {len(gt)} photos, {gt['lesion_id'].nunique()} lesions "
              f"(paper: {ISIC2018_EXPECTED['photos']} / {ISIC2018_EXPECTED['lesions']})")
    gt = add_site(gt)
    for c in ('age', 'sex'):
        if c not in gt.columns:
            gt[c] = np.nan
    return gt


def check_no_overlap(ham, bcn, isic):
    """The BCN20000 photos must not appear in HAM10000 or in the ISIC 2018 test set (Section 3.4)."""
    b = set(bcn['image_id'])
    assert not b & set(ham['image_id']), 'BCN20000 and HAM10000 share photo ids'
    assert not b & set(isic['image_id']), 'BCN20000 and the ISIC 2018 test set share photo ids'
    assert not set(isic['image_id']) & set(ham['image_id']), 'ISIC 2018 test and HAM10000 share photo ids'


# ----------------------------------------------------------------------------- images
def load_image(path, size=IMG_SIZE):
    im = Image.open(path)
    im.draft('RGB', (size * 2, size * 2))                      # fast JPEG decoding of large images
    return np.array(im.convert('RGB').resize((size, size), Image.BICUBIC))


def image_cache(paths, cache_file, size=IMG_SIZE, workers=8):
    """Resized photos in a disk-backed uint8 array (low RAM use); built once, then reused."""
    shape = (len(paths), size, size, 3)
    os.makedirs(os.path.dirname(os.path.abspath(cache_file)), exist_ok=True)
    if not os.path.exists(cache_file + '.done'):
        need = np.prod(shape) / 1e9
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(cache_file))).free / 1e9
        if free < need + 1:
            raise RuntimeError(f'image cache needs {need:.1f} GB, only {free:.1f} GB free')
        mm = np.memmap(cache_file, dtype=np.uint8, mode='w+', shape=shape)

        def fill(i):
            mm[i] = load_image(paths[i], size)
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(fill, range(len(paths))))
        mm.flush()
        del mm
        open(cache_file + '.done', 'w').write('ok')
    return np.memmap(cache_file, dtype=np.uint8, mode='r', shape=shape)


def train_transform(size=IMG_SIZE):
    a = AUG
    return T.Compose([
        T.ToPILImage(),
        T.RandomResizedCrop(size, scale=a['crop_scale'], ratio=a['crop_ratio']),
        T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5),
        T.RandomApply([T.RandomRotation(a['rotation'])], p=a['rotation_p']),
        T.RandomApply([T.ColorJitter(*a['jitter'])], p=a['jitter_p']),
        T.RandomApply([T.GaussianBlur(a['blur_kernel'], sigma=a['blur_sigma'])], p=a['blur_p']),
        T.ToTensor()])


def test_transform():
    return T.Compose([T.ToPILImage(), T.ToTensor()])


# ----------------------------------------------------------------------------- photo-level data (Part A, and evaluation)
class PhotoDataset(Dataset):
    def __init__(self, images, meta, labels, index, transform):
        self.images, self.meta, self.labels = images, meta, labels
        self.index, self.transform = np.asarray(index), transform

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j = self.index[i]
        return self.transform(np.array(self.images[j])), torch.from_numpy(self.meta[j]), int(self.labels[j])


def sqrt_class_sampler(labels, power=0.5):
    """Sampling weight proportional to n_class ** -power (power 0.5 = square-root inverse frequency)."""
    from torch.utils.data import WeightedRandomSampler
    counts = np.bincount(labels, minlength=len(CLASSES))
    w = counts[labels].astype(float) ** (-power)
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(labels), replacement=True)


def photo_loader(images, meta, labels, index, transform, batch_size, sampler=None, workers=2, drop_last=False):
    return DataLoader(PhotoDataset(images, meta, labels, index, transform), batch_size=batch_size,
                      sampler=sampler, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=drop_last)


# ----------------------------------------------------------------------------- lesion-level data (Parts B and C)
class LesionSet:
    """The lesions of one table: photo rows grouped by lesion, in a fixed (sorted lesion id) order."""

    def __init__(self, table):
        table = table.reset_index(drop=True)
        self.table = table
        groups = table.groupby('lesion_id', sort=True).indices
        self.lesion_ids = list(groups.keys())
        self.groups = [np.asarray(groups[k]) for k in self.lesion_ids]
        y = []
        for g in self.groups:
            labs = table['dx'].values[g]
            if len(set(labs)) > 1:                                   # a lesion has one label: take the most frequent
                labs = [pd.Series(labs).mode()[0]]
            y.append(CLASS_INDEX[labs[0]])
        self.y = np.array(y)
        self.n_photos = np.array([len(g) for g in self.groups])
        self.rows = table['row'].values if 'row' in table.columns else np.arange(len(table))   # rows of the image array
        self.photo_lesion = np.empty(len(table), dtype=int)           # lesion position of every photo row
        for i, g in enumerate(self.groups):
            self.photo_lesion[g] = i

    def __len__(self):
        return len(self.groups)

    def one_photo_rows(self, seed=0):
        """One photo row per lesion chosen at random with a fixed generator (the same photo for every model)."""
        rng = np.random.default_rng(seed)
        return np.array([g[rng.integers(0, len(g))] for g in self.groups])


class CatImages:
    """Several image arrays addressed as one (rows are numbered in the order of the arrays)."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.offsets = np.cumsum([0] + [len(a) for a in arrays])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side='right') - 1)
        return self.arrays[k][i - self.offsets[k]]


def prefix_lesions(table):
    """Lesion ids prefixed with the dataset name, so that lesions of different datasets never collide."""
    t = table.copy()
    t['lesion_id'] = t['source'].astype(str) + ':' + t['lesion_id'].astype(str)
    return t


class LesionStepSampler:
    """Draws the lesions of one training step (Section 4.2, Table 6).

    Lesions are drawn with square-root class weights. A lesion contributes k photos, drawn without
    replacement: k is random between 1 and min(n, 4) ('1-4', photo dropout), always min(n, 4)
    ('all4', no photo dropout) or 1 ('1', single-photo model). A step holds up to ``photos_per_step`` photos.
    UNSPECIFIED in the paper: class weights are counted over lesions, and an epoch has
    ceil(training photos / photos_per_step) steps.
    """

    def __init__(self, lesions, mode='1-4', photos_per_step=16, max_k=4, power=0.5):
        self.lesions, self.mode, self.cap, self.max_k = lesions, mode, photos_per_step, max_k
        counts = np.bincount(lesions.y, minlength=len(CLASSES)).astype(float)
        w = np.where(counts[lesions.y] > 0, counts[lesions.y], 1.0) ** (-power)
        self.p = w / w.sum()
        self.steps_per_epoch = int(np.ceil(lesions.n_photos.sum() / photos_per_step))

    def _k(self, n, rng):
        top = min(n, self.max_k)
        if self.mode == '1':
            return 1
        if self.mode == 'all4':
            return top
        return int(rng.integers(1, top + 1))

    def epoch(self, rng):
        """List of steps; a step is a list of (lesion position, photo rows of the table)."""
        L = self.lesions
        draws = rng.choice(len(L), size=(self.steps_per_epoch + 1) * self.cap, p=self.p)
        steps, ptr = [], 0
        while len(steps) < self.steps_per_epoch:
            step, used = [], 0
            while True:                                               # a step uses at most `cap` lesions, so draws suffice
                li = int(draws[ptr])
                n = L.n_photos[li]
                k = self._k(n, rng)
                if used + k > self.cap:
                    break
                rows = L.groups[li][rng.choice(n, size=k, replace=False)] if k < n else L.groups[li]
                step.append((li, rows))
                used += k
                ptr += 1
            steps.append(step)
        return steps


class StepDataset(Dataset):
    """One item is one training step: the augmented photos, their lesion index within the step and the lesion labels."""

    def __init__(self, images, lesions, transform):
        self.images, self.lesions, self.transform = images, lesions, transform
        self.steps = []

    def set_steps(self, steps):
        self.steps = steps

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, i):
        step = self.steps[i]
        x, group, y = [], [], []
        for g, (li, rows) in enumerate(step):
            for r in rows:
                x.append(self.transform(np.array(self.images[self.lesions.rows[r]])))
                group.append(g)
            y.append(int(self.lesions.y[li]))
        return torch.stack(x), torch.tensor(group), torch.tensor(y)
