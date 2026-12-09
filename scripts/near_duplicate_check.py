"""
Near-duplicate check: ISIC 2018 Task 3 test images against HAM10000 and the BCN20000 subset.

Run on Kaggle (CPU is enough, about 10-20 minutes) with the image folders you already use for training.
    pip install imagehash          # PIL and numpy are already on Kaggle
    python scripts/near_duplicate_check.py --ham /path/HAM10000_images --bcn /path/BCN20000_images \
        --isic /path/ISIC2018_Task3_Test_Input --gt ISIC2018_Task3_Test_GroundTruth.csv \
        --bcn_keep splits/partB_splits.csv --out paper_results/near_duplicate_check/kaggle_output

Method: a 64-bit perceptual hash (pHash) and a 64-bit difference hash (dHash) of each image, computed on a
grayscale copy, also for the horizontal and vertical flips of the ISIC image. A pair is flagged when both
Hamming distances are <= the thresholds (default pHash <= 8 and dHash <= 10 of 64 bits). Flagged pairs must be
checked by eye: hashes find candidates, not proof.

Outputs (in --out):
    candidate_pairs.csv   every flagged pair with both distances
    summary.txt           counts by ISIC source group (HAM10000 sources / external) and by training dataset
    flagged_isic_images.txt   ISIC image ids to exclude in a sensitivity re-analysis
scripts/dupcheck_sensitivity.py uses these files to re-analyse ISIC 2018 accuracy without the flagged lesions, from the saved predictions.

In a Kaggle or Colab notebook cell (no command-line arguments there), use instead:
    from near_duplicate_check import main, list_image_folders
    list_image_folders('/kaggle/input')      # shows folders that hold images, to find the paths
    main(['--ham', '...', '--bcn', '...', '--isic', '...', '--gt', '...'])
"""
import argparse, os, glob
import numpy as np, pandas as pd
from PIL import Image, ImageOps
import imagehash, sys

# ---- NOTEBOOK USE: paste this whole file into one cell and run it. ----
# Leave a path as None to let the script look for it under /kaggle/input.
# If it cannot decide, it prints the folders it found and asks you to fill the path in here.
NOTEBOOK_PATHS = dict(
    ham=None,        # HAM10000 image folder (or a list of folders, e.g. part_1 and part_2)
    bcn=None,        # BCN20000 image folder
    isic=None,       # ISIC 2018 Task 3 TEST image folder (1,512 images)
    gt=None,         # ISIC 2018 Task 3 TEST ground-truth .csv
    bcn_keep=None,   # optional: your Part B split .csv (column image_id); None = check all BCN images
    out='/kaggle/working/dup_check',
    search_root='/kaggle/input',
)
# -----------------------------------------------------------------------

def hashes(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert('L')
    out = []
    for v in (im, ImageOps.mirror(im), ImageOps.flip(im)):
        out.append((imagehash.phash(v).hash.flatten(), imagehash.dhash(v).hash.flatten()))
    return out

def load_dir(folder, keep=None):
    folders = folder if isinstance(folder, (list, tuple)) else [folder]
    files = sorted({f for fo in folders for ext in ('*.jpg', '*.jpeg', '*.png')
                    for f in glob.glob(os.path.join(fo, '**', ext), recursive=True)})
    ids, P, D = [], [], []
    for f in files:
        iid = os.path.splitext(os.path.basename(f))[0]
        if keep is not None and iid not in keep: continue
        (p, d), = hashes(f)[:1]
        ids.append(iid); P.append(p); D.append(d)
    if not ids: raise SystemExit(f'no images found under {folder}')
    return ids, np.packbits(np.array(P), axis=1), np.packbits(np.array(D), axis=1)

def hamming(a, B):
    return np.unpackbits(np.bitwise_xor(B, a), axis=1).sum(1)

def list_image_folders(root='/kaggle/input', min_images=50):
    """Print every folder under root that holds at least min_images .jpg/.png files, and every .csv file."""
    for d, _, files in os.walk(root):
        n = sum(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files)
        if n >= min_images: print(f'{n:6d} images  {d}')
        for f in files:
            if f.lower().endswith('.csv'): print(f'   csv file  {os.path.join(d, f)}')

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ham', required=True); ap.add_argument('--bcn', required=True); ap.add_argument('--isic', required=True)
    ap.add_argument('--gt', required=True, help='ISIC2018_Task3_Test_GroundTruth.csv (with image_id and dataset columns)')
    ap.add_argument('--bcn_keep', default=None, help='optional split file listing the BCN20000 images used (column image_id)')
    ap.add_argument('--tp', type=int, default=8); ap.add_argument('--td', type=int, default=10)
    ap.add_argument('--out', default='paper_results/near_duplicate_check/kaggle_output')
    a = argv if isinstance(argv, argparse.Namespace) else ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    keep = set(pd.read_csv(a.bcn_keep).image_id) if a.bcn_keep else None
    train = {}
    for name, folder, k in (('HAM10000', a.ham, None), ('BCN20000', a.bcn, keep)):
        train[name] = load_dir(folder, k); print(name, len(train[name][0]), 'images hashed')
    gt = pd.read_csv(a.gt)
    if 'image_id' not in gt.columns: gt = gt.rename(columns={gt.columns[0]: 'image_id'})
    if 'dataset' not in gt.columns: gt['dataset'] = 'NA'   # the plain ground-truth file has no source column
    src = dict(zip(gt.image_id, gt.dataset))
    rows = []
    isic_dirs = a.isic if isinstance(a.isic, (list, tuple)) else [a.isic]
    isic_files = sorted({f for d in isic_dirs for f in glob.glob(os.path.join(d, '**', '*.jpg'), recursive=True)})
    if not isic_files: raise SystemExit(f'no .jpg images found under --isic {a.isic}')
    for f in isic_files:
        iid = os.path.splitext(os.path.basename(f))[0]
        for p, d in hashes(f):
            p, d = np.packbits(p), np.packbits(d)
            for name, (ids, P, D) in train.items():
                hp, hd = hamming(p, P), hamming(d, D)
                for j in np.where((hp <= a.tp) & (hd <= a.td))[0]:
                    rows.append(dict(isic_image=iid, isic_source=src.get(iid, 'NA'), train_dataset=name,
                                     train_image=ids[j], phash_dist=int(hp[j]), dhash_dist=int(hd[j])))
    print(len(isic_files), 'ISIC 2018 images hashed')
    R = pd.DataFrame(rows).drop_duplicates(['isic_image', 'train_image']) if rows else pd.DataFrame(columns=['isic_image','isic_source','train_dataset','train_image','phash_dist','dhash_dist'])
    R.sort_values(['phash_dist', 'dhash_dist']).to_csv(os.path.join(a.out, 'candidate_pairs.csv'), index=False)
    flagged = sorted(set(R.isic_image))
    open(os.path.join(a.out, 'flagged_isic_images.txt'), 'w').write('\n'.join(flagged))
    gt['group'] = np.where(gt['dataset'].astype(str) == 'NA', 'source not given',
                           np.where(gt['dataset'].astype(str) == 'external', 'external', 'HAM10000 sources'))
    with open(os.path.join(a.out, 'summary.txt'), 'w') as fh:
        fh.write(f'thresholds: pHash <= {a.tp}, dHash <= {a.td} (64-bit), flips of ISIC image included\n')
        fh.write(f'ISIC 2018 images hashed: {len(isic_files)}; flagged ISIC images: {len(flagged)}\n')
        for g, n in gt.group.value_counts().items():
            ids_g = set(gt.image_id[gt.group == g]); fh.write(f'  {g}: {len(ids_g & set(flagged))} of {n} flagged\n')
        for name in train:
            fh.write(f'  pairs with {name}: {int((R.train_dataset == name).sum())}\n')
    print(open(os.path.join(a.out, 'summary.txt')).read())

def _image_dirs(root):
    out = []
    for d, _, files in os.walk(root):
        n = sum(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files)
        if n: out.append((d, n))
    return out

def _pick(cands, label):
    if len(cands) == 1: return cands[0]
    print(f'Could not choose the {label} automatically; candidates: {cands or "none found"}')
    return None

def run_in_notebook(P=NOTEBOOK_PATHS):
    root = P.get('search_root', '/kaggle/input')
    dirs = _image_dirs(root) if os.path.isdir(root) else []
    low = lambda x: x.lower()
    bad = ('mask', 'seg', 'task1', 'task2', 'groundtruth')
    ham, bcn, isic, gt = P.get('ham'), P.get('bcn'), P.get('isic'), P.get('gt')
    if ham is None:
        c = [d for d, n in dirs if 'ham' in low(d) and not any(b in low(d) for b in bad)]
        c = [d for d in c if not any(d != e and d.startswith(e + os.sep) for e in c)]   # keep top folders only
        ham = c if c else None
        if not c: print('Could not find a HAM10000 image folder (no folder name contains "ham").')
    if bcn is None:
        bcn = _pick([d for d, n in dirs if 'bcn' in low(d) and not any(b in low(d) for b in bad)], 'BCN20000 folder')
    if isic is None:
        isic = _pick([d for d, n in dirs if '2018' in low(d) and 'test' in low(d) and 'task3' in low(d).replace('_', '').replace(' ', '')
                      and not any(b in low(d) for b in bad[:4])], 'ISIC 2018 Task 3 test folder')
    if gt is None:
        csvs = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.lower().endswith('.csv')] if os.path.isdir(root) else []
        gt = _pick([c for c in csvs if '2018' in low(c) and 'test' in low(c) and 'groundtruth' in low(c).replace('_', '')], 'ISIC 2018 test ground-truth csv')
    print('Using:'); [print(f'  {k:5s} = {v}') for k, v in (('ham', ham), ('bcn', bcn), ('isic', isic), ('gt', gt))]
    if None in (ham, bcn, isic, gt):
        print('\nSome paths are missing. Folders with images under', root, ':')
        for d, n in dirs: print(f'  {n:6d} images  {d}')
        print('\nFill the missing paths into NOTEBOOK_PATHS at the top of this cell and run it again.')
        return
    a = argparse.Namespace(ham=ham, bcn=bcn, isic=isic, gt=gt, bcn_keep=P.get('bcn_keep'),
                           tp=8, td=10, out=P.get('out', 'paper_results/near_duplicate_check/kaggle_output'))
    main(a)
    print('Done. Download the 3 files in', a.out)

if __name__ == '__main__':
    if 'ipykernel' in sys.modules:   # running inside a Kaggle/Colab/Jupyter cell
        run_in_notebook()
    else:
        main()
