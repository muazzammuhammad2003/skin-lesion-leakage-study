#!/usr/bin/env python3
"""Recreate the split files from the raw datasets and compare them with the deposited files in splits/.

Files (written to --out, default splits_check/):
    ham10000_splits_A2_B.csv      image_id, lesion_id, dx, splitA2, splitB             HAM10000, Table 2
    partB_splits.csv              src, image_id, lesion, dx, split                      Parts B and C (HAM10000 split B, BCN20000, ISIC 2018)
    isic2018_test_images.csv      image_id, lesion, dx, source                          ISIC 2018 test set, Section 2.5

Example:
    python scripts/make_splits.py --ham-dir data/HAM10000 --bcn-dir data/BCN20000 --isic2018-dir data/ISIC2018_Task3_Test
"""
import argparse
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from skinlesion.data import check_no_overlap, load_bcn20000, load_ham10000, load_isic2018  # noqa: E402


def compare(name, new, key):
    path = os.path.join(ROOT, 'splits', name)
    if not os.path.exists(path):
        print(f'{name}: no deposited file to compare with')
        return
    old = pd.read_csv(path)
    a, b = old.sort_values(key).reset_index(drop=True), new[old.columns].sort_values(key).reset_index(drop=True)
    same = len(a) == len(b) and (a.astype(str) == b.astype(str)).all().all()
    print(f"{name}: {'identical to' if same else 'DIFFERENT from'} the deposited file ({len(old)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ham-dir', required=True)
    ap.add_argument('--bcn-dir', required=True)
    ap.add_argument('--bcn-csv', default=None, help='BCN20000 metadata table (default: first csv under --bcn-dir)')
    ap.add_argument('--isic2018-dir', required=True)
    ap.add_argument('--out', default='splits_check')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ham = load_ham10000(a.ham_dir)                      # asserts the photo counts of Table 2 for A2 and B
    for name in ('split_a2', 'split_b'):
        print(name, 'photos', ham[name].value_counts().to_dict(), '| lesions', ham.groupby(name)['lesion_id'].nunique().to_dict())
    va, te = (ham[ham['split_a2'] == s]['a2_leaked'] for s in ('val', 'test'))
    print(f'A2: {va.sum()} validation photos ({va.mean():.1%}) and {te.sum()} test photos ({te.mean():.1%}) have a lesion in training '
          '(paper: 523 (34.8%) and 543 (36.1%))')
    bcn, isic = load_bcn20000(a.bcn_dir, a.bcn_csv), load_isic2018(a.isic2018_dir)
    check_no_overlap(ham, bcn, isic)
    print('no photo id is shared between HAM10000, BCN20000 and the ISIC 2018 test set')

    f1 = ham[['image_id', 'lesion_id', 'dx', 'split_a2', 'split_b']].rename(columns={'split_a2': 'splitA2', 'split_b': 'splitB'})
    f3 = pd.DataFrame(dict(image_id=isic['image_id'], lesion='isic_' + isic['lesion_id'], dx=isic['dx'], source=isic['source_name']))
    parts = [pd.DataFrame(dict(src=s, image_id=d['image_id'], lesion=s + '_' + d['lesion_id'], dx=d['dx'], split=sp))
             for s, d, sp in (('ham', ham, ham['split_b']), ('bcn', bcn, bcn['split_b']), ('isic', isic, 'ext'))]
    f2 = pd.concat(parts, ignore_index=True)
    for name, d in (('ham10000_splits_A2_B.csv', f1), ('partB_splits.csv', f2), ('isic2018_test_images.csv', f3)):
        d.to_csv(os.path.join(a.out, name), index=False)
        compare(name, d, 'image_id')


if __name__ == '__main__':
    main()
