#!/usr/bin/env python3
"""Write the split files of the study and check them against the numbers in the paper.

Outputs (in --out, default splits/):
    ham10000_splits.csv   image_id, lesion_id, dx, split_a2, split_b, n_photos, a2_leaked      (Table 2)
    bcn20000_split.csv    image_id, lesion_id, dx, diagnosis, split_b, n_photos                (Section 3.4)
    isic2018_test.csv     image_id, lesion_id, dx, source_name, external, n_photos             (Table 4)

Example:
    python scripts/make_splits.py --ham-dir data/HAM10000 --bcn-dir data/BCN20000 \
        --isic2018-dir data/ISIC2018_Task3_Test
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from skinlesion.data import check_no_overlap, load_bcn20000, load_ham10000, load_isic2018  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ham-dir', required=True)
    ap.add_argument('--bcn-dir', default=None)
    ap.add_argument('--bcn-csv', default=None, help='BCN20000 metadata table (default: first csv under --bcn-dir)')
    ap.add_argument('--bcn-diag-col', default=None)
    ap.add_argument('--isic2018-dir', default=None)
    ap.add_argument('--out', default='splits')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ham = load_ham10000(a.ham_dir)                      # asserts the photo counts of Table 2 for A2 and B
    ham[['image_id', 'lesion_id', 'dx', 'split_a2', 'split_b', 'n_photos', 'a2_leaked']].to_csv(
        os.path.join(a.out, 'ham10000_splits.csv'), index=False)
    for name in ('split_a2', 'split_b'):
        print(name, 'photos', ham[name].value_counts().to_dict(),
              '| lesions', ham.groupby(name)['lesion_id'].nunique().to_dict())
    va = ham[ham['split_a2'] == 'val']['a2_leaked']
    te = ham[ham['split_a2'] == 'test']['a2_leaked']
    print(f'A2 leakage: {va.sum()} validation photos ({va.mean():.1%}) and {te.sum()} test photos ({te.mean():.1%}) '
          f'have a lesion in training (paper: 523 (34.8%) and 543 (36.1%))')

    bcn = isic = None
    if a.bcn_dir:
        bcn = load_bcn20000(a.bcn_dir, a.bcn_csv, a.bcn_diag_col)
        bcn[['image_id', 'lesion_id', 'dx', 'diagnosis', 'split_b', 'n_photos']].to_csv(
            os.path.join(a.out, 'bcn20000_split.csv'), index=False)
    if a.isic2018_dir:
        isic = load_isic2018(a.isic2018_dir)
        isic[['image_id', 'lesion_id', 'dx', 'source_name', 'external', 'n_photos']].to_csv(
            os.path.join(a.out, 'isic2018_test.csv'), index=False)
    if bcn is not None and isic is not None:
        check_no_overlap(ham, bcn, isic)
        print('no photo id is shared between HAM10000, BCN20000 and the ISIC 2018 test set')
    print('written to', a.out)


if __name__ == '__main__':
    main()
