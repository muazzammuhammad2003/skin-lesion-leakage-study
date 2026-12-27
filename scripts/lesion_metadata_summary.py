#!/usr/bin/env python3
"""Age, sex and type of diagnosis confirmation of the lesions (Section 2.5, Table S22).

Sources, both public and not redistributed here:
    --isic2019-meta   ISIC_2019_Training_Metadata.csv (image, age_approx, sex): covers all HAM10000 photos and the BCN20000 photos of the
                      published training partition
    --isic2018-gt     ISIC2018_Task3_Test_GroundTruth.csv with the columns lesion_id, image_id, dx, dx_type, age, sex, dataset
Writes paper_results/stats/lesion_metadata_summary.csv and isic2018_diagnosis_confirmation.csv. One row per lesion (first photo).
Example:
    python scripts/lesion_metadata_summary.py --isic2019-meta data/ISIC2019/ISIC_2019_Training_Metadata.csv \
        --isic2018-gt data/ISIC2018_Task3_Test/ISIC2018_Task3_Test_GroundTruth.csv
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--isic2019-meta', required=True)
ap.add_argument('--isic2018-gt', required=True)
ap.add_argument('--root', default='.')
a = ap.parse_args()
P = lambda *x: os.path.join(a.root, *x)

meta = pd.read_csv(a.isic2019_meta).set_index('image')
ham = pd.read_csv(P('splits', 'ham10000_splits_A2_B.csv'))[['image_id', 'lesion_id']]
bcn = pd.read_csv(P('splits', 'partB_splits.csv')).query("src == 'bcn'")[['image_id', 'lesion']].rename(columns={'lesion': 'lesion_id'})
groups = {}
for name, d in (('HAM10000', ham), ('BCN20000', bcn)):
    k = d[d.image_id.isin(meta.index)]
    groups[name] = (k.assign(age=k.image_id.map(meta.age_approx), sex=k.image_id.map(meta.sex)), len(d), d.lesion_id.nunique())
used = pd.read_csv(P('splits', 'isic2018_test_images.csv')).image_id
gt = pd.read_csv(a.isic2018_gt)
gt = gt[gt.image_id.isin(used)]
for name, k in (('ISIC 2018, HAM10000 sources', gt[gt.dataset != 'external']), ('ISIC 2018, external', gt[gt.dataset == 'external'])):
    groups[name] = (k, len(k), k.lesion_id.nunique())

rows = []
for name, (k, n_photos, n_lesions) in groups.items():
    v = k.drop_duplicates('lesion_id')
    sex = v.sex.where(v.sex.isin(['female', 'male']), 'unknown').value_counts()
    rows.append(dict(group=name, photos=n_photos, photos_with_metadata=len(k), lesions=n_lesions, lesions_with_metadata=len(v), age_median=v.age.median(),
                     age_q1=v.age.quantile(.25), age_q3=v.age.quantile(.75), age_missing=int(v.age.isna().sum()),
                     **{s: int(sex.get(s, 0)) for s in ('female', 'male', 'unknown')}))
out = pd.DataFrame(rows).rename(columns={'unknown': 'sex_unknown'})
out.to_csv(P('paper_results', 'stats', 'lesion_metadata_summary.csv'), index=False)
print(out.to_string(index=False))
c = gt.drop_duplicates('lesion_id').groupby(['dx', 'dx_type']).size().unstack(fill_value=0)
c.to_csv(P('paper_results', 'stats', 'isic2018_diagnosis_confirmation.csv'))
print(c.assign(total=c.sum(axis=1)).to_string(), '\n', c.sum().to_dict())
