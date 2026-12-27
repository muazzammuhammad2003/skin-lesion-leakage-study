#!/usr/bin/env python3
"""Subtype (actinic keratosis or squamous cell carcinoma) of the BCN20000 photos mapped to akiec (Section 2.4).

Writes splits/bcn20000_akiec_subtypes.csv (image_id, lesion, split, subtype), which scripts/partC_subgroups.py reads.
A lesion has one diagnosis, so the subtype of one photo holds for all photos of its lesion. Sources:
    --isic2019-gt   ISIC_2019_Training_GroundTruth.csv (columns image, AK, SCC); covers part of the photos; lesions without a
                    photo in that training partition get the subtype 'unknown'.
    --bcn-csv       ISIC Archive metadata table of BCN20000 (isic_id, diagnosis_3); covers all photos, used for the
                    deposited file.
Example:
    python scripts/bcn_akiec_subtypes.py --bcn-csv data/BCN20000/metadata_bcn20000.csv --out splits_check/bcn20000_akiec_subtypes.csv
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument('--isic2019-gt')
g.add_argument('--bcn-csv')
ap.add_argument('--splits', default='splits/partB_splits.csv')
ap.add_argument('--out', default='splits/bcn20000_akiec_subtypes.csv')
a = ap.parse_args()

s = pd.read_csv(a.splits)
s = s[(s.src == 'bcn') & (s.dx == 'akiec')][['image_id', 'lesion', 'split']].reset_index(drop=True)
if a.isic2019_gt:
    t = pd.read_csv(a.isic2019_gt).set_index('image')
    photo = s.image_id.map(t.AK.eq(1).map({True: 'AK', False: None}).fillna(t.SCC.eq(1).map({True: 'SCC', False: None})))
else:
    t = pd.read_csv(a.bcn_csv, low_memory=False).set_index('isic_id').diagnosis_3.astype(str).str.lower()
    photo = s.image_id.map(t).map(lambda d: 'SCC' if 'squamous' in str(d) else 'AK' if 'actinic' in str(d) else None)
per_lesion = photo.groupby(s.lesion).agg(lambda v: sorted(set(v.dropna())))
assert (per_lesion.map(len) <= 1).all(), 'a lesion has photos with different subtypes'
s['subtype'] = s.lesion.map(per_lesion.map(lambda v: v[0] if v else 'unknown'))
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
s.to_csv(a.out, index=False)
u = s.drop_duplicates('lesion')
print('photos ', photo.fillna('no label in this source').value_counts().to_dict())
print('lesions', u.subtype.value_counts().to_dict(), '| test lesions', u[u.split == 'test'].subtype.value_counts().to_dict())
print('written to', a.out)
