"""Tiny synthetic stand-ins for HAM10000, BCN20000 and the ISIC 2018 test set (random noise images).

They only exercise the code paths (file formats, splits, training, prediction files, analysis). Numbers obtained
from them mean nothing. Usage: python tests/make_synthetic_data.py OUT_DIR
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

CLS = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
SITES = ['face', 'back', 'trunk', 'lower extremity', 'hand', 'scalp']


def noise_image(path, rng, size=48):
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)


def main(out):
    rng = np.random.default_rng(0)
    # ---- HAM10000: 420 photos, 300 lesions
    os.makedirs(f'{out}/HAM10000/images', exist_ok=True)
    rows, n_les = [], 300
    lesion_dx = [CLS[i % 7] for i in range(n_les)]
    for i in range(420):
        les = i if i < n_les else int(rng.integers(0, n_les))
        iid = f'ISIC_{1000000 + i}'
        rows.append(dict(lesion_id=f'HAM_{les:07d}', image_id=iid, dx=lesion_dx[les], dx_type='histo',
                         age=float(rng.integers(20, 80)) if i % 11 else np.nan, sex=['male', 'female', 'unknown'][i % 3],
                         localization=SITES[i % len(SITES)]))
        noise_image(f'{out}/HAM10000/images/{iid}.jpg', rng)
    pd.DataFrame(rows).to_csv(f'{out}/HAM10000/HAM10000_metadata.csv', index=False)
    # ---- BCN20000: 320 photos, 140 lesions, with the diagnosis fields of the ISIC Archive table and labels that are removed
    os.makedirs(f'{out}/BCN20000/images', exist_ok=True)
    fields = [('Malignant', 'Malignant melanocytic proliferations (Melanoma)', 'Melanoma, NOS'), ('Benign', 'Benign melanocytic proliferations', 'Nevus'),
              ('Malignant', 'Malignant epidermal proliferations', 'Basal cell carcinoma'), ('Benign', 'Benign epidermal proliferations', 'Seborrheic keratosis'),
              ('Benign', 'Benign epidermal proliferations', 'Solar lentigo'), ('Indeterminate', 'Indeterminate epidermal proliferations', 'Solar or actinic keratosis'),
              ('Malignant', 'Malignant epidermal proliferations', 'Squamous cell carcinoma, NOS'), ('Benign', 'Benign soft tissue proliferations - Fibro-histiocytic', 'Dermatofibroma'),
              ('Benign', 'Benign soft tissue proliferations - Vascular', np.nan)]
    rows = []
    for i in range(320):
        les = i if i < 140 else int(rng.integers(0, 140))
        d1, d2, d3 = fields[les % len(fields)]
        if les in (9, 18):
            d3 = 'Melanoma metastasis'
        if les == 27:
            d3 = 'Scar'
        if les == 36:
            d1 = d2 = d3 = np.nan
        iid = f'ISIC_{2000000 + i}'
        rows.append(dict(isic_id=iid, lesion_id=f'IL_{les:07d}', diagnosis_1=d1, diagnosis_2=d2, diagnosis_3=d3))
        noise_image(f'{out}/BCN20000/images/{iid}.jpg', rng)
    pd.DataFrame(rows).to_csv(f'{out}/BCN20000/metadata_bcn20000.csv', index=False)
    # ---- ISIC 2018 test: 90 photos, 70 lesions
    os.makedirs(f'{out}/ISIC2018/images', exist_ok=True)
    rows = []
    for i in range(90):
        les = i if i < 70 else int(rng.integers(0, 70))
        iid = f'ISIC_{3000000 + i}'
        rows.append(dict(image_id=iid, dx=CLS[les % 7], lesion_id=f'ISIC18_{les:04d}',
                         dataset='external' if les % 4 == 0 else 'vidir_modern'))
        noise_image(f'{out}/ISIC2018/images/{iid}.jpg', rng)
    pd.DataFrame(rows).to_csv(f'{out}/ISIC2018/ISIC2018_Task3_Test_GroundTruth.csv', index=False)
    print('synthetic data written to', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/tmp/synthetic')
