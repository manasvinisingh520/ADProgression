"""
Create or refresh the pickled train/dev/test patient split.

Loads prebuilt patient metadata, filters out subjects lacking images, shuffles
with a fixed seed, applies an 80/10/10 split, emits simple counts, and writes
`train_test_dev_patients.pickle` used across the training pipelines.
"""

import re
import os
import pandas as pd
from utils import num_of_slices
import pickle
from utils import create_patient_info
from config import CN
import random
import numpy as np

# fix the seed for repeatability
random.seed(1001)

with open(f"{CN.data_dir}/train_test_dev_patients.pickle", 'wb') as fout:
    #patient_ids, patient_dict = create_patient_info(f'{CN.data_dir}/subjects','F:/sf2025/data_in/ADSP-PHC__ADNI_T1_1.0_11_28_2024.csv')
    if 1:
        with open(f"{CN.data_dir}/patient_info.pickle", 'rb') as fin:
            patient_ids, patient_dict = pickle.load(fin)
    # Delete patient_ids for which there is no image
    temp = []
    count = {}
    for key in CN.feature_dict.keys():
        count[key] = 0

    for p in patient_ids:
        if len(patient_dict[p].keys()) > 0:
            temp.append(p)
            for image, v in patient_dict[p].items():
                count[v['group']] += 1
        else:
            print (f"WARN: {p} doesn't have any images")

    patient_ids = temp
    ## TBD: split train, dev, test (80, 10, 10)
    random.shuffle(patient_ids)
    n = len(patient_ids)
    train_n = int(n * 0.8)
    dev_n = int(n * 0.9)
    patient_ids_train = patient_ids[0:train_n]
    patient_ids_dev = patient_ids[train_n: dev_n]
    patient_ids_test = patient_ids[dev_n:]
    dev_samples = dev_n - train_n + 1
    test_samples = n - dev_n + 1
    print (f"total patients = {n}, train = {train_n}, dev = {dev_samples}, test = {test_samples}")
    print (count)
    pickle.dump((patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict),fout)
