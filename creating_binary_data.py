from config import CN
import pickle
import numpy as np
import os
import nibabel as nib
from utils import extract_slice, min_max_norm, show_3d
import random
import torch
from torch.utils.data import Dataset
import torchio as tio
import time
from torch.utils.data import DataLoader

np.random.seed(42)
random.seed(10002)

"""
This script creates binary data for any chosen classes such as AD and CN. 
It creates a pickle file pids of choses class split into train, dev, and test with (80, 10, 10) ratio.
It is used to create the binary data for the binary classification model.
"""

def gene_2_class(self, x):
    if x == 2:
        ans = 0
    elif x == 3:
        ans = 1
    else:
        ans = 2
    return ans

with open(f"{CN.data_dir}/train_test_dev_patients.pickle", 'rb') as fin:
    patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)
with open(f"{CN.data_dir}/genotype_data.pickle", 'rb') as fin:
    genotype_dict = pickle.load(fin)

print(len(patient_ids_train))
print(len(patient_ids_dev))
print(len(patiend_ids_test))

all_pids = patient_ids_train + patient_ids_dev + patiend_ids_test

# Create data with interested groups
intrested_groups = ["AD", "CN"]
data = []
counts = {}
for pid in all_pids:
    iid = list(patient_dict[pid].keys())[0]
    if patient_dict[pid][iid]['group'] in intrested_groups:
        data.append(pid)
        if patient_dict[pid][iid]['group'] not in counts:
            counts[patient_dict[pid][iid]['group']] = 0
        counts[patient_dict[pid][iid]['group']] += 1

## Split into 80/10/10
n = len(data)
indices = [i for i in range(n)]
np.random.shuffle(data)
m1 = int(n * 0.8)
m2 = int(n * 0.9)
pids_train = data[0:m1]
pids_dev = data[m1:m2]
pids_test = data[m2:]

print (f"n = {n}, train = {len(pids_train)}, dev = {len(pids_dev)}, test = {len(pids_test)}")
print (counts)

with open(f"{CN.data_dir}/binary_data_cn_ad", 'wb') as fout:
    pickle.dump((pids_train, pids_dev, pids_test), fout)