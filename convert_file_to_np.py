# =======================================
# Script: convert_file_to_np.py
# Purpose: Convert medical image files (e.g., NIfTI) to numpy arrays and optionally cache them for faster access.
# =======================================
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import sys
import re
from config import CN
import nibabel as nib
from utils import tick
import time
from utils import extract_slice
from torch.utils.data import DataLoader


def write_to_cache(patient_dict):
    """
    Loads image volumes for each patient/image ID in patient_dict,
    appends them to a list, and saves the list as a numpy file for caching.
    """
    total_work = 200  # Set to 200 for demonstration; adjust as needed
#    for pid in patient_dict.keys():
#        for iid in patient_dict[pid].keys():
#            total_work += 1
    print (f'total images {total_work}')
    curr_work = [0]
    data = []
    for pid in sorted(patient_dict.keys()):
        for iid in sorted(patient_dict[pid].keys()):
            fname = patient_dict[pid][iid]['fname']
            volume = nib.load(fname).get_fdata()  # Load image volume
            data.append(volume)
            #np.save(f"{CN.cache_dir}/{pid}_{iid}.npy", volume)  # Optionally save each volume separately
            tick(curr_work, total_work, print_res=1)  # Progress indicator
            if curr_work[0] > 200:
                np.save(f"{CN.cache_dir}/data.npy", data)  # Save all volumes as a single numpy file
                exit()

if __name__ == "__main__":
    # Load patient data from pickle file
    with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
        patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)
        #write_to_cache(patient_dict)
        #exit()

        total_work = 200  # Set to 200 for demonstration; adjust as needed
#        for pid in patient_dict.keys():
#            for iid in patient_dict[pid].keys():
#                total_work += 1
        print(f'total images {total_work}')
        curr_work = [0]
        num_files_not_there = 0

        t0 = time.time()
        fname = f"{CN.cache_dir}/data.npy"
        data = np.load(fname, mmap_mode='r')  # Load cached numpy data (memory-mapped)
        i = 0
        for pid in sorted(patient_dict.keys()):
            for iid in sorted(patient_dict[pid].keys()):
                fname = patient_dict[pid][iid]['fname']
                xmin, xmax = patient_dict[pid][iid]['xs']
                #v = extract_slice(fname, xmin, xmax, pid, iid)  # Optionally extract a slice
                #fname = f"E{fname[1:]}"
                #volume = nib.load(fname).get_fdata()
                #fname = f"{CN.cache_dir}/{pid}_{iid}.npy"
                volume = data[i]  # Get preloaded volume from numpy array
                i += 1
                tick(curr_work, total_work, print_res=1)  # Progress indicator
                if curr_work[0] > 200:

                    t1 = time.time()
                    print(f"time taken {t1 - t0:0.6f}")
                    exit()

