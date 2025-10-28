import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import glob
import pickle
from utils import find_files, myprint, show_3d

#data_dir = 'E:/subjects/002_s_0295/mri'
data_dir = 'I:/sf2025/data/subjects/ADNI_041_S_0262_MR_MPR__GradWarp__B1_Correction__N3_Br_20071125142632961_S24586_I83107/mri'
fnames = find_files(data_dir, ".*mgz")

# print files1
for i, fname in enumerate(fnames):
    print (f"{i}:{fname}")

prompt = input(f"Enter a number to view the file or exit to quit\n")
while True:
    if prompt == "exit":
        exit()
    findex = int(prompt)
    fname = fnames[findex]

    ## Plot
    show_3d(fname, plane='axial', pid={fname})
    prompt = input(f"Enter a number to view the file or exit to quit\n")
