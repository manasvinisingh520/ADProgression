import os
import re
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from config import CN
import random
import pandas as pd
import pickle
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader

def myprint(msg, verbosity, debug_level):
    if verbosity < debug_level:
        print (msg)

## display progress
def tick(lineno, num_lines, print_res=1, message=None):
    lineno[0] += 1
    if (lineno[0] % print_res == 0):
        p = int(lineno[0] * 100 / num_lines)
        if message:
            sys.stdout.write(f"\r {p}% " + message)
        else:
            sys.stdout.write(f"\r {p}%")
        sys.stdout.flush()

# Find files in a folder, matching a pattern
def find_files(dirname, pattern):
    files = []
    pattern_re = re.compile(pattern)

    for dirpath, dirnames, filenames in os.walk(dirname):
        # convert backward slash to forward slash
        dirpath = Path(dirpath).as_posix()
        filenames = [Path(f).as_posix() for f in filenames]
        for fname in filenames:
            if pattern_re.match(fname):
                files.append(f"{dirpath}/{fname}")
    return files

def show_3d(fname, plane=None, pid=None, no_tranpose=False):
    # plane: (sagital|coronal|axial)
    # sagittal -> left to right (default)
    # coronal -> anterior to posterior
    # axial -> inferior to superior
    fig, ax = plt.subplots(1, 1)

    order = {}
    order['sagittal'] = (0, 1, 2)
    order['axial'] = (2, 1, 0)
    order['coronal'] = (1, 2, 0)

    if os.path.isfile(fname):
        nib_data = nib.load(fname)
        #print (nib_data)
        #exit()
        images = nib.load(fname).get_fdata()
    else:
        images = fname
    image_shape = images.shape
    if image_shape[0] == 256 or image_shape == CN.thickness:
        order['sagittal'] = (2, 0, 1)
        order['coronal'] = (1, 0, 2)
        order['axial'] = (0, 1, 2)
    if not no_tranpose:
        images = np.transpose(images, axes=order[plane])

    def previous_slice(ax, plot_cid):
        """Go to the previous slice."""
        volume = ax[0].volume
        n = volume.shape[0]
        plot_cid[0] = (plot_cid[0] - 1) % n  # wrap around using %
        ax[0].images[0].set_array(np.rot90(volume[plot_cid[0]]))
        ax[0].set_title(f"{pid} Image {plot_cid[0]} {plane}")

    def next_slice(ax, plot_cid):
        """Go to the next slice."""
        volume = ax[0].volume
        n = volume.shape[0]
        plot_cid[0] = (plot_cid[0] + 1) % n
        ax[0].images[0].set_array(np.rot90(volume[plot_cid[0]]))
        ax[0].set_title(f"{pid} Image {plot_cid[0]} {plane}")

    def process_key(event, plot_cid):
        fig = event.canvas.figure
        ax = fig.axes
        if event.key == 'p':
            previous_slice(ax, plot_cid)
        elif event.key == 'n':
            next_slice(ax, plot_cid)
        fig.canvas.draw()

    def multi_slice_viewer(volume, ax):
        ax.volume = volume
        plot_cid = [volume.shape[0] // 2]
        img = volume[plot_cid[0]]
        ax.imshow(np.rot90(img), cmap='gray')
        ax.set_title(f"{pid} Image {plot_cid[0]} {plane}")
        fig.canvas.mpl_connect('key_press_event', lambda event: process_key(event, plot_cid))

    multi_slice_viewer(images, ax)
    plt.show()

# Extract a slice of given depth, plane and index
def extract_slice(fname: str, x_min: list, x_max:list, pid, iid, volume=None) -> np.array:
    #give all x for all planes and choose randomly here
    if CN.fix_plane_in_extract_slice is not None:
        plane = CN.fix_plane_in_extract_slice
    else:
        plane = np.random.randint(0,2)
    if CN.load_image_from_cache:
        #fff = random.choice(files)
        #volume = np.load(f"{CN.cache_dir}/{fff}", mmap_mode='r')
        volume = np.load(f"{CN.cache_dir}/{pid}_{iid}.npy", mmap_mode='r')
    else:
        #fname = f"E{fname[1:]}"
        #fname = 'G:/sf2025/data/subjects/ADNI_002_S_0295_MR_MPR__GradWarp__B1_Correction__N3_Br_20070802163654659_S32678_I64023/mri/brainmask.mgz'
        if volume is None:
            volume = nib.load(fname).get_fdata()

    images = np.transpose(volume, axes=CN.orders[plane])
    n = images.shape[0]
#    ans = np.count_nonzero(images, axis=(1,2))
#    valid = np.where(ans > CN.threshold)[0]
#    x_min = valid[0]
#    x_max = valid[-1]
#    print ("found images ", x_max - x_min + 1)
#    assert((x_max - x_min) > CN.thickness), \
#        f"Didn't have enough slices {fname}(x_min, x_max)=({x_min}, {x_max})"
    x = np.random.randint(x_min[plane], x_max[plane] - CN.thickness)
    volume = np.array(images[x : x + CN.thickness])
    return volume

def num_of_slices(fname: str) -> np.array:
    ### iterate through planes and find x_min, x_max for EACH plane
    volume = nib.load(fname).get_fdata()
    x_min_list = []
    x_max_list = []
    for plane in range(3):
        images = np.transpose(volume, axes=CN.orders[plane])
        n = images.shape[0]
        ans = np.count_nonzero(images, axis=(1, 2))
        valid = np.where(ans > CN.threshold)[0]
        x_min_list.append(valid[0])
        x_max_list.append(valid[-1])
    return x_min_list, x_max_list


## create patients info
"""
 1        
"""
def create_patient_info(image_dir, info_file):
    """
    :param image_dir: this is the directory where all brain images are present.
    :param info_file: this is cvs file containing patient information like age, gender, group etc.
    :return: tuple of patient ids and patient dict
    . List of all patients for which we have brainmask image
 2. Dict = {
   '<patient id>': {'<image_id>': {'date: <>, 'age': <>, 'sex': <>, 'condition': <>, x_min: <>, x_max: },
                   {'<image_id>': {.....}}
3. dump this info in pickle
    """
    # generate list of all patients
    print (f"Using data from {image_dir}")
    pid_re = re.compile(r'ADNI_(\d{3}_S_\d{4})')
    iid_re = re.compile(r'I\d+')
    patients_id = []
    all_files = []
    patient_dict = {}
    data = pd.read_csv(info_file)

    for file in os.listdir(image_dir):
        all_files.append(file)

    total_work = len(all_files)
    print (f'total images {total_work}')
    curr_work = [0]
    for i, fname in enumerate(all_files):
        tick(curr_work, total_work, print_res=1)
        if not pid_re.search(fname):
            continue
        pid = pid_re.findall(fname)[0]
        #print (fname, pid)
        if pid not in patients_id:
            patients_id.append(pid)
            patient_dict[pid] = {}
        image_id = iid_re.findall(fname)[0]

        # cvs has missing image ID (FIXME: we need to investigate this scenario)
        try:
            index = list(data["Image Data ID"]).index(image_id)
        except ValueError:
            print (f"\033[31m{image_id} not found.\033[0m")
            continue
        date = data["Acq Date"][index]
        age = data["Age"][index]
        sex = data["Sex"][index]
        group = data["Group"][index]

        ### We need handle this exception because sometimes freesurfer may have erroed out and
        ### didn't generate the iamge file
        try:
            x_min_list, x_max_list = num_of_slices(f"{CN.data_dir}/subjects/{fname}/mri/brainmask.mgz")
        except FileNotFoundError:
            print(f"\033[31mbrainmask is not found in {fname}.\033[0m")
            continue

        # Ig group information is not present, ignore this image
        if group == "Patient":
            continue

        patient_dict[pid][image_id] = {
                'date': date,
                'age': age,
                'sex': sex,
                'group': group,
                'xs': (x_min_list, x_max_list),
                'fname': f"{CN.data_dir}/subjects/{fname}/mri/brainmask.mgz"
        }
    with open(f"{CN.data_dir}/patient_info.pickle", 'wb') as fout:
        pickle.dump((patients_id, patient_dict), fout)
    return patients_id, patient_dict

## Normalization funciton
def min_max_norm(x: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    min_vals = np.min(x, axis=(1, 2), keepdims=True)
    max_vals = np.max(x, axis=(1, 2), keepdims=True)
    denominator = max_vals - min_vals + epsilon
    normalized_data = (x - min_vals) / denominator
    return normalized_data

def generate_f1_score(preds, labels, num_classes=CN.num_classes):
    # binary F1 score
    if num_classes == 2:
        true_pos = torch.sum((preds == 1) & (preds == labels))
        true_neg = torch.sum((preds == 0) & (preds == labels))
        false_pos = torch.sum((preds == 1) & (labels == 0))
        false_neg = torch.sum((preds == 0) & (labels == 1))
    else:
        true_pos = torch.zeros(num_classes, dtype=torch.float32)
        false_pos = torch.zeros(num_classes, dtype=torch.float32)
        false_neg = torch.zeros(num_classes, dtype=torch.float32)
        true_neg = torch.zeros(num_classes, dtype=torch.float32)

        for c in range(num_classes):
            true_pos[c] = torch.sum((preds == c) & (labels == c))
            true_neg[c] = torch.sum((preds != c) & (labels != c))
            false_pos[c] = torch.sum((preds == c) & (labels != c))
            false_neg[c] = torch.sum((preds != c) & (labels == c))

        #using micro f1_score
        true_pos = true_pos.sum()
        true_neg = true_neg.sum()
        false_pos = false_pos.sum()
        false_neg = false_neg.sum()

    #print (f"true_pos = {true_pos}, true_neg = {true_neg}, false_pos = {false_pos}, false_neg = {false_neg}")
    precision = true_pos / (true_pos + false_pos + 1e-8)
    recall = true_pos / (true_pos + false_neg + 1e-8)

    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
    #f1_score[torch.isnan(f1_score)] = 0

    return f1_score, true_pos, true_neg, false_pos, false_neg

def get_all_slices(fname, x_min, x_max, stride):
    # give all x for all planes
    X_all = []
    vol = nib.load(fname).get_fdata()
    for plane in range(3):
        volume = np.transpose(vol, axes=CN.orders[plane])
        for i in range(x_min[plane], x_max[plane], stride):
            x = volume[i : i + CN.thickness]
            x = min_max_norm(x)
            X_all.append(x)
    X_all = np.array(X_all)
    #print (f"fname {fname} has {len(X_all)} slices")
    X_all = torch.from_numpy(X_all).float()
    return X_all

## Load the model function
def load_model(model_name):
    model = torch.load(f'{CN.model_dir}/{model_name}/{model_name}.pth', weights_only=False)
    return model

## Get maximum repeating number
def max_repeating_element(arr):
    count = Counter(arr)
    return max(count, key=count.get)

def get_patient_data():
    #with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
    with open(f"{CN.data_dir}/train_test_dev_patients.pickle", 'rb') as fin:
        patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)
        print(f"Using {len(patient_ids_train)} for training")
        # take first five and run model
        patient_ids = patient_ids_train
        print(len(patient_ids))
    return patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict

## Compute class weight
def compute_class_weight():
    patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = get_patient_data()
    # Reset counter for all conditions
    count = {}
    for k in CN.feature_dict.keys():
        count[k] = 0
    for pid in patient_ids_train:
        for iid in patient_dict[pid].keys():
            condition = patient_dict[pid][iid]['group']
            count[condition] += 1

    # calculate inverse class frequency
    print (count)
    # Make sure order is same as class_id
    count = torch.tensor([count[CN.num2feature[i]] for i in range(CN.num_classes)])
    print (count)
    class_weights = 1.0/count
    class_weights = class_weights / class_weights.sum()
    return class_weights

def create_dataloader(X: np.array, Y: np.array, shuffle=True):
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.long)
    dataset = TensorDataset(X, Y)
    data_loader = DataLoader(dataset, CN.batch_size, shuffle)
    return data_loader, dataset

def extend_X(X_train, Y_train, pinfo_train, \
             X_dev, Y_dev, pinfo_dev, X_test, Y_test, pinfo_test):
    X = [X_train, X_dev, X_test]
    Y = [Y_train, Y_dev, Y_test]
    P = [pinfo_train, pinfo_dev, pinfo_test]
    # Read genotype data
    with open(f"{CN.data_dir}/genotype_data.pickle", 'rb') as fin:
        genotype_dict = pickle.load(fin)
    # read patient dict
    _, _, _, patient_dict = get_patient_data()
    for i in range(3):
        print (X[i].shape)
        new_features = []
        count_not_found = 0
        for pid, iid in P[i]:
            age = patient_dict[pid][iid]['age']/100
            sex = 0 if patient_dict[pid][iid]['sex'].lower() == "m" else 1
            if pid in genotype_dict:
                dad_gene, mom_gene = genotype_dict[pid]
            else:
                count_not_found += 1
                dad_gene, mom_gene = 0, 0
            dad_gene /= 4
            mom_gene /= 4
            new_features.append([age, sex, dad_gene, mom_gene])
        X[i] = np.hstack((X[i], new_features))
        print (X[i].shape)
        print (f"genotype not found for {count_not_found} patients")
    return X, Y, P


if __name__ == "__main__":
    print (compute_class_weight())