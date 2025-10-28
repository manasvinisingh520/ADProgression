# This script analyzes MRI brain scans to find and visualize the most informative slices
# It processes brain mask data to identify regions with maximum brain tissue and their boundaries

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import glob
import pickle
from utils import find_files, myprint, show_3d, extract_slice
import re
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import sys
from torchsummary import summary
from config import CN

data_dir = 'E:/subjects/002_s_0295/mri';
data_dir = 'I:/sf2025/data/subjects/ADNI_002_S_0295_MR_MT1__GradWarp__N3m_Br_20120322162736575_S84944_I291867/mri'
fnames = find_files(data_dir, "brainmask.mgz")

def annot_max(x, y, ax=None):
    """
    Calculate annotation coordinates and text for maximum point in the plot
    Args:
        x: x-coordinates
        y: y-coordinates
        ax: matplotlib axis object
    Returns:
        tuple: (x_coordinate, y_coordinate, annotation_text)
    """
    xmax = x[np.argmax(y)]
    ymax = max(y)
    y_coor = max(y)
    x_coor = xmax + 50
    text = "x={:.3f}, y={:.3f}".format(xmax, ymax)
    return (x_coor, y_coor, text)


for file in fnames:
    print("here")
    mri_data = nib.load(file)
    mri_array = mri_data.get_fdata()

    # Set the plane for analysis (0=Sagittal, 1=Axial, 2=Coronal)
    plane = 2

    max_volumes = []

    x_axis = []
    y_axis = []

    # Load the volume and transpose according to the selected plane
    volume = nib.load(file).get_fdata()
    all_slices = np.transpose(volume, axes=CN.orders[plane])

    # Calculate non-zero pixel count for each slice
    for n, slice in enumerate(all_slices):
        x_axis.append(n)
        y_axis.append(np.sum(slice != 0))

    # Plot the slice with maximum brain tissue
    fig, ax = plt.subplots(1, 1)
    mri_index = y_axis.index(max(y_axis))
    img = mri_array[mri_index]
    ax.imshow(np.rot90(img), cmap='gray')
    plt.title(f'mri slice {mri_index}')
    plt.show()

    # Create threshold line and find intersections
    y2 = [CN.threshold for i in range(len(x_axis))]
    intersections = []
    for idx, y in enumerate(y_axis):
        if y2[idx] < y:
            intersections.append(idx)

    # Plot analysis results
    plt.plot(x_axis, y_axis)  # Plot pixel counts
    plt.plot(x_axis, y2,color='blue')  # Plot threshold line
    # Plot vertical lines at intersection points
    plt.plot([min(intersections) for i in range(17000)], [i for i in range(17000)],color='black')
    plt.plot([max(intersections) for i in range(17000)], [i for i in range(17000)],color='black')
    plt.text(min(intersections)-15, 50, "x_min", color='red')
    plt.text(max(intersections)+7, 50, "x_max", color='red')
    plt.xlabel("MRI Index")
    plt.ylabel("Num. of pixels")
    # Set title based on plane orientation
    if plane == 0:
        plt.title("Sagittal")
    if plane == 1:
        plt.title("Axial")
    if plane == 2:
        plt.title("Coronal")
    # Add maximum point annotation
    annot_max(x_axis, y_axis)
    text_2 = annot_max(x_axis, y_axis)
    plt.text(text_2[0], text_2[1], text_2[2])
    plt.show()