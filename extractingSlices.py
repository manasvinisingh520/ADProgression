"""
Utility script for inspecting brain-mask volumes and tuning slice-thresholds.

Loads every `brainmask.mgz` under the configured subject directory, counts how
many slices remain when different non-zero voxel thresholds are applied, and
plots histograms highlighting the default cutoff. Also prints summary stats so
it’s easy to decide on a threshold that balances subject coverage versus slice
quality.
"""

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
from config import CN

# Set data directory paths
data_dir = 'E:/subjects/002_s_0295/mri'  # Original path
data_dir = 'D:/sf2025/data/subjects'     # Current path
# Find all brain mask files in the directory
fnames = find_files(data_dir, "brainmask.mgz")

# Initialize lists to store analysis results
thresholds_to_test = [4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
threshold_results = {}  # Store results for each threshold
true_images = [] # Store number of valid slices for each brain mask (using default threshold)

def num_images(ans, threshold):
    """
    Calculate the number of consecutive valid slices above a threshold.
    
    Args:
        ans: Array of non-zero counts for each slice
        threshold: Minimum count to consider a slice valid
    
    Returns:
        Number of consecutive valid slices
    """
    valid = np.where(ans > threshold)[0]  # Find indices of slices above threshold
    num_images = 0
    if len(valid) > 0:
        x_min = valid[0]  # First valid slice
        x_max = valid[-1] # Last valid slice
        num_images = x_max - x_min + 1  # Count of consecutive valid slices
    return num_images

# Initialize results dictionary
for threshold in thresholds_to_test:
    threshold_results[threshold] = []

# Process each brain mask file
for i, fname in enumerate(fnames):
    plane = np.random.randint(0, 2)
    volume = nib.load(fname).get_fdata()
    images = np.transpose(volume, axes=CN.orders[plane])
    n = images.shape[0]
    ans = np.count_nonzero(images, axis=(1, 2))
    
    # Test all thresholds and store results
    for threshold in thresholds_to_test:
        valid_slice_count = num_images(ans, threshold)
        threshold_results[threshold].append(valid_slice_count)
    
    # Use fixed threshold to identify valid slices (for backward compatibility)
    threshold = 12000
    imgs = ans > threshold
    
    # Check if there are enough valid slices (minimum 8)
    if np.sum(imgs) < 8:
        print(f"wont work for {fname}")
    
    # Store the total number of valid slices for this brain mask (using default threshold)
    true_images.append(np.sum(imgs))

# Create subplot with histogram for each threshold
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('Histogram of Valid Slices for Different Thresholds', fontsize=16)

# Flatten axes for easier iteration
axes_flat = axes.flatten()

for idx, threshold in enumerate(thresholds_to_test):
    ax = axes_flat[idx]
    
    # Create histogram
    if threshold == 8000:  # Highlight 8000 threshold in red
        color = 'red'
        alpha = 0.8
        edgecolor = 'darkred'
    else:
        color = 'skyblue'
        alpha = 0.6
        edgecolor = 'black'
    
    ax.hist(threshold_results[threshold], bins=10, color=color, alpha=alpha, 
            edgecolor=edgecolor, linewidth=1.5)
    
    # Calculate statistics
    mean_slices = np.mean(threshold_results[threshold])
    median_slices = np.median(threshold_results[threshold])
    total_subjects = len(threshold_results[threshold])
    subjects_with_slices = np.sum(np.array(threshold_results[threshold]) > 0)
    
    ax.set_title(f'Threshold: {threshold:,}\nMean: {mean_slices:.1f}, Median: {median_slices:.1f}')
    ax.set_xlabel('Number of Valid Slices')
    ax.set_ylabel('Frequency')
    
    # Add text box with statistics
    stats_text = f'Total: {total_subjects}\nValid: {subjects_with_slices}\nDiscarded: {total_subjects - subjects_with_slices}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Remove empty subplots if any
for idx in range(len(thresholds_to_test), len(axes_flat)):
    axes_flat[idx].set_visible(False)

plt.tight_layout()
plt.show()

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS FOR ALL THRESHOLDS")
print("="*80)
print(f"{'Threshold':<10} {'Mean':<8} {'Median':<8} {'Total':<8} {'Valid':<8} {'Discarded':<10} {'Discard%':<10}")
print("-"*80)

for threshold in thresholds_to_test:
    data = threshold_results[threshold]
    mean_slices = np.mean(data)
    median_slices = np.median(data)
    total_subjects = len(data)
    subjects_with_slices = np.sum(np.array(data) > 0)
    discarded = total_subjects - subjects_with_slices
    discard_percentage = (discarded / total_subjects) * 100 if total_subjects > 0 else 0
    
    # Highlight 8000 threshold
    if threshold == 8000:
        print(f"{threshold:<10} {mean_slices:<8.1f} {median_slices:<8.1f} {total_subjects:<8} {subjects_with_slices:<8} {discarded:<10} {discard_percentage:<10.1f}% ***8000***")
    else:
        print(f"{threshold:<10} {mean_slices:<8.1f} {median_slices:<8.1f} {total_subjects:<8} {subjects_with_slices:<8} {discarded:<10} {discard_percentage:<10.1f}%")

print("="*80)
print("***8000*** = Current config threshold (highlighted in red)")
print("Valid = Subjects with at least 1 valid slice")
print("Discarded = Subjects with 0 valid slices")
print("Discard% = Percentage of subjects discarded")