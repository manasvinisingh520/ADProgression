# =======================================
# Data Summary Generator for Medical Imaging Dataset
# This script analyzes and summarizes the characteristics of a medical imaging dataset,
# including patient demographics, image counts, and group distributions.
# =======================================

import sys
from utils import extract_slice, min_max_norm, show_3d
import os
import numpy as np
import nibabel as nib
import random
from config import CN
import torch
from torch.utils.data import Dataset
import torchio as tio
import time
import pickle
from torch.utils.data import DataLoader
import sys

def dataSummary(patient_ids, patient_dict):
    """
    Generate a comprehensive summary of the dataset statistics.
    
    This function analyzes the dataset to provide insights about:
    - Total number of patients and images
    - Age distribution (range and average)
    - Sex distribution
    - Group classification distribution
    
    Args:
        patient_ids: List of patient IDs to analyze
        patient_dict: Dictionary containing patient and image information
    """
    # Initialize counters and storage lists
    total_patients = len(patient_ids)  # Count of unique patients
    total_images = 0  # Will store total number of images across all patients
    age_list = []  # Store ages for statistical analysis
    sex_list = []  # Store sex information for distribution analysis
    group_list = []  # Store group classifications for distribution analysis
    
    # Process each patient's data
    for p in patient_ids:
        # Count images for this patient
        total_images += len(patient_dict[p])
        
        # Get patient-level information from first image
        # (assuming all images from same patient have consistent attributes)
        first_image = next(iter(patient_dict[p].values()))
        
        # Collect demographic and classification data
        age_list.append(first_image['age'])
        sex_list.append(first_image['sex'])
        group_list.append(first_image['group'])
    
    # Print dataset size information
    print(f"Total number of patients: {total_patients}")
    print(f"Total number of images: {total_images}")
    
    # Calculate and display age statistics
    print(f"Age range: {min(age_list)} - {max(age_list)}")
    print(f"Average age: {sum(age_list) / len(age_list):.2f}")
    
    # Calculate and display sex distribution
    sex_counts = {}
    for sex in sex_list:
        sex_counts[sex] = sex_counts.get(sex, 0) + 1
    print("Sex distribution:")
    for sex, count in sex_counts.items():
        print(f"  {sex}: {count} patients")
    
    # Calculate and display group distribution
    group_counts = {}
    for group in group_list:
        group_counts[group] = group_counts.get(group, 0) + 1
    print("Group distribution:")
    for group, count in group_counts.items():
        print(f"  {group}: {count} patients")

if __name__ == '__main__':
    # Load the dataset from pickle file
    with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
        patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)
        print(f"Using {len(patient_ids_train)} for training")
    
    # Generate summary for training data
    print("\nTraining Data Summary:")
    print("=" * 50)
    dataSummary(patient_ids_train, patient_dict)
    
    # Generate summary for development data
    print("\nDevelopment Data Summary:")
    print("=" * 50)
    dataSummary(patient_ids_dev, patient_dict)
    
    # Generate summary for test data
    print("\nTest Data Summary:")
    print("=" * 50)
    dataSummary(patiend_ids_test, patient_dict)




