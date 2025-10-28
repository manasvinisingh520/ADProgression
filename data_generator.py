# =======================================
# Refactored: Unified Dataset Classes for All Use Cases
# This file contains PyTorch Dataset classes for handling medical imaging data
# with support for both single-head and multi-head classification tasks.
# =======================================
import sys
from utils import extract_slice, min_max_norm, show_3d
import os
import numpy as np
import nibabel as nib
import random
import torch
from torch.utils.data import Dataset
import torchio as tio  # Library for medical image augmentation
import time
import pickle
from torch.utils.data import DataLoader
import sys
from config import CN


class DataTransform:
    """
    Handles all data transformations including augmentation and normalization.
    Uses torchio for medical image-specific augmentations.
    """
    def __init__(self, enable_augmentation=False):
        """
        Initialize the transform pipeline.
        Args:
            enable_augmentation: Whether to apply data augmentation
        """
        self.enable_augmentation = enable_augmentation
        # Define augmentation pipeline using torchio
        self.transform = tio.Compose([
            tio.RandomFlip(axes=('LR', 'AP', 'IS'), flip_probability=0.5),  # Random flips in 3D
            tio.RandomAffine(scales=(0.9, 1.1), degrees=15),  # Random scaling and rotation
            tio.RandomNoise(mean=0, std=0.1),  # Add random noise
        ])

    def apply_transforms(self, x):
        """
        Apply transformations to the input data.
        Args:
            x: Input volume data
        Returns:
            Transformed and normalized volume
        """
        if self.enable_augmentation:
            # Add channel dimension for torchio
            x = np.expand_dims(x, axis=0)  # [C, D, H, W]
            subject = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(x)))
            subject = self.transform(subject)
            x = subject['image'].data.numpy()
            x = np.squeeze(x, axis=0)

        # Apply normalization based on configuration
        if CN.use_max_normalization:
            x = x / 255.0
        elif CN.use_min_max_norm:
            x = min_max_norm(x)

        return x


class BaseDataset(Dataset):
    """
    Base dataset class with common functionality for loading and managing medical imaging data.
    Handles patient data organization and volume loading.
    """
    def __init__(self, patient_ids, patient_dict):
        """
        Initialize the base dataset.
        Args:
            patient_ids: List of patient IDs to include
            patient_dict: Dictionary containing patient and image information
        """
        self.patient_ids = patient_ids
        self.patient_dict = patient_dict
        self.total_images = 0
        self.pids = []
        self.iids = []
        self.volumes = {}
        self.images_pre_loaded = CN.preload_images and len(patient_ids) < 200
        
        print(f" number of patients = {len(patient_ids)}")
        # Organize data for efficient access
        for p in patient_ids:
            self.total_images += len(patient_dict[p])
            self.pids.extend([p] * len(patient_dict[p]))
            self.iids.extend(patient_dict[p].keys())
            # Preload volumes if configured
            if self.images_pre_loaded:
                for iid in patient_dict[p].keys():
                    fname = patient_dict[p][iid]['fname']
                    if p not in self.volumes:
                        self.volumes[p] = {}
                    self.volumes[p][iid] = nib.load(fname).get_fdata()

    def __len__(self):
        """Return total number of images in the dataset."""
        return self.total_images

    def load_volume(self, p, iid):
        """
        Load volume data for a given patient and image ID.
        Args:
            p: Patient ID
            iid: Image ID
        Returns:
            Extracted slice from the volume
        """
        x_min_list, x_max_list = self.patient_dict[p][iid].get('xs', (None, None))
        # Use pre-loaded volume if available
        if self.images_pre_loaded and p in self.volumes and iid in self.volumes[p]:
            volume = self.volumes[p][iid]
            return np.array(extract_slice(self.patient_dict[p][iid]['fname'], x_min_list, x_max_list, p, iid, volume))
        return np.array(extract_slice(self.patient_dict[p][iid]['fname'], x_min_list, x_max_list, p, iid))


class MyDataset(BaseDataset):
    """
    Dataset class for single-head classification tasks.
    Supports both binary and multi-class classification.
    """
    def __init__(self, patient_ids, patient_dict, add_mdata=False, is_dev=False):
        """
        Initialize the dataset.
        Args:
            patient_ids: List of patient IDs
            patient_dict: Dictionary with patient/image info
            add_mdata: If True, returns metadata (pid, iid) with each sample
            is_dev: If True, disables augmentation (for validation/test)
        """
        super().__init__(patient_ids, patient_dict)
        self.add_mdata = add_mdata
        self.is_dev = is_dev
        # Enable augmentation only for training data
        self.transform = DataTransform(enable_augmentation=CN.enable_augumentation and not is_dev)

    def __getitem__(self, idx):
        """
        Get a single sample from the dataset.
        Args:
            idx: Index of the sample
        Returns:
            Tuple of (image, label) or (image, label, metadata)
        """
        p = self.pids[idx]
        iid = self.iids[idx]
        x = self.load_volume(p, iid)
        
        # Get label based on classification type
        y = CN.feature_dict[self.patient_dict[p][iid]['group']]
        if CN.use_binary_classification:
            y = 0 if self.patient_dict[p][iid]['group'] == 'CN' else 1

        # Apply transformations
        x = self.transform.apply_transforms(x)

        # Return with or without metadata
        if not self.add_mdata:
            return torch.from_numpy(x).float(), torch.tensor(y)
        else:
            return torch.from_numpy(x).float(), torch.tensor(y), (p, iid)


class MyDataset_Multihead(BaseDataset):
    """
    Dataset class for multi-task learning.
    Handles multiple prediction targets: group, age, sex, and genotype.
    """
    def __init__(self, patient_ids, patient_dict, genotype_dict):
        """
        Initialize the multi-head dataset.
        Args:
            patient_ids: List of patient IDs
            patient_dict: Dictionary with patient/image info
            genotype_dict: Dictionary with genotype information
        """
        super().__init__(patient_ids, patient_dict)
        self.genotype_dict = genotype_dict
        # No augmentation for multihead tasks
        self.transform = DataTransform(enable_augmentation=False)

    def gene_2_class(self, x):
        """
        Convert gene values to class indices.
        Args:
            x: Gene value
        Returns:
            Class index (0, 1, or 2)
        """
        if x == 2:
            return 0
        elif x == 3:
            return 1
        else:
            return 2

    def __getitem__(self, idx):
        """
        Get a single sample with multiple targets.
        Args:
            idx: Index of the sample
        Returns:
            Tuple of (image, (group_label, age, sex, dad_gene, mom_gene))
        """
        p = self.pids[idx]
        iid = self.iids[idx]
        x = self.load_volume(p, iid)
        y = CN.feature_dict[self.patient_dict[p][iid]['group']]
        
        # Apply transformations
        x = self.transform.apply_transforms(x)
        
        # Prepare multiple targets
        age = self.patient_dict[p][iid]['age'] / 100  # Normalize age
        sex = 0 if self.patient_dict[p][iid]['sex'].lower() == 'm' else 1
        
        # Get genotype information
        if p not in self.genotype_dict:
            dad_gene_, mom_gene_ = 3, 3
        else:
            dad_gene_, mom_gene_ = self.genotype_dict[p]
            
        dad_gene = self.gene_2_class(dad_gene_)
        mom_gene = self.gene_2_class(mom_gene_)
        
        return torch.from_numpy(x).float(), (
            torch.tensor(y),
            torch.tensor(age, dtype=torch.float32),
            torch.tensor(sex, dtype=torch.float32),
            torch.tensor(dad_gene),
            torch.tensor(mom_gene)
        )

if __name__ == '__main__':
    # Example usage of the dataset classes
    with open(f"{CN.data_dir}/train_test_dev_data.pickle", 'rb') as fin:
        patient_ids_train, patient_ids_dev, patiend_ids_test, patient_dict = pickle.load(fin)
        print(f"Using {len(patient_ids_train)} for training")

    # Create dataset and dataloader
    dataset = MyDataset(patient_ids_train, patient_dict)
    dataloader = DataLoader(dataset, batch_size=CN.batch_size, shuffle=CN.shuffle,
                            num_workers=CN.max_workers, pin_memory=True)
    steps_per_epoch = (len(dataset) + CN.batch_size - 1) // CN.batch_size

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Example of iterating through batches
    for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
