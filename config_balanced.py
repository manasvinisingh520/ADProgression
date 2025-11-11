"""
Configuration for Balanced Training (train_balanced.py)
This is for experiement to see if class weight or different class balance strategy can improve the performance.
This is only used for train_balanced.py as an experiment.
This configuration file contains optimized settings for training with class imbalance.
"""

from dataclasses import dataclass, field
import os

@dataclass
class BalancedConfig:
    # Data settings
    verbose: int = 0
    threshold: int = 8000
    thickness: int = 8
    planes: list = ('sagittal', 'axial', 'coronal')
    orders: list = ((0, 1, 2), (2, 0, 1), (1, 0, 2))
    feature: str = 'group'
    batch_size: int = 32  # Smaller batch size for better generalization
    data_dir: str = 'I:/sf2025/data'
    cache_dir: str = 'E:/sf2025/cache'
    model_dir: str = "I:/sf2025/models"
    log_dir: str = "D:/sf2025/logs"
    
    # Class definitions
    feature_dict = {
        "CN": 0,
        "EMCI": 1,
        "MCI": 2,
        "LMCI": 3,
        "SMC": 4,
        "AD": 5
    }
    num2feature = ["CN", "EMCI", "MCI", "LMCI", "SMC", "AD"]
    colors = ["Green", "Yellow-Green", "Yellow", "Orange-Yellow", "Orange", "Red"]
    num_classes = 6
    
    # Training settings optimized for imbalance
    max_workers: int = 8
    shuffle: int = 1
    stride: int = 4
    use_multi_head = False  # Use single-head for balanced training
    fnn_extend_inputs = False  # No extended inputs for this approach
    use_resnet2 = False
    enable_augumentation = True  # Enable augmentation for minority classes
    fix_plane_in_extract_slice = None
    load_image_from_cache = False
    use_scheduler = True
    use_max_normalization = True
    use_min_max_norm = False
    use_binary_classification = False
    preload_images = False
    pred_threshold = 0.5
    workers: int = 4
    use_class_weighted = False  # We'll use focal loss instead
    SEED = 42
    
    # Focal Loss parameters
    focal_alpha = 1.0
    focal_gamma = 2.0
    
    # Training parameters
    learning_rate = 0.001
    weight_decay = 0.01
    num_epochs = 150
    patience = 20
    lr_patience = 10
    lr_factor = 0.5
    
    # Balanced sampling
    use_balanced_sampling = True
    oversample_minority = True
    
    # Model architecture
    dropout_rate = 0.3
    use_batch_norm = True

# Create configuration instance
BC = BalancedConfig() 