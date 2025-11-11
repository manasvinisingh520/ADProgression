from dataclasses import dataclass, field
import os
from tkinter import FALSE

from numpy import True_

@dataclass
class config:
    verbose: int = 0
    threshold: int = 8000
    thickness: int = 8 # thickness is 16 for FIXME
    planes: list = ('sagittal', 'axial', 'coronal')
    orders: list = ((0, 1, 2), (2, 0, 1), (1, 0, 2))
    feature: str = 'group'
    batch_size: int = 64
    data_dir: str = 'I:/sf2025/data'
    #cache_dir: str = 'J:/sf2025/cache'
    cache_dir: str = 'E:/sf2025/cache'
    model_dir: str = "I:/sf2025/models"
    log_dir: str = "D:/sf2025/logs"
    feature_dict = {
        "CN": 0,
        "EMCI": 1,
        "MCI": 2,
        "LMCI": 3,
        "SMC": 4,
        "AD": 5
    }
    max_workers: int = 16
    shuffle: int = 1
    stride: int = 4
    num2feature = ["CN", "EMCI", "MCI", "LMCI", "SMC", "AD"]
    colors = ["Green", "Yellow-Green", "Yellow", "Orange-Yellow", "Orange", "Red"]
    num_classes = 6
    use_multi_head = True
    fnn_extend_inputs = True
    use_resnet2 = False
    enable_augumentation = False
    fix_plane_in_extract_slice = None # Should be None during training, if fixed then it will use that number [0:2]
    load_image_from_cache = False
    use_scheduler = True
    use_max_normalization = True
    use_min_max_norm = False
    use_binary_classification = False
    preload_images = False
    pred_threshold = 0.5
    workers: int = 8
    use_class_weighted = True
    SEED = 42
    use_r3d_18 = True

CN = config()