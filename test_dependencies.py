#!/usr/bin/env python3
"""
Test script to check all dependencies for the AD ResNet-18 implementation
"""

import sys
import os

def test_imports():
    """Test all required imports"""
    print("Testing imports...")
    
    # Test basic imports
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch: {e}")
        return False
    
    try:
        import torch.nn as nn
        print("✓ torch.nn")
    except ImportError as e:
        print(f"✗ torch.nn: {e}")
        return False
    
    try:
        import torch.optim as optim
        print("✓ torch.optim")
    except ImportError as e:
        print(f"✗ torch.optim: {e}")
        return False
    
    try:
        import torchvision
        print(f"✓ torchvision: {torchvision.__version__}")
    except ImportError as e:
        print(f"✗ torchvision: {e}")
        return False
    
    try:
        import torchvision.models as models
        print("✓ torchvision.models")
    except ImportError as e:
        print(f"✗ torchvision.models: {e}")
        return False
    
    try:
        import torchvision.transforms as transforms
        print("✓ torchvision.transforms")
    except ImportError as e:
        print(f"✗ torchvision.transforms: {e}")
        return False
    
    try:
        from torch.utils.data import Dataset, DataLoader
        print("✓ torch.utils.data")
    except ImportError as e:
        print(f"✗ torch.utils.data: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ numpy: {np.__version__}")
    except ImportError as e:
        print(f"✗ numpy: {e}")
        return False
    
    try:
        import nibabel as nib
        print(f"✓ nibabel: {nib.__version__}")
    except ImportError as e:
        print(f"✗ nibabel: {e}")
        return False
    
    try:
        import pickle
        print("✓ pickle")
    except ImportError as e:
        print(f"✗ pickle: {e}")
        return False
    
    try:
        from torch.utils.tensorboard import SummaryWriter
        print("✓ tensorboard")
    except ImportError as e:
        print(f"✗ tensorboard: {e}")
        return False
    
    try:
        from datetime import datetime
        print("✓ datetime")
    except ImportError as e:
        print(f"✗ datetime: {e}")
        return False
    
    try:
        import random
        print("✓ random")
    except ImportError as e:
        print(f"✗ random: {e}")
        return False
    
    try:
        from typing import Tuple, List, Dict, Optional
        print("✓ typing")
    except ImportError as e:
        print(f"✗ typing: {e}")
        return False
    
    try:
        import torch.nn.functional as F
        print("✓ torch.nn.functional")
    except ImportError as e:
        print(f"✗ torch.nn.functional: {e}")
        return False
    
    return True

def test_model_creation():
    """Test if we can create the model"""
    print("\nTesting model creation...")
    
    try:
        from resnet18_ad_classifier import ModifiedResNet18, ADConfig
        print("✓ Imported model classes")
        
        config = ADConfig()
        print("✓ Created config")
        
        model = ModifiedResNet18(num_classes=6, pretrained=True)
        print("✓ Created model")
        
        # Test forward pass
        import torch
        dummy_input = torch.randn(1, 1, 224, 224)
        output = model(dummy_input)
        print(f"✓ Forward pass successful, output shape: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_loading():
    """Test data loading"""
    print("\nTesting data loading...")
    
    try:
        from resnet18_ad_classifier import ADConfig
        import pickle
        config = ADConfig()
        
        # Check if data file exists
        data_file = f"{config.data_dir}/train_test_dev_patients.pickle"
        if os.path.exists(data_file):
            print(f"✓ Data file exists: {data_file}")
            
            # Try to load the data
            with open(data_file, 'rb') as fin:
                patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = pickle.load(fin)
            
            print(f"✓ Data loaded successfully:")
            print(f"  - Training patients: {len(patient_ids_train)}")
            print(f"  - Validation patients: {len(patient_ids_dev)}")
            print(f"  - Test patients: {len(patient_ids_test)}")
            
            return True
        else:
            print(f"✗ Data file not found: {data_file}")
            print("Please check the data path in ADConfig")
            return False
            
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    print("=" * 50)
    print("AD ResNet-18 Dependency Test")
    print("=" * 50)
    
    # Test imports
    imports_ok = test_imports()
    
    if imports_ok:
        print("\n✓ All imports successful!")
        
        # Test model creation
        model_ok = test_model_creation()
        
        if model_ok:
            print("\n✓ Model creation successful!")
            
            # Test data loading
            data_ok = test_data_loading()
            
            if data_ok:
                print("\n✓ All tests passed! You can run the training script.")
            else:
                print("\n✗ Data loading failed. Please check your data paths.")
        else:
            print("\n✗ Model creation failed.")
    else:
        print("\n✗ Some imports failed. Please install missing dependencies.")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    main() 