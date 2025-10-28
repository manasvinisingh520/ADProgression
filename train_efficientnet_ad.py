#!/usr/bin/env python3
"""
Training script for AD classification using EfficientNet-B0
"""

import os
import sys
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import numpy as np
import random

# Import the EfficientNet AD classifier implementation
from efficientnet_ad_classifier import (
    EfficientNetConfig, EfficientNetAD, EfficientNetDataset, 
    train_efficientnet_model, evaluate_efficientnet_model
)

# Set environment variable to disable oneDNN custom operations
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

def main():
    """Main training function for EfficientNet-B0"""
    
    # Initialize configuration
    config = EfficientNetConfig()
    
    # Set random seeds
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load your existing data structure
    try:
        with open(f"{config.data_dir}/train_test_dev_patients.pickle", 'rb') as fin:
            patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = pickle.load(fin)
        
        print(f"Data loaded successfully:")
        print(f"  Training patients: {len(patient_ids_train)}")
        print(f"  Validation patients: {len(patient_ids_dev)}")
        print(f"  Test patients: {len(patient_ids_test)}")
        
    except FileNotFoundError:
        print(f"Error: Could not find data file at {config.data_dir}/train_test_dev_patients.pickle")
        print("Please ensure your data path is correct in the EfficientNetConfig class")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Create datasets
    print("Creating EfficientNet datasets...")
    train_dataset = EfficientNetDataset(patient_ids_train, patient_dict, config, is_training=True)
    val_dataset = EfficientNetDataset(patient_ids_dev, patient_dict, config, is_training=False)
    test_dataset = EfficientNetDataset(patient_ids_test, patient_dict, config, is_training=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Data loaders created:")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Initialize model
    print("Initializing EfficientNet-B0 model...")
    model = EfficientNetAD(num_classes=config.num_classes, pretrained=True).to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"EfficientNet-B0 parameters: {total_params:,} total, {trainable_params:,} trainable")
    
    # Create model directory
    os.makedirs(config.model_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Train model
    print("\nStarting EfficientNet-B0 training...")
    trained_model, train_losses, val_losses, train_f1_scores, val_f1_scores = train_efficientnet_model(
        model, train_loader, val_loader, config, device
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    results = evaluate_efficientnet_model(trained_model, test_loader, config, device)
    
    # Save final model and results
    model_save_path = f"{config.model_dir}/efficientnet_ad_final.pth"
    torch.save(trained_model.state_dict(), model_save_path)
    print(f"Model saved to: {model_save_path}")
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_f1_scores': train_f1_scores,
        'val_f1_scores': val_f1_scores,
        'test_results': results
    }
    
    history_save_path = f"{config.model_dir}/efficientnet_ad_history.pkl"
    with open(history_save_path, 'wb') as fout:
        pickle.dump(history, fout)
    print(f"Training history saved to: {history_save_path}")
    
    print("\nEfficientNet-B0 training completed successfully!")
    print(f"Final test accuracy: {results['accuracy']:.4f}")

if __name__ == "__main__":
    main() 