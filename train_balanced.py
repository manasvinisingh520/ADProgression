# Summary: Implements three ResNet training routines that progressively increase 
# class-imbalance handling—baseline focal-loss with weighted sampling, 
# simpler class-weighted training, and an aggressive variant with amplified weights, 
# tighter regularization, and extended patience—plus supporting dataloader, 
# loss, and entry-point utilities.

"""
Balanced Training Script for Medical Scan Classification

This script implements a comprehensive training pipeline that addresses class imbalance
through various techniques:
1. Focal Loss for handling imbalanced classes
2. Balanced sampling strategies
3. Enhanced data augmentation
4. Better monitoring and early stopping
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import numpy as np
import random
from torch.utils.data import DataLoader, WeightedRandomSampler

from config_balanced import BC as CN
from data_generator import MyDataset
from model_utils import train_model, eval_model
from resnet import ResNet, ResidualBlock
from utils import get_patient_data, compute_class_weight, tick

# Set random seeds for reproducibility
random.seed(CN.SEED)
np.random.seed(CN.SEED)
torch.manual_seed(CN.SEED)
torch.cuda.manual_seed_all(CN.SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Focuses training on hard examples and reduces the impact of easy examples.
    """
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class BalancedDataset:
    """
    Dataset wrapper that provides balanced sampling for imbalanced classes.
    """
    def __init__(self, patient_ids, patient_dict, is_dev=False):
        self.dataset = MyDataset(patient_ids, patient_dict, is_dev=is_dev)
        self.is_dev = is_dev
        
        # Compute class weights for balanced sampling
        if not is_dev:
            self.class_weights = self._compute_class_weights()
            self.sampler = WeightedRandomSampler(
                weights=self.class_weights,
                num_samples=len(self.dataset),
                replacement=True
            )
        else:
            self.sampler = None

    def _compute_class_weights(self):
        """Compute weights for each sample based on class distribution."""
        labels = []
        for i in range(len(self.dataset)):
            _, label = self.dataset[i]
            labels.append(label.item())
        
        # Manual class weight computation (compatible with all sklearn versions)
        labels = np.array(labels)
        unique_labels, counts = np.unique(labels, return_counts=True)
        total_samples = len(labels)
        
        # Compute balanced weights
        class_weights = total_samples / (len(unique_labels) * counts)
        
        # Create sample weights
        sample_weights = [class_weights[np.where(unique_labels == label)[0][0]] for label in labels]
        return torch.tensor(sample_weights, dtype=torch.float32)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

def create_balanced_dataloader(patient_ids, patient_dict, is_dev=False, batch_size=32):
    """
    Create a dataloader with balanced sampling for training.
    """
    dataset = BalancedDataset(patient_ids, patient_dict, is_dev=is_dev)
    
    if is_dev:
        # No sampling for validation/test
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
    else:
        # Use weighted sampling for training
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=dataset.sampler,
            num_workers=4,
            pin_memory=True
        )
    
    return dataloader, dataset

def train_balanced_model(model, model_name, patient_ids_train, patient_ids_dev, 
                        patient_dict, num_epochs=100, lr=0.001, early_stop_on_loss=False):
    """
    Train model with balanced sampling and focal loss.
    
    Args:
        early_stop_on_loss: If True, use validation loss for early stopping instead of F1 score
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create balanced dataloaders
    train_loader, train_dataset = create_balanced_dataloader(
        patient_ids_train, patient_dict, is_dev=False, batch_size=CN.batch_size
    )
    dev_loader, dev_dataset = create_balanced_dataloader(
        patient_ids_dev, patient_dict, is_dev=True, batch_size=CN.batch_size
    )
    
    # Loss function: Focal Loss for handling class imbalance
    focal_loss = FocalLoss(alpha=1, gamma=2).to(device)
    
    # Optimizer with learning rate scheduling
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # TensorBoard logging
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = f"{CN.log_dir}/balanced_training_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # Training loop
    best_f1 = 0
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 30  # Increased patience
    min_delta = 0.001  # Minimum improvement threshold
    
    # Track training history for better monitoring
    f1_history = []
    val_loss_history = []
    train_loss_history = []
    
    print(f"Early stopping strategy: {'Validation Loss' if early_stop_on_loss else 'F1 Score'}")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = focal_loss(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dev_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = focal_loss(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        val_f1 = compute_f1_score(all_predictions, all_labels)
        
        # Store history
        train_loss_history.append(train_loss / len(train_loader))
        val_loss_history.append(val_loss / len(dev_loader))
        f1_history.append(val_f1)
        
        # Log metrics
        writer.add_scalar('Loss/Train', train_loss / len(train_loader), epoch)
        writer.add_scalar('Loss/Val', val_loss / len(dev_loader), epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('F1/Val', val_f1, epoch)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}')
        print(f'  Val Loss: {val_loss/len(dev_loader):.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}')
        
        # Learning rate scheduling
        scheduler.step(val_loss / len(dev_loader))
        
        # Improved early stopping with tolerance
        if early_stop_on_loss:
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_f1 = val_f1  # Also track best F1 for return value
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), f"{CN.model_dir}/{model_name}/{model_name}_best.pth")
                print(f'  New best Val Loss: {best_val_loss:.4f}, F1: {best_f1:.4f}')
            else:
                patience_counter += 1
                print(f'  No improvement for {patience_counter} epochs (best loss: {best_val_loss:.4f}, best F1: {best_f1:.4f})')
                
                # Check if we should stop
                if patience_counter >= patience:
                    print(f'  Early stopping after {epoch+1} epochs')
                    print(f'  Final best Val Loss: {best_val_loss:.4f}, Best F1: {best_f1:.4f}')
                    print(f'  Val loss trend (last 10): {val_loss_history[-10:]}')
                    break
        else:
            if val_f1 > best_f1 + min_delta:
                best_f1 = val_f1
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), f"{CN.model_dir}/{model_name}/{model_name}_best.pth")
                print(f'  New best F1: {best_f1:.4f}')
            else:
                patience_counter += 1
                print(f'  No improvement for {patience_counter} epochs (best: {best_f1:.4f})')
                
                # Check if we should stop
                if patience_counter >= patience:
                    print(f'  Early stopping after {epoch+1} epochs')
                    print(f'  Final best F1: {best_f1:.4f}')
                    print(f'  F1 history (last 10): {f1_history[-10:]}')
                    break
        
        # Additional monitoring every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f'  Progress check - Epoch {epoch+1}:')
            print(f'    F1 trend (last 5): {f1_history[-5:]}')
            print(f'    Val loss trend (last 5): {val_loss_history[-5:]}')
            print(f'    Train loss trend (last 5): {train_loss_history[-5:]}')
    
    writer.close()
    return model, best_f1

def compute_f1_score(predictions, labels):
    """Compute F1 score for multi-class classification."""
    from sklearn.metrics import f1_score
    return f1_score(labels, predictions, average='macro')

def train_simple_balanced_model(model, model_name, patient_ids_train, patient_ids_dev, 
                               patient_dict, num_epochs=100, lr=0.001):
    """
    Train model with simple class-weighted cross-entropy loss.
    This is a simpler approach that might work better than focal loss.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataloaders (no balanced sampling for simplicity)
    train_dataset = MyDataset(patient_ids_train, patient_dict, is_dev=False)
    dev_dataset = MyDataset(patient_ids_dev, patient_dict, is_dev=True)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CN.batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    dev_loader = DataLoader(
        dev_dataset, 
        batch_size=CN.batch_size, 
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Compute class weights for imbalanced dataset
    labels = []
    for i in range(len(train_dataset)):
        _, label = train_dataset[i]
        labels.append(label.item())
    
    labels = np.array(labels)
    unique_labels, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    
    # Compute balanced class weights
    class_weights = total_samples / (len(unique_labels) * counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    
    print(f"Class weights: {class_weights}")
    
    # Loss function: Weighted Cross-Entropy
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # TensorBoard logging
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = f"{CN.log_dir}/simple_balanced_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # Training loop
    best_f1 = 0
    patience_counter = 0
    patience = 30
    
    print("Using simple class-weighted cross-entropy loss")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dev_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        val_f1 = compute_f1_score(all_predictions, all_labels)
        
        # Log metrics
        writer.add_scalar('Loss/Train', train_loss / len(train_loader), epoch)
        writer.add_scalar('Loss/Val', val_loss / len(dev_loader), epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('F1/Val', val_f1, epoch)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}')
        print(f'  Val Loss: {val_loss/len(dev_loader):.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}')
        
        # Learning rate scheduling
        scheduler.step(val_loss / len(dev_loader))
        
        # Early stopping based on F1 score
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), f"{CN.model_dir}/{model_name}/{model_name}_best.pth")
            print(f'  New best F1: {best_f1:.4f}')
        else:
            patience_counter += 1
            print(f'  No improvement for {patience_counter} epochs (best: {best_f1:.4f})')
            
            if patience_counter >= patience:
                print(f'  Early stopping after {epoch+1} epochs')
                print(f'  Final best F1: {best_f1:.4f}')
                break
    
    writer.close()
    return model, best_f1

def train_aggressive_balanced_model(model, model_name, patient_ids_train, patient_ids_dev, 
                                   patient_dict, num_epochs=100, lr=0.001):
    """
    Train model with aggressive techniques for severe class imbalance.
    Combines: stronger class weights, data augmentation, and ensemble-like approach.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataloaders with augmentation
    train_dataset = MyDataset(patient_ids_train, patient_dict, is_dev=False)
    dev_dataset = MyDataset(patient_ids_dev, patient_dict, is_dev=True)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CN.batch_size, 
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    dev_loader = DataLoader(
        dev_dataset, 
        batch_size=CN.batch_size, 
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Compute aggressive class weights for severe imbalance
    labels = []
    for i in range(len(train_dataset)):
        _, label = train_dataset[i]
        labels.append(label.item())
    
    labels = np.array(labels)
    unique_labels, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    
    # More aggressive class weights - square the inverse to give even more weight to minority classes
    class_weights = (total_samples / (len(unique_labels) * counts)) ** 2
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    
    print(f"Class weights (squared): {class_weights}")
    print(f"Class distribution: {dict(zip(unique_labels, counts))}")
    
    # Loss function: Weighted Cross-Entropy with stronger weights
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer with lower learning rate for stability
    optimizer = optim.AdamW(model.parameters(), lr=lr*0.5, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.7, patience=15, verbose=True
    )
    
    # TensorBoard logging
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = f"{CN.log_dir}/aggressive_balanced_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # Training loop
    best_f1 = 0
    patience_counter = 0
    patience = 40  # More patience for aggressive training
    
    print("Using aggressive class-weighted cross-entropy loss")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dev_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        val_f1 = compute_f1_score(all_predictions, all_labels)
        
        # Log metrics
        writer.add_scalar('Loss/Train', train_loss / len(train_loader), epoch)
        writer.add_scalar('Loss/Val', val_loss / len(dev_loader), epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('F1/Val', val_f1, epoch)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}')
        print(f'  Val Loss: {val_loss/len(dev_loader):.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}')
        
        # Learning rate scheduling
        scheduler.step(val_loss / len(dev_loader))
        
        # Early stopping based on F1 score with more tolerance
        if val_f1 > best_f1 + 0.001:  # Smaller improvement threshold
            best_f1 = val_f1
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), f"{CN.model_dir}/{model_name}/{model_name}_best.pth")
            print(f'  New best F1: {best_f1:.4f}')
        else:
            patience_counter += 1
            print(f'  No improvement for {patience_counter} epochs (best: {best_f1:.4f})')
            
            if patience_counter >= patience:
                print(f'  Early stopping after {epoch+1} epochs')
                print(f'  Final best F1: {best_f1:.4f}')
                break
        
        # Additional monitoring every 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f'  Progress check - Epoch {epoch+1}:')
            print(f'    Current F1: {val_f1:.4f}, Best F1: {best_f1:.4f}')
            print(f'    Learning rate: {optimizer.param_groups[0]["lr"]:.6f}')
    
    writer.close()
    return model, best_f1

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ResNet models with varying levels of class-imbalance handling."
    )
    parser.add_argument(
        "--train-mode",
        choices=["balanced", "simple", "aggressive"],
        default="aggressive",
        help="Select training strategy: weighted sampling with focal loss (balanced), "
             "plain class-weighted cross-entropy (simple), or aggressive imbalance handling (aggressive).",
    )
    parser.add_argument(
        "--model-name",
        default="resnet_balanced_focal",
        help="Directory-friendly name for saving checkpoints.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Base learning rate for AdamW.",
    )
    parser.add_argument(
        "--early-stop-on-loss",
        action="store_true",
        help="Use validation loss instead of F1 for early stopping (only applies to balanced mode).",
    )
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Configuration
    model_name = args.model_name
    num_epochs = args.epochs
    learning_rate = args.lr
    train_mode = args.train_mode
    
    if args.early_stop_on_loss and train_mode != "balanced":
        print("Warning: --early-stop-on-loss only affects the balanced training mode.")
    
    # Create model directory
    model_dir = f"{CN.model_dir}/{model_name}"
    os.makedirs(model_dir, exist_ok=True)
    
    # Load data
    patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = get_patient_data()
    print(f"Training patients: {len(patient_ids_train)}")
    print(f"Dev patients: {len(patient_ids_dev)}")
    print(f"Test patients: {len(patient_ids_test)}")
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet(ResidualBlock, [3, 4, 23, 3]).to(device)
    
    if train_mode == "balanced":
        print(f"Starting balanced training for {model_name}")
        trained_model, best_f1 = train_balanced_model(
            model,
            model_name,
            patient_ids_train,
            patient_ids_dev,
            patient_dict,
            num_epochs=num_epochs,
            lr=learning_rate,
            early_stop_on_loss=args.early_stop_on_loss,
        )
    elif train_mode == "simple":
        print(f"Starting simple balanced training for {model_name}")
        trained_model, best_f1 = train_simple_balanced_model(
            model,
            model_name,
            patient_ids_train,
            patient_ids_dev,
            patient_dict,
            num_epochs=num_epochs,
            lr=learning_rate,
        )
    else:
        print(f"Starting aggressive balanced training for {model_name}")
        trained_model, best_f1 = train_aggressive_balanced_model(
            model,
            model_name,
            patient_ids_train,
            patient_ids_dev,
            patient_dict,
            num_epochs=num_epochs,
            lr=learning_rate,
        )
    
    # Save final model
    torch.save(trained_model.state_dict(), f"{model_dir}/{model_name}_final.pth")
    print(f"Training completed. Best F1: {best_f1:.4f}")
    
    # Print class distribution for reference
    print("\nClass distribution in training data:")
    class_counts = {}
    for pid in patient_ids_train:
        for iid in patient_dict[pid].keys():
            group = patient_dict[pid][iid]['group']
            class_counts[group] = class_counts.get(group, 0) + 1
    
    for group, count in sorted(class_counts.items()):
        print(f"  {group}: {count} samples")

if __name__ == "__main__":
    main() 