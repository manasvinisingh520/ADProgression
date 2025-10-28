import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nibabel as nib
import os
import pickle
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import random
from typing import Tuple, List, Dict, Optional
import torch.nn.functional as F

# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class EfficientNetConfig:
    """Configuration class for EfficientNet-B0 AD classification model"""
    def __init__(self):
        # Model parameters
        self.num_classes = 6  # CN, SMC, EMCI, MCI, LMCI, AD
        self.input_channels = 3  # RGB (converted from grayscale)
        self.input_size = 224  # EfficientNet expects 224x224
        self.batch_size = 32
        self.learning_rate = 1e-4
        self.num_epochs = 100
        self.early_stopping_patience = 999  # Train all epochs
        
        # Data augmentation parameters
        self.rotation_range = 15  # degrees
        self.horizontal_flip_prob = 0.5
        self.zoom_range = (0.8, 1.2)
        self.brightness_contrast = 0.2
        
        # Paths
        self.data_dir = 'I:/sf2025/data'
        self.model_dir = "I:/sf2025/models"
        self.log_dir = "D:/sf2025/logs"
        self.cache_dir = 'E:/sf2025/cache'
        
        # Class mapping
        self.class_names = ["CN", "SMC", "EMCI", "MCI", "LMCI", "AD"]
        self.class_dict = {
            "CN": 0,
            "SMC": 1,
            "EMCI": 2,
            "MCI": 3,
            "LMCI": 4,
            "AD": 5
        }
        
        # Training parameters
        self.use_class_weights = True
        self.use_scheduler = True
        self.use_data_augmentation = True
        self.use_weight_decay = True
        self.weight_decay = 1e-4

class EfficientNetAD(nn.Module):
    """
    EfficientNet-B0 model for AD classification:
    - Original EfficientNet-B0 (7.9M parameters)
    - Grayscale to RGB conversion
    - 6-class output with softmax
    """
    
    def __init__(self, num_classes: int = 6, pretrained: bool = True):
        super(EfficientNetAD, self).__init__()
        
        # Load pretrained EfficientNet-B0
        if pretrained:
            self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            self.efficientnet = models.efficientnet_b0(weights=None)
        
        # Replace the classifier head for 6-class output
        num_features = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.efficientnet(x)

class EfficientNetDataTransform:
    """
    Data transformation pipeline for EfficientNet AD classification
    Includes grayscale to RGB conversion
    """
    
    def __init__(self, config: EfficientNetConfig, is_training: bool = True):
        self.config = config
        self.is_training = is_training
        
        # Base transforms
        self.transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((config.input_size, config.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # Grayscale normalization
        ])
        
        # Training-specific augmentation
        if is_training and config.use_data_augmentation:
            self.transforms = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((config.input_size, config.input_size)),
                transforms.RandomHorizontalFlip(p=config.horizontal_flip_prob),
                transforms.RandomRotation(degrees=config.rotation_range),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),
                    scale=(config.zoom_range[0], config.zoom_range[1])
                ),
                transforms.ColorJitter(brightness=config.brightness_contrast, 
                                    contrast=config.brightness_contrast),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])  # Grayscale normalization
            ])
    
    def __call__(self, image):
        # Apply transforms (resize, normalize, etc.)
        image = self.transforms(image)
        return image

class EfficientNetDataset(Dataset):
    """
    Dataset class for EfficientNet AD classification
    Handles grayscale to RGB conversion
    """
    
    def __init__(self, patient_ids: List[str], patient_dict: Dict, 
                 config: EfficientNetConfig, is_training: bool = True):
        self.patient_ids = patient_ids
        self.patient_dict = patient_dict
        self.config = config
        self.is_training = is_training
        self.transform = EfficientNetDataTransform(config, is_training)
        
        # Organize data
        self.samples = []
        for patient_id in patient_ids:
            if patient_id in patient_dict:
                for image_id in patient_dict[patient_id]:
                    sample_info = patient_dict[patient_id][image_id]
                    if 'group' in sample_info and sample_info['group'] in self.config.class_dict:
                        self.samples.append({
                            'patient_id': patient_id,
                            'image_id': image_id,
                            'file_path': sample_info['fname'],
                            'label': self.config.class_dict[sample_info['group']],
                            'xs': sample_info.get('xs', (None, None))
                        })
        
        print(f"EfficientNet Dataset initialized with {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load MRI slice
        try:
            # Load volume and extract slice
            volume = nib.load(sample['file_path']).get_fdata()
            
            # Extract slice based on xs coordinates if available
            x_min, x_max = sample['xs']
            # Robustly handle xs being a list or tuple or invalid
            if isinstance(x_min, list) and len(x_min) > 0:
                x_min = x_min[0]
            if isinstance(x_max, list) and len(x_max) > 0:
                x_max = x_max[0]
            # If not int, fallback
            if not isinstance(x_min, int) or not isinstance(x_max, int):
                slice_idx = volume.shape[2] // 2
            else:
                slice_idx = (x_min + x_max) // 2
            image = volume[:, :, slice_idx]
            
            # Ensure image is float32 and in [0, 1] range
            image = image.astype(np.float32)
            if image.max() > 1.0:
                image = image / 255.0
            
            # Apply transformations (resize to 224x224 and normalize)
            image = self.transform(image)  # Shape: (1, 224, 224)
            
            # Convert grayscale to RGB by duplicating channels
            image = image.repeat(3, 1, 1)  # Shape: (3, 224, 224)
            
            # Apply ImageNet normalization for RGB
            image = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
            
            return image, torch.tensor(sample['label'], dtype=torch.long)
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            # Return a dummy sample in case of error
            dummy_image = torch.zeros(3, self.config.input_size, self.config.input_size)
            return dummy_image, torch.tensor(0, dtype=torch.long)

def compute_class_weights_efficientnet(dataset: EfficientNetDataset) -> torch.Tensor:
    """Compute class weights for imbalanced dataset"""
    class_counts = torch.zeros(len(dataset.config.class_names))
    
    for _, label in dataset:
        class_counts[label] += 1
    
    # Use sqrt of inverse frequency for better balance
    weights = 1.0 / torch.sqrt(class_counts + 1)  # Add 1 to avoid division by zero
    weights = weights / weights.sum() * len(dataset.config.class_names)
    
    # Print class distribution for debugging
    print("Class distribution:")
    for i, (class_name, count) in enumerate(zip(dataset.config.class_names, class_counts)):
        print(f"  {class_name}: {count} samples")
    print(f"Class weights: {weights}")
    
    return weights

def train_efficientnet_model(model: nn.Module, 
                           train_loader: DataLoader,
                           val_loader: DataLoader,
                           config: EfficientNetConfig,
                           device: torch.device) -> Tuple[nn.Module, List[float], List[float], List[float], List[float]]:
    """
    Train the EfficientNet AD classification model
    """
    
    # Loss function
    if config.use_class_weights:
        class_weights = compute_class_weights_efficientnet(train_loader.dataset).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer with weight decay
    if config.use_weight_decay:
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    
    # Learning rate scheduler
    if config.use_scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
    
    # Training history
    train_losses = []
    val_losses = []
    train_f1_scores = []
    val_f1_scores = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    # TensorBoard writer
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    writer = SummaryWriter(log_dir=f"{config.log_dir}/efficientnet_ad_{timestamp}")
    
    print("Starting EfficientNet training...")
    
    for epoch in range(config.num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_predictions = []
        train_targets = []
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()
            
            # Store predictions and targets for F1 calculation
            train_predictions.extend(predicted.cpu().numpy())
            train_targets.extend(target.cpu().numpy())
            
            if batch_idx % 10 == 0:
                print(f'Epoch {epoch+1}/{config.num_epochs}, '
                      f'Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Calculate F1 score for training
        from sklearn.metrics import f1_score
        train_f1 = f1_score(train_targets, train_predictions, average='weighted')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
                
                # Store predictions and targets for F1 calculation
                val_predictions.extend(predicted.cpu().numpy())
                val_targets.extend(target.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Calculate F1 score for validation
        val_f1 = f1_score(val_targets, val_predictions, average='weighted')
        
        # Update learning rate
        if config.use_scheduler:
            scheduler.step(val_loss)
        
        # Log metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_f1_scores.append(train_f1)
        val_f1_scores.append(val_f1)
        
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Validation', val_acc, epoch)
        writer.add_scalar('F1/Train', train_f1, epoch)
        writer.add_scalar('F1/Validation', val_f1, epoch)
        
        print(f'Epoch {epoch+1}/{config.num_epochs}: '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Train F1: {train_f1:.4f}, '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1: {val_f1:.4f}')
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 
                      f"{config.model_dir}/efficientnet_ad_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    writer.close()
    return model, train_losses, val_losses, train_f1_scores, val_f1_scores

def evaluate_efficientnet_model(model: nn.Module, 
                              test_loader: DataLoader,
                              config: EfficientNetConfig,
                              device: torch.device) -> Dict:
    """
    Evaluate the trained EfficientNet model on test set
    """
    model.eval()
    test_loss = 0.0
    all_predictions = []
    all_targets = []
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    test_loss /= len(test_loader)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    accuracy = accuracy_score(all_targets, all_predictions)
    classification_rep = classification_report(all_targets, all_predictions, 
                                           target_names=config.class_names)
    confusion_mat = confusion_matrix(all_targets, all_predictions)
    
    results = {
        'test_loss': test_loss,
        'accuracy': accuracy,
        'classification_report': classification_rep,
        'confusion_matrix': confusion_mat,
        'predictions': all_predictions,
        'targets': all_targets
    }
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_rep)
    
    return results

def main():
    """Main training function for EfficientNet-B0"""
    
    # Initialize configuration
    config = EfficientNetConfig()
    
    print(f"Using device: {device}")
    print(f"Configuration: {config.__dict__}")
    
    # Load data
    try:
        with open(f"{config.data_dir}/train_test_dev_patients.pickle", 'rb') as fin:
            patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = pickle.load(fin)
        
        print(f"Loaded data: {len(patient_ids_train)} train, {len(patient_ids_dev)} dev, {len(patient_ids_test)} test")
        
    except FileNotFoundError:
        print("Data file not found. Please ensure the data path is correct.")
        return
    
    # Create datasets
    train_dataset = EfficientNetDataset(patient_ids_train, patient_dict, config, is_training=True)
    val_dataset = EfficientNetDataset(patient_ids_dev, patient_dict, config, is_training=False)
    test_dataset = EfficientNetDataset(patient_ids_test, patient_dict, config, is_training=False)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, 
                            shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, 
                          shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, 
                           shuffle=False, num_workers=4)
    
    # Initialize model
    model = EfficientNetAD(num_classes=config.num_classes, pretrained=True).to(device)
    
    print(f"EfficientNet-B0 initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Train model
    trained_model, train_losses, val_losses, train_f1_scores, val_f1_scores = train_efficientnet_model(
        model, train_loader, val_loader, config, device
    )
    
    # Evaluate model
    results = evaluate_efficientnet_model(trained_model, test_loader, config, device)
    
    # Save final model
    torch.save(trained_model.state_dict(), 
              f"{config.model_dir}/efficientnet_ad_final.pth")
    
    print("EfficientNet training completed successfully!")

if __name__ == "__main__":
    main() 