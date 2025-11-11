# AD Classification with ResNet-18

This implementation provides a ResNet-18 model specifically designed for Alzheimer's Disease (AD) classification with 6 classes: CN, SMC, EMCI, MCI, LMCI, and AD.

## Model Architecture

### Backbone: ResNet-18
- **Pretrained**: Uses ImageNet pretrained weights
- **Input**: Modified for single-channel (grayscale) MRI slices
- **Output**: 6-class classification with softmax activation
- **Image Size**: 224×224 pixels

### Key Modifications
1. **First Convolution Layer**: Modified from 3-channel (RGB) to 1-channel (grayscale)
2. **Weight Initialization**: RGB weights averaged to create grayscale weights
3. **Final FC Layer**: Replaced with custom head for 6-class classification
4. **Dropout**: Added for regularization (0.5 and 0.3)

## Data Preparation

### Input Requirements
- **Format**: 2D axial MRI slices
- **Preprocessing**: Spatial normalization, intensity standardization
- **Size**: Resized to 224×224 pixels
- **Normalization**: Values normalized to [-1, 1] range

### Data Augmentation (Training Only)
- **Random Rotation**: ±10 degrees
- **Horizontal Flip**: 50% probability
- **Random Affine**: Translation (±10%) and scaling (0.9-1.1x)
- **Random Noise**: Small amount for robustness

## Training Procedure

### Optimization
- **Optimizer**: Adam with learning rate 1e-4
- **Loss Function**: Cross-entropy with optional class weights
- **Scheduler**: ReduceLROnPlateau with patience=5

### Training Parameters
- **Batch Size**: 32
- **Epochs**: Up to 100 with early stopping
- **Early Stopping**: Patience of 10 epochs
- **Validation**: Monitored for early stopping

### Class Weights
- Automatically computed to handle class imbalance
- Inverse frequency weighting

## Files

### Core Implementation
- `resnet18_ad_classifier.py`: Main implementation with all classes and functions
- `train_ad_resnet18.py`: Simple training script

### Key Classes

#### `ADConfig`
Configuration class containing all hyperparameters and settings.

#### `ModifiedResNet18`
ResNet-18 model with modifications for AD classification:
- Single-channel input
- 6-class output
- Pretrained weights transfer

#### `ADDataset`
Dataset class that handles:
- MRI slice loading
- Data augmentation
- Label encoding

#### `ADDataTransform`
Transformation pipeline for:
- Image resizing
- Normalization
- Augmentation

## Usage

### Quick Start
```bash
python train_ad_resnet18.py
```

### Custom Configuration
```python
from resnet18_ad_classifier import ADConfig, ModifiedResNet18

# Modify configuration
config = ADConfig()
config.batch_size = 16
config.learning_rate = 5e-5
config.num_epochs = 50

# Create model
model = ModifiedResNet18(num_classes=6, pretrained=True)
```

### Data Requirements
The implementation expects your existing data structure:
- `train_test_dev_patients.pickle`: Contains patient splits and metadata
- MRI files in NIfTI format
- Patient dictionary with group labels

## Model Outputs

### Training Metrics
- Training/validation loss and accuracy
- TensorBoard logging
- Early stopping based on validation loss

### Evaluation Results
- Test accuracy
- Classification report (precision, recall, F1-score)
- Confusion matrix
- Per-class performance metrics

## Saved Files

### Model Checkpoints
- `ad_resnet18_best.pth`: Best model based on validation loss
- `ad_resnet18_final.pth`: Final trained model

### Training History
- `ad_resnet18_history.pkl`: Training curves and test results

## Integration with Your Existing Code

This implementation:
- Uses your existing data structure and paths
- Follows your coding patterns and conventions
- Integrates with your current data loading pipeline
- Maintains compatibility with your existing utilities

## Performance Expectations

Based on the architecture and training procedure:
- **Expected Accuracy**: 70-85% depending on data quality
- **Training Time**: 2-4 hours on GPU
- **Memory Usage**: ~4GB GPU memory with batch size 32

## Customization

### Modify Data Augmentation
```python
config.rotation_range = 15  # Increase rotation
config.zoom_range = (0.8, 1.2)  # More aggressive scaling
```

### Change Model Architecture
```python
# Modify the FC layers in ModifiedResNet18
self.resnet.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, num_classes)
)
```

### Adjust Training Parameters
```python
config.batch_size = 16  # Smaller batches
config.learning_rate = 5e-5  # Lower learning rate
config.early_stopping_patience = 15  # More patience
```

## Troubleshooting

### Common Issues
1. **CUDA Out of Memory**: Reduce batch size
2. **Data Loading Errors**: Check file paths in ADConfig
3. **Poor Performance**: Try different learning rates or augmentation

### Performance Tips
- Use GPU acceleration when available
- Increase num_workers for faster data loading
- Monitor GPU memory usage
- Use mixed precision training for large models 