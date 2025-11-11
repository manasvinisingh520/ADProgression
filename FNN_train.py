"""
Train the secondary FNN classifier on aggregated slice predictions.

Loads precomputed features (`prediction_over_slices_stride1*.pickle`) produced
by `model_evaluator.py`, optionally augments them with patient metadata, and
fine-tunes/continues the appropriate single-head or multi-head FNN variant.
Handles dataloader setup, TensorBoard logging, long-run training, and persists
updated metrics plus weights back into the model directory.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchsummary import summary
from config import CN
import pickle
import os
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from torch.utils.data import TensorDataset, DataLoader
from utils import tick, generate_f1_score, get_patient_data
import numpy as np
from model_utils import train_fnn_model, eval_fnn_model
from FNN_model import SimpleFNN
from utils import extend_X
import random

# Set random seeds for reproducibility
random.seed(CN.SEED)
np.random.seed(CN.SEED)
torch.manual_seed(CN.SEED)
torch.cuda.manual_seed_all(CN.SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

CN.batch_size = 256

def create_dataloader(X: np.array, Y: np.array, shuffle=True, batch_size=CN.batch_size):
    """
    Create PyTorch DataLoader for training/validation/testing.
    
    Args:
        X: Input features array
        Y: Target labels array
        shuffle: Whether to shuffle the data
        batch_size: Size of each training batch
    
    Returns:
        DataLoader and Dataset objects
    """
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.long)
    dataset = TensorDataset(X, Y)
    data_loader = DataLoader(dataset, batch_size, shuffle)
    return data_loader, dataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Determine model name based on configuration
if not CN.use_multi_head:
    model_name = "fnn_final_with_extended_inputs"
    load_model_name = "fnn_final_with_extended_inputs"
else:
    if CN.fnn_extend_inputs:
        model_name = "fnn_mh_extended_inputs"
        load_model_name = model_name
    else:
        model_name = "fnn_mh"
        load_model_name = model_name

# Initialize training tracking variables
new_model = False
losses = []
dev_losses = []
f1_scores = []

# Load existing model or create new one
if new_model:
    # Create new model with specified input size and dropout
    model = SimpleFNN(input_size = 6 + 4 * CN.fnn_extend_inputs, dropout=0.5).to(device)
else:
    # Load existing model and its training history
    model = torch.load(f'{CN.model_dir}/{load_model_name}/{load_model_name}.pth', weights_only=False)
    print(f"loading {load_model_name}")
    with open(f"{CN.model_dir}/{load_model_name}/{load_model_name}.mdata.pickle", 'rb') as fin:
        losses, dev_losses, f1_scores = pickle.load(fin)

#device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#Load data
if not CN.use_multi_head:
    inputs_for_fnn = "prediction_over_slices_stride1.pickle"
else:
    inputs_for_fnn = "prediction_over_slices_stride1_mh.pickle"

# Load and split data into train/dev/test sets
with open(f"{CN.data_dir}/{inputs_for_fnn}", 'rb') as fin:
    X_train, Y_train, pinfo_train, X_dev, Y_dev, pinfo_dev, X_test, Y_test, pinfo_test = pickle.load(fin)

# Extend input features with additional patient information if configured
if CN.fnn_extend_inputs:
    X, Y, P = extend_X(X_train, Y_train, pinfo_train, X_dev, Y_dev, \
                       pinfo_dev, X_test, Y_test, pinfo_test)
else:
    X = (X_train, X_dev, X_test)
    Y = (Y_train, Y_dev, Y_test)
    P = (pinfo_train, pinfo_dev, pinfo_test)

# Create DataLoaders for training, validation, and testing
batch_size = 1024
train_loader, train_dataset = create_dataloader(X[0], Y[0], shuffle=True, batch_size=batch_size)
dev_loader, dev_dataset = create_dataloader(X[1], Y[1], shuffle=False, batch_size=batch_size)
test_loader, test_dataset = create_dataloader(X[2], Y[2], shuffle=False, batch_size=batch_size)

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
os.makedirs(f"{CN.log_dir}/log_{timestamp}")
writer = SummaryWriter(log_dir=f"{CN.log_dir}/log_{timestamp}")
writer.add_text("Model Name", model_name)
loss_func = nn.CrossEntropyLoss()

# create directory if it doesn't exist
dir_name = f"{CN.model_dir}/{model_name}"
os.makedirs(dir_name, exist_ok=True)

trained_model, curr_losses, dev_curr_losses, curr_f1_score = train_fnn_model(model, model_name,
                                                                             train_dataset, train_loader,
                                                                             loss_func,
                                                                             dev_dataset=dev_dataset,
                                                                             dev_loader=dev_loader,
                                                                             writer=writer,
                                                                             num_epochs=1000,
                                                                             batch_size = batch_size)

# Update training history
losses.extend(curr_losses)
dev_losses.extend(dev_curr_losses)
f1_scores.extend(curr_f1_score)

# Save training logs and model
writer.flush()
writer.close()
with open(f"{CN.model_dir}/{model_name}/{model_name}.mdata.pickle", 'wb') as fout:
    pickle.dump((losses, dev_losses, f1_scores), fout)
torch.save(trained_model, f"{CN.model_dir}/{model_name}/{model_name}.pth")