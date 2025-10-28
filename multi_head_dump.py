import torch
import torch.nn as nn
import torch.optim as optim
from torchsummary import summary
import pickle
import os
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from torch.utils.data import TensorDataset, DataLoader
from utils import tick, generate_f1_score
import numpy as np
from model_utils import train_fnn_model, eval_fnn_model
from FNN_model import SimpleFNN
from config import CN

CN.batch_size = 256

# load data and create data loader
def create_dataloader(X: np.array, Y: np.array, shuffle=True):
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.long)
    dataset = TensorDataset(X, Y)
    data_loader = DataLoader(dataset, CN.batch_size, shuffle)
    return data_loader, dataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
#model = SimpleFNN().to(device)
#print (summary(model, input_size=(6,)))

#Training the model
model_name = "resnet101_multi_head_all_features_new_losses"
model = torch.load(f'{CN.model_dir}/{model_name}/{model_name}.pth', weights_only=False)
print(f"loading {model_name}")

# Load data
with open(f"{CN.data_dir}/prediction_over_slices_stride1.pickle", 'rb') as fin:
    X_train, Y_train, pinfo_train, X_dev, Y_dev, pinfo_dev, X_test, Y_test, pinfo_test = pickle.load(fin)

# Create DataLoaders
dev_loader, dev_dataset = create_dataloader(X_dev, Y_dev, shuffle=False)
test_loader, test_dataset = create_dataloader(X_test, Y_test, shuffle=False)

def get_z(model, dataset, loader, pinfo):
    steps = (len(dataset) + CN.batch_size - 1) // CN.batch_size
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_all = []
    p_all = []
    total_pinfo_size = pinfo.shape[0]
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(loader):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            z, _ = model(inputs)
            if ((batch_idx + 1) * CN.batch_size) > total_pinfo_size:
                p = pinfo[batch_idx * CN.batch_size:]
            else:
                p = pinfo[batch_idx*CN.batch_size:(batch_idx+1)*CN.batch_size]
            z = z.cpu()
            z = z.numpy()
            z_all.extend(z)
            p_all.extend(p)

    return z_all, p_all

# Extract features
z_dev_all, p_dev_all = get_z(model, dev_dataset, dev_loader, pinfo_dev)
z_test_all, p_test_all = get_z(model, test_dataset, test_loader, pinfo_test)

# Save extracted features
with open(f"{CN.data_dir}/z_multi_head.pickle", 'wb') as fout:
    pickle.dump((z_dev_all, p_dev_all, z_test_all, p_test_all), fout)
