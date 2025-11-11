import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import sys
import re
from torchsummary import summary

# Set environment variable to disable oneDNN custom operations
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Import your custom utilities and config
from config import CN  # Ensure this is correctly implemented
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from model_utils import eval_model, train_model
from utils import compute_class_weight

from CNN_model import SimpleCNN
from unet_model import UNet
#from monai.networks.nets import resnet
from resnet import ResNet, ResidualBlock
from torchvision.models.video import r3d_18

random.seed(CN.SEED)
np.random.seed(CN.SEED)
torch.manual_seed(CN.SEED)
torch.cuda.manual_seed_all(CN.SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
     # Your main code goes here
    new_model = True
    unet = False
    simple_cnn = False
    resnet = False
    load_model_name = 'unet_weighted_duplicate'
    #model_name = 'unet_model_2x_class_weight'
    #model_name = "cnn_model"
    model_name = "resnet_weighted_duplicate"
    model_name = "r3d_18" # FIXME don't define unet, simple_cnn, resnet, just define model_name
    if model_name == "r3d_18":
        model = r3d_18(weights=None)
        model.stem[0] = nn.Conv3d(
            in_channels=8, out_channels=64,
            kernel_size=(3, 7, 7),
            stride=(1, 2, 2),
            padding=(1, 3, 3),
            bias=False)
        model.fc = nn.Linear(model.fc.in_features, CN.num_classes)

    # device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # create directory if it doesn't exists
    dir_name = f"{CN.model_dir}/{model_name}"
    os.makedirs(dir_name, exist_ok=True)

# Define model, loss function, and optimizer
    num_classes = CN.num_classes  # Updated to 6 classes
    losses = []
    dev_losses = []
    f1_scores = []

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(f"{CN.log_dir}/log_{timestamp}")
    writer = SummaryWriter(log_dir=f"{CN.log_dir}/log_{timestamp}")
    writer.add_text("Model Name", model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # CrossEntropyLoss is appropriate for multiclass classification
    #weights = compute_class_weight().to(device)
    #loss_func = nn.CrossEntropyLoss(weight = weights)
    if CN.use_binary_classification:
        print (f"Using binary classification loss")
        loss_func = nn.BCEWithLogitsLoss()
    elif CN.use_class_weighted:
        print (f"Using class weighted loss")
        loss_func = nn.CrossEntropyLoss(weight=compute_class_weight().to(device))
    else:
        print (f"Using normal loss")
        loss_func = nn.CrossEntropyLoss()

    with open(f"{CN.data_dir}/train_test_dev_patients.pickle", 'rb') as fin:
        patient_ids_train, patient_ids_dev, patient_ids_test, patient_dict = pickle.load(fin)

    if CN.use_binary_classification:
        with open(f"{CN.data_dir}/binary_data_cn_ad", 'rb') as fin:
            patient_ids_train, patient_ids_dev, patient_ids_test = pickle.load(fin)

    print (f"Using {len(patient_ids_train)} for training")
    #take first five and run model
    patient_ids = patient_ids_train
    print(len(patient_ids))
    writer.add_text("Number of patients", str(len(patient_ids)))
    writer.add_text("Batch_size",str(CN.batch_size))
    writer.add_text("binary classification", str(CN.use_binary_classification))

    if new_model:
        if simple_cnn:
            model = SimpleCNN(num_channels=CN.thickness, num_classes=num_classes).to(device)
        if unet:
            model = UNet(dropout=0.3,num_channels=CN.thickness, num_classes=num_classes, ch_mul=2).to(device)
        if resnet:
            #model = ResNet(ResidualBlock, [3,4,23,3]).to(device)
            # resnet 2.0
            model = ResNet(ResidualBlock, [3,4,23,3]).to(device)
    else:
        model = torch.load(f'{CN.model_dir}/{load_model_name}/{load_model_name}.250.pth', weights_only=False)
        print(f"loading {load_model_name}")
        """with open(f"{CN.model_dir}/{load_model_name}/{load_model_name}.250.mdata.pickle", 'rb') as fin:
            losses, dev_losses, f1_scores = pickle.load(fin)
            print (f"number of items in losses are {len(losses)}")"""

    # move model to device
    model = model.to(device)
    print(f"model = {model}")

    trained_model, curr_losses, dev_curr_losses, curr_f1_score = train_model(model, model_name,
                                                        patient_ids,
                                                        patient_dict,
                                                        loss_func,
                                                        patient_ids_dev = patient_ids_dev,
                                                        writer = writer,
                                                        num_epochs=500)
    losses.extend(curr_losses)
    dev_losses.extend(dev_curr_losses)
    f1_scores.extend(curr_f1_score)

    # Evaluate to get f1 score on train set
    train_loss, train_f1, true_pos, true_neg, false_pos, false_neg = eval_model(model, loss_func, patient_ids_dev, patient_dict)
    info = f"train: loss = {train_loss}, f1 = {train_f1}, tp = {true_pos}, tn = {true_neg}, fp = {false_pos}, fn = {false_neg}"
    print (info)
    writer.add_text("train eval metric", info)

    writer.flush()
    writer.close()
    print(f"number of items in losses are {len(losses)}")
    with open(f"{CN.model_dir}/{model_name}/{model_name}.mdata.pickle", 'wb') as fout:
        pickle.dump((losses, dev_losses, f1_scores),fout)
    torch.save(trained_model,f"{CN.model_dir}/{model_name}/{model_name}.pth")
