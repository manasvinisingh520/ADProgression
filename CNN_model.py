# =======================================
# Complete PyTorch Script (Single Code Cell)
# =======================================
"""
A simple CNN model for 256x256 images with 8 channels
and 6 output classes (multiclass classification).

The model is used in train.py.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pickle
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from torchsummary import summary

# =======================================
# 2. CNN Model
# =======================================
class SimpleCNN(nn.Module):
    def __init__(self, num_channels=8, num_classes=6):
        """
        A simple CNN for 256x256 images with 8 channels
        and 6 output classes (multiclass classification).
        """
        super(SimpleCNN, self).__init__()

        ## list of all layers
        self.nlayers = []

        # Convolutional Block 1
        self.conv1 = nn.Conv2d(in_channels=num_channels, out_channels=32, kernel_size=3, padding=1)
        self.nlayers.append(self.conv1)
        self.norm1 = nn.BatchNorm2d(32)
        self.nlayers.append(self.norm1)
        self.act1 = nn.ReLU()
        self.nlayers.append(self.act1)
        self.max1 = nn.MaxPool2d(kernel_size=2, stride=2)# Output: 32 x 128 x128
        self.nlayers.append(self.max1)


        # Convolutional Block 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.nlayers.append(self.conv2)
        self.norm2 = nn.BatchNorm2d(64)
        self.nlayers.append(self.norm2)
        self.act2 = nn.ReLU()
        self.nlayers.append(self.act2)
        self.max2 = nn.MaxPool2d(kernel_size=2, stride=2)# Output: 64 x 64 x 64
        self.nlayers.append(self.max2)

        # Convolutional Block 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.nlayers.append(self.conv3)
        self.norm3 = nn.BatchNorm2d(128)
        self.nlayers.append(self.norm3)
        self.act3 = nn.ReLU()
        self.nlayers.append(self.act3)
        self.max3 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 128 x 32 x 32
        self.nlayers.append(self.max3)

        # Convolutional Block 4
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.nlayers.append(self.conv4)
        self.norm4 = nn.BatchNorm2d(256)
        self.nlayers.append(self.norm4)
        self.act4 = nn.ReLU()
        self.nlayers.append(self.act4)
        self.max4 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 256 x 16 x 16
        self.nlayers.append(self.max4)

        # Convolutional Block 5
        self.conv5 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1)
        self.nlayers.append(self.conv5)
        self.norm5 = nn.BatchNorm2d(512)
        self.nlayers.append(self.norm5)
        self.act5 = nn.ReLU()
        self.nlayers.append(self.act5)
        self.max5 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 512 x 8 x 8
        self.nlayers.append(self.max5)

        # Convolutional Block 6
        self.conv6 = nn.Conv2d(in_channels=512, out_channels=1024, kernel_size=3, padding=1)
        self.nlayers.append(self.conv6)
        self.norm6 = nn.BatchNorm2d(1024)
        self.nlayers.append(self.norm6)
        self.act6 = nn.ReLU()
        self.nlayers.append(self.act6)
        self.max6 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 1024 x 4 x 4
        self.nlayers.append(self.max6)

        # Convolutional Block 7
        self.conv7 = nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=3, padding=1)
        self.nlayers.append(self.conv7)
        self.norm7 = nn.BatchNorm2d(512)
        self.nlayers.append(self.norm7)
        self.act7 = nn.ReLU()
        self.nlayers.append(self.act7)
        self.max7 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 512 x 2 x 2
        self.nlayers.append(self.max7)

        # Convolutional Block 8
        self.conv8 = nn.Conv2d(in_channels=512, out_channels=256, kernel_size=3, padding=1)
        self.nlayers.append(self.conv8)
        self.norm8 = nn.BatchNorm2d(256)
        self.nlayers.append(self.norm8)
        self.act8 = nn.ReLU()
        self.nlayers.append(self.act8)
        self.max8 = nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 256 x 1 x 1
        self.nlayers.append(self.max8)

        self.flatten = torch.nn.Flatten(start_dim=1, end_dim=-1)
        self.nlayers.append(self.flatten)

        #self.dropout = nn.Dropout(0.1)
        #self.nlayers.append(self.dropout)

        # Fully Connected Layer (final classification)
        self.linear = nn.Linear(256, num_classes)
        self.nlayers.append(self.linear)

        # Apply softmax
        #self.softmax = nn.Softmax(dim=-1)
        #self.nlayers.append(self.softmax)


    def forward(self, x):
        for i in range(len(self.nlayers)):
            x = self.nlayers[i](x)
        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    my_model = SimpleCNN().to(device)
    print (summary(my_model, input_size=(8,256,256)))