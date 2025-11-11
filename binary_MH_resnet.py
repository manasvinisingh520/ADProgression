"""
Defines a multi-head ResNet variant tailored for binary diagnosis while jointly
predicting patient metadata targets (age, sex, and parental genotype classes).
Provides the backbone, residual block, and a quick summary runner for ad-hoc
inspection during development.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import sys
import re
from torchvision import datasets
from torchvision import transforms
from torch.utils.data.sampler import SubsetRandomSampler
from config import CN
from torchsummary import summary

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Residual Block implementation for ResNet architecture
# This block helps in training deeper networks by allowing gradient flow through skip connections
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        # First convolutional layer with batch normalization and ReLU
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU())
        # Second convolutional layer with batch normalization
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels))
        # Downsample layer for matching dimensions when stride != 1
        self.downsample = downsample
        self.relu = nn.ReLU()
        self.out_channels = out_channels

    def forward(self, x):
        residual = x  # Store input for skip connection
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)  # Transform residual if needed
        out += residual  # Add skip connection
        out = self.relu(out)
        return out

# Multi-head ResNet implementation for medical image analysis
# This model performs multiple classification tasks simultaneously:
# - Binary classification (main task)
# - Age prediction (regression)
# - Sex prediction (binary)
# - Dad gene classification (3 classes)
# - Mom gene classification (3 classes)
class binary_ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=2):
        super(binary_ResNet, self).__init__()
        self.inplanes = 64
        # Initial convolutional layer
        self.conv1 = nn.Sequential(
            nn.Conv2d(8,64, kernel_size=7, stride=2, padding=3), #64 x 128 x 128
            nn.BatchNorm2d(64), # 64 x 128 x 128
            nn.ReLU())
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1) #64 x 64 x 64
        # ResNet layers with increasing channel dimensions
        self.layer0 = self._make_layer(block, 64, layers[0], stride=1) # 64 x 64 x 64
        self.layer1 = self._make_layer(block, 128, layers[1], stride=2) # 128 x 32 x 32
        self.layer2 = self._make_layer(block, 256, layers[2], stride=2) # 256 x 16 x 16
        self.layer3 = self._make_layer(block, 512, layers[3], stride=2) # 512 x 8 x 8
        
        # Global average pooling to reduce spatial dimensions
        self.avgpool = nn.AvgPool2d(7, stride=1) # 512 x 2 x 2
        
        # Dropout for regularization
        self.dropout = nn.Dropout(p=0.5)
        
        # Feature embedding and classification heads
        self.embed = nn.Linear(2048, 2048)  # Feature embedding
        self.fc = nn.Linear(2048, num_classes)  # Main classification head
        self.fc_age = nn.Linear(2048, 1)  # Age prediction head
        self.fc_sex = nn.Linear(2048, 1)  # Sex prediction head
        self.fc_dad_gene = nn.Linear(2048, 3)  # Dad gene classification head
        self.fc_mom_gene = nn.Linear(2048, 3)  # Mom gene classification head

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        # Create downsample layer if stride != 1 or channel dimensions don't match
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes),
            )
        layers = []
        # Add first block with potential downsample
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        # Add remaining blocks
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        # Feature extraction through ResNet backbone
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # Global pooling and feature embedding
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.dropout(x)
        z = self.embed(x)
        
        # Multi-task predictions
        group = self.fc(z)  # Main classification
        age = self.fc_age(z)  # Age prediction
        sex = self.fc_sex(z)  # Sex prediction
        dad_gene = self.fc_dad_gene(z)  # Dad gene classification
        mom_gene = self.fc_mom_gene(z)  # Mom gene classification
        
        return z, (group, age, sex, dad_gene, mom_gene)

if __name__ == "__main__":
    # Initialize model and print summary
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    my_model = binary_ResNet(ResidualBlock, [3,4,23,3]).to(device)
    print(summary(my_model, input_size=(CN.thickness,256,256)))