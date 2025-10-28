import numpy as np
import pydicom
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
from config import config as CN

# this is where my images are
# image_dir = f"{CN.data_dir}/subjects"

class UNet(nn.Module):
    def __init__(self, dropout=0, num_channels=CN.thickness, num_classes=6, ch_mul = 1):
        super(UNet, self).__init__()

        def conv2d_block(in_channels, out_channels, batchnorm=False):
            # Function to add 2 convolutional layers with the parameters passed to it
            # first layer
            if batchnorm:
                return nn.Sequential(
                    nn.Conv2d(in_channels = in_channels, out_channels = out_channels, kernel_size=(3,3)),
                    nn.BatchNorm2d(num_features=out_channels),
                    nn.ReLU(),
                    nn.Conv2d(in_channels = out_channels, out_channels = out_channels, kernel_size=(3,3)),
                    nn.BatchNorm2d(num_features=out_channels),
                    nn.ReLU()
                )
            else:
                return nn.Sequential(
                    nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(3, 3)),
                    nn.ReLU(),
                    nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=(3, 3)),
                    nn.ReLU()
                )

        #Block 1
        self.conv1 = conv2d_block(num_channels, 64 * ch_mul) # 64 x 252 x 252
        self.max1 = nn.MaxPool2d(kernel_size=2, stride=2) # 64 x 126 x 126
        self.dropout1 = nn.Dropout(dropout)

        #Block 2
        self.conv2 = conv2d_block(64 * ch_mul, 128 * ch_mul) # 128 x 122 x 122
        self.max2 = nn.MaxPool2d(kernel_size=2, stride=2) # 128 x 61 x 61
        self.dropout2 = nn.Dropout(dropout)

        #Block 3
        self.conv3 = conv2d_block(128 * ch_mul, 256 * ch_mul) # 256 x 57 x 57
        self.max3 = nn.MaxPool2d(kernel_size=2, stride=2) # 256 x 28 x 28
        self.dropout3 = nn.Dropout(dropout)

        #Block 4
        self.conv4 = conv2d_block(256 * ch_mul, 512 * ch_mul) # 512 x 24 x 24
        self.max4 = nn.MaxPool2d(kernel_size=2, stride=2) # 512 x 12 x 12
        self.dropout4 = nn.Dropout(dropout)

        #Block 5
        self.conv5 = conv2d_block(512 * ch_mul, 1024 * ch_mul) # 1024 x 8 x 8

        #Block 6 (decoder path)
        self.conv_transpose6 = nn.ConvTranspose2d(in_channels=1024 * ch_mul, out_channels=512 * ch_mul, kernel_size=3, stride=2) # 512 x 17 x 17
        self.dropout6 = nn.Dropout(dropout)
        self.conv6 = conv2d_block(1024 * ch_mul, 512 * ch_mul) # 512 x 13 x 13

        #Block 7
        self.conv_transpose7 = nn.ConvTranspose2d(in_channels=512 * ch_mul, out_channels=256 * ch_mul, kernel_size=3, stride=2) # 256 x 27 x 27
        self.dropout7 = nn.Dropout(dropout)
        self.conv7 = conv2d_block(512 * ch_mul, 256 * ch_mul) # 256 x 23 x 23

        #Block 8
        self.conv_transpose8 = nn.ConvTranspose2d(in_channels=256 * ch_mul, out_channels=128 * ch_mul, kernel_size=3, stride=2) # 128 x 47 x 47
        self.dropout8 = nn.Dropout(dropout)
        self.conv8 = conv2d_block(256 * ch_mul, 128 * ch_mul) # 128 x 43 x 43

        #Block 9
        self.conv_transpose9 = nn.ConvTranspose2d(in_channels=128 * ch_mul, out_channels=64 * ch_mul, kernel_size=3, stride=2) # 64 x 87 x 87
        self.dropout9 = nn.Dropout(dropout)
        self.conv9 = conv2d_block(128 * ch_mul, 64 * ch_mul) # 64 x 83 x 83

        #Last layers
        #self.conv10 = nn.Conv2d(in_channels=64 * ch_mul, out_channels=1, kernel_size=3) # 1 x 81 x 81
        self.conv10 = nn.Conv2d(in_channels=64 * ch_mul, out_channels=1, kernel_size=3) # 1 x 81 x 81
        # flatten
        self.flatten = nn.Flatten()

        # Fully Connected Layer (final classification)
        self.linear = nn.Linear(in_features=81*81, out_features=num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x1_cropped = x[:, :, 82:-83, 82:-83] # 64 x 87 x 87
        x = self.max1(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x2_cropped = x[:, :, 37:-38, 37:-38] # 128 x 47 x 47
        x = self.max2(x)
        x = self.dropout2(x)

        x = self.conv3(x)
        x3_cropped = x[:, :, 15:-15, 15:-15]  # 256 x 27 x 27
        x = self.max3(x)
        x = self.dropout3(x)

        x = self.conv4(x)
        x4_cropped = x[:, :, 3:-4, 3:-4]  # 512 x 17 x 17
        x = self.max4(x)
        x = self.dropout4(x)

        x = self.conv5(x)

        x = self.conv_transpose6(x)
        x = torch.cat([x,x4_cropped], 1) # 1024 x 17 x 17
        x = self.dropout6(x)
        x = self.conv6(x)

        x = self.conv_transpose7(x)
        x = torch.cat([x, x3_cropped], 1) # 512 x 27 x 27
        x = self.dropout7(x)
        x = self.conv7(x)

        x = self.conv_transpose8(x)
        x = torch.cat([x, x2_cropped], 1) # 256 x 47 x 47
        x = self.dropout8(x)
        x = self.conv8(x)

        x = self.conv_transpose9(x)
        x = torch.cat([x, x1_cropped], 1) # 128 x 87 x 87
        x = self.dropout9(x)
        x = self.conv9(x)

        x = self.conv10(x)

        x = self.flatten(x)

        x = self.linear(x)

        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    my_model = UNet(ch_mul=2).to(device)
    print (summary(my_model, input_size=(CN.thickness,256,256)))
