import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets
from torchvision import transforms
from torch.utils.data.sampler import SubsetRandomSampler
from config import CN
from torchsummary import summary
import torch.nn.functional as F

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#residual block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU())
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels))
        self.downsample = downsample
        self.relu = nn.ReLU()
        self.out_channels = out_channels

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=CN.num_classes):
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(CN.thickness,64, kernel_size=7, stride=2, padding=3), #64 x 128 x 128
            nn.BatchNorm2d(64), # 64 x 128 x 128
            nn.ReLU())
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1) #64 x 64 x 64

        self.layer0 = self._make_layer(block, 64, layers[0], stride=1) # 64 x 64 x 64
        self.layer1 = self._make_layer(block, 128, layers[1], stride=2) # 128 x 32 x 32
        self.layer2 = self._make_layer(block, 256, layers[2], stride=2) # 256 x 16 x 16
        self.layer3 = self._make_layer(block, 512, layers[3], stride=2) # 512 x 8 x 8
        self.avgpool = nn.AvgPool2d(7, stride=1) # 512 x 2 x 2
        ## new ones for 2.0
        if CN.use_resnet2:
            self.fc1 = nn.Linear(512 * 2 * 2, 512*2*2)
        ##
        if CN.use_binary_classification:
            self.fc = nn.Linear( 512 * 2 * 2, 1)
        else:
            self.fc = nn.Linear(512 * 2 * 2, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            print (f"came here {planes} with {stride}")
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride), #
                nn.BatchNorm2d(planes),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        # for resnet 2.0
        if CN.use_resnet2:
            x = F.relu(self.fc1(x))
        # end
        x = self.fc(x)

        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    my_model = ResNet(ResidualBlock, [3,4,63,3]).to(device)
    print(summary(my_model, input_size=(CN.thickness,256,256)))