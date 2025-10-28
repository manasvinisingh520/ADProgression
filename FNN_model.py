import torch
import torch.nn as nn
from config import CN
from torchsummary import summary


class SimpleFNN(nn.Module):
    def __init__(self, input_size=6, hidden_size=32, output_size=CN.num_classes, dropout = 0):
        super(SimpleFNN, self).__init__()
        self.dropout = dropout
        #first layer
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.ReLU1 = nn.ReLU()
        if self.dropout != 0:
            self.dropout1 = nn.Dropout(self.dropout)
        #second layer
        self.linear2 = nn.Linear(hidden_size, hidden_size*2)
        self.ReLU2 = nn.ReLU()
        if self.dropout != 0:
            self.dropout2 = nn.Dropout(self.dropout)
        #third layer
        self.linear3 = nn.Linear(hidden_size*2, hidden_size*4)
        self.ReLU3 = nn.ReLU()
        if self.dropout != 0:
            self.dropout3 = nn.Dropout(self.dropout)
        #fourth layer
        self.linear4 = nn.Linear(hidden_size*4, hidden_size*4)
        self.ReLU4 = nn.ReLU()
        if self.dropout != 0:
            self.dropout4 = nn.Dropout(self.dropout)
        #fifth layer
        self.linear5 = nn.Linear(hidden_size*4, hidden_size*2)
        self.ReLU5 = nn.ReLU()
        if self.dropout != 0:
            self.dropout5 = nn.Dropout(self.dropout)
        #sixth layer
        self.linear6 = nn.Linear(hidden_size*2, hidden_size*2)
        self.ReLU6 = nn.ReLU()
        #seventh layer
        self.linear7 = nn.Linear(hidden_size*2, hidden_size)
        self.ReLU7 = nn.ReLU()
        #last layer
        self.linear8 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.linear1(x)
        x1 = x
        x = self.ReLU1(x)
        if self.dropout:
            x = self.dropout1(x)
        x = self.linear2(x)
        x = self.ReLU2(x)
        if self.dropout:
            x = self.dropout2(x)
        x = self.linear3(x)
        x = self.ReLU3(x)
        if self.dropout:
            x = self.dropout3(x)
        if self.dropout:
            x = self.dropout3(x)
        x = self.linear4(x)
        x = self.ReLU4(x)
        if self.dropout:
            x = self.dropout4(x)
        x = self.linear5(x)
        x = self.ReLU5(x)
        if self.dropout:
            x = self.dropout5(x)
        x = self.linear6(x)
        x = self.ReLU6(x)
        x = self.linear7(x)
        x = self.ReLU7(x)
        x = self.linear8(x)
        return x, x1

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    my_model = SimpleFNN().to(device)
    print(summary(my_model, input_size=(256,6)))