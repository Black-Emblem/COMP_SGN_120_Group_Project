#convolutional neural network

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path


from data_preperation import get_loaders


Path = Path(r"C:\Users\hasan\Desktop\Intro to audio project\Datasets of other students new\Datasets_v1\a.b.c")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_1 = nn.Conv1d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.pool =  nn.MaxPool1d(kernel_size=2)

        self.conv_2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=2, stride=1, padding=0)

        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(64, 2)


    def forward(self, x):
        #the shape of the input x is (batch, 1, 64, 563) and
        #we drop the 1 to pass x to the CNN
        x = x.squeeze(1)

        #block 1
        x = self.conv_1(x)
        x = F.relu(x)
        x = self.pool(x)
        #block 2
        x = self.conv_2(x)
        x = F.relu(x)
        x = self.pool(x)
        #output
        # avg over time: one value per channel -> (batch, 64) for the Linear layer
        x = torch.mean(x, dim=2)
        x = self.dropout(x)
        y = self.classifier(x)

        return y


model = Net()

model.to(device)    #move the network to GPU

###           optimizer and loss          ###

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()


###             training loop             ###

n_epochs = 100   #epoches
train_loader, val_loader, test_loader, mean, std = get_loaders(Path)

for epoch in range(n_epochs):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()


    ###   evaluation mode   ###
    model.eval()
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            val_loss += criterion(outputs, targets).item() * len(targets)

            ## not done yet................


    if epoch % 10 == 0:
        print(f"{epoch}: loss {loss.item()}")













