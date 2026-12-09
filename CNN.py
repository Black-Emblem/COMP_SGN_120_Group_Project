"""
convolutional neural network
car = 0
truck = 1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt

from data_preperation import get_loaders

from sklearn.metrics import classification_report


data_path = Path(r"C:\Users\hasan\Desktop\Intro to audio project\Datasets of other students new\Datasets_v1\a.b.c")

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


def train_one_epoch(model, train_loader, optimizer, criterion):
    """
    Trains the model for one epoch.

    :param model: nn.Module, the CNN to train
    :param train_loader: DataLoader yielding (X, Y) batches
    :param optimizer: torch.optim.Optimizer, updates the model weights
    :param criterion: loss function, e.g. nn.CrossEntropyLoss
    :return: float, average training loss per clip over the epoch
    """
    model.train()
    total_training_loss, n_samples = 0, 0

    for inputs, targets in train_loader:
        #move inputs & targets to GPU
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()                  #set gradients to zero
        outputs = model(inputs)
        loss = criterion(outputs, targets)     #calculate loss
        loss.backward()                        #backpropagation

        batch_size = inputs.size(0)            #element count in batch
        total_training_loss += loss.item() * batch_size
        n_samples += batch_size

        optimizer.step()                        #update the weights

    training_loss = total_training_loss / n_samples
    return training_loss


def evaluate(model, loader, criterion):
    """
    Evaluates the model on a dataset.

    :param model: nn.Module, the trained CNN
    :param loader: DataLoader yielding (X, Y) batches (validation or test)
    :param criterion: loss function, e.g. nn.CrossEntropyLoss
    :return: tuple (evaluation_loss, all_preds, all_targets):
       - evaluation_loss: float, average loss per clip
       - all_preds: list of predicted class indices, one per clip (0 = Car, 1 = Truck)
       - all_targets: list of true class indices, one per clip
    """
    model.eval()
    total_loss, n_samples = 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in loader:  #inputs shape(batch_num, 1, 64, 563)
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)     #shape (batch_number, 2)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            n_samples += inputs.size(0)

            #we take the idx of largest output of Linear layer outputs (has 2 outputs [a, b])
            #we move them to cpu because, np and sklearn works on cpu
            all_preds.append(outputs.argmax(1).cpu())
            all_targets.append(targets.cpu())

    #concatenate the tensors of each batch to one and make a list of them
    all_preds = torch.cat(all_preds, dim=0).tolist()
    all_targets = torch.cat(all_targets, dim=0).tolist()

    evaluation_loss = total_loss / n_samples
    return  evaluation_loss, all_preds, all_targets


def plot_loss_figures(train_loss, val_loss, epoches, name_of_second_loss ="Validation loss"):
    """
    Plots the training loss and a second loss (validation by default) against epochs.

    :param train_loss: list of float, training loss per recorded epoch
    :param val_loss: list of float, second loss per recorded epoch
    :param epoches: list of int, epoch numbers for the x axis (same length as the losses)
    :param name_of_second_loss: str, legend label of the second curve
    :return: None, shows the figure
   """

    plt.plot(epoches,train_loss, label="Training loss")
    plt.plot(epoches, val_loss, label=name_of_second_loss)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.show()


def main():

    model = Net()
    model.to(device)  # move the network to GPU

    ###           optimizer and loss          ###
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    #here we are doing class weighting, because we have 4 cars for 1 truck
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 4.0]).to(device))

    ###             training loop             ###
    n_epochs = 70  # epochs
    train_loader, val_loader, test_loader, mean, std = get_loaders(data_path)


    training_losses = []
    val_losses = []
    epoches = []

    for epoch in range(n_epochs):

        ###   evaluation mode   ###
        training_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, _, _ = evaluate(model, val_loader, criterion)

        #print the losses every 10 epochs
        if epoch % 10 == 0:
            print(f"Epoch: {epoch} | Training Loss: {training_loss:.5f} | Validation loss: {val_loss:.5f}")

            training_losses.append(training_loss)
            val_losses.append(val_loss)
            epoches.append(epoch)

    _, predictions, targets = evaluate(model, test_loader, criterion)

    plot_loss_figures(training_losses, val_losses, epoches, "Validation loss")

    classification_report_classes = classification_report(targets, predictions, target_names=["Car", "Truck"])
    print(classification_report_classes)

if __name__ == "__main__":
    main()








