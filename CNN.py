#convolutional neural network


class Net(nn.Module):
    def __init__(self, n_layers=3, channels=16, kernel_size=3,
                 dropout=0.3, n_mels=64, n_classes=2):
        super().__init__()
        layers = []

        for layer_num in range(n_layers):

            if layer_num == 0:
                in_channels = n_mels
