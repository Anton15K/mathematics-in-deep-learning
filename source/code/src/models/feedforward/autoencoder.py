import torch

class Autoencoder(torch.nn.Module):
    def __init__(
            self,
            channels,
            activation=torch.nn.ReLU):
        super().__init__()
        ## YOUR CODE HERE
        def build_layers(widths):
            layers = []
            for index, (in_features, out_features) in enumerate(zip(widths, widths[1:])):
                layers.append(torch.nn.Linear(in_features, out_features))
                if index < len(widths) - 2:
                    layers.append(activation())
            return torch.nn.Sequential(*layers)

        self.encoder = build_layers(channels)
        self.decoder = build_layers(channels[::-1])

    def __forward_kernel(self, signal):
        input_shape = signal.shape
        ## YOUR CODE HERE
        flattened = signal.reshape(signal.shape[0], -1)
        return self.decoder(self.encoder(flattened)).reshape(input_shape)

    def forward(self, batch):
        ## YOUR CODE HERE
        reconstruction = self.__forward_kernel(batch['data']['image'])
        batch['signals'] = {'reconstruction': reconstruction}
        return batch
