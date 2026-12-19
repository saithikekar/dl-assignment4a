# owner: path a (q2)
# encoder, takes x with shape (batch, 1, 28, 28)
# returns mean and logvar, both with shape (batch, latent_dim)

import torch
from torch import nn


class Encoder(nn.Module):

    def __init__(self, latent_dim, hidden=400):
        super().__init__()

        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 2 * latent_dim)

    def forward(self, x):
        x = x.flatten(start_dim=1)

        h = torch.relu(self.fc1(x))

        output = self.fc2(h)

        mean, logvar = output.chunk(2, dim=1)

        return mean, logvar
