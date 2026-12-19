# owner: path a (q1)
# decoder, takes z and returns pixel probabilities. no sampling in forward
# bernoulli: sigmoid, output shape (batch, 1, 28, 28)
# categorical: softmax over the last dim, output shape (batch, 1, 28, 28, 256)
# the classes have to be in the last dim, log_categorical in helpers_4a.py needs that

import torch
from torch import nn


class Decoder(nn.Module):

    def __init__(self, latent_dim, hidden=400, out='bernoulli'):
        super().__init__()

        self.out = out
        self.fc1 = nn.Linear(latent_dim, hidden)

        if out == 'bernoulli':
            self.fc2 = nn.Linear(hidden, 784)

        elif out == 'categorical':
            self.fc2 = nn.Linear(hidden, 784 * 256)

        else:
            raise ValueError("Invalid output distribution")

    def forward(self, z):
        h = torch.relu(self.fc1(z))
        logits = self.fc2(h)

        if self.out == 'bernoulli':
            probs = torch.sigmoid(logits)
            return probs.reshape(-1, 1, 28, 28)

        else:
            logits = logits.reshape(-1, 1, 28, 28, 256)
            return torch.softmax(logits, dim=-1)

    def sample_pixels(self, probs):
        # draws an image from the output distribution, values from 0 to 1, shape (batch, 1, 28, 28)
        if self.out == 'bernoulli':
            return torch.bernoulli(probs)

        else:
            distribution = torch.distributions.Categorical(
                probs=probs
            )
            return distribution.sample().float() / 255.0
        
