# owner: path a (q2)
# encoder: x (batch, 1, 28, 28) -> mean (batch, latent_dim), logvar (batch, latent_dim)

from torch import nn


class Encoder(nn.Module):

    def __init__(self, latent_dim, hidden=400):
        super().__init__()
        raise NotImplementedError('path a fills this in')

    def forward(self, x):
        raise NotImplementedError('path a fills this in')
