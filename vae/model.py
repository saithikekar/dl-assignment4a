# owner: path a (q5)
# the vae, encoder + sample + decoder
# forward(x) returns probs, mean, logvar and is used for training
# sample(n, z) returns n images with shape (n, 1, 28, 28)
# z comes from a standard normal if no z is given

import torch
from torch import nn

from vae.encoder import Encoder
from vae.decoder import Decoder
from vae.functions import sample  # path b


class VAE(nn.Module):

    def __init__(self, latent_dim, hidden=400, out='bernoulli'):
        super().__init__()

        self.latent_dim = latent_dim

        self.encoder = Encoder(latent_dim, hidden)
        self.decoder = Decoder(latent_dim, hidden, out)

    def forward(self, x):
        mean, logvar = self.encoder(x)

        z = sample(mean, logvar)

        probs = self.decoder(z)

        return probs, mean, logvar

    def sample(self, n=16, z=None):
        if z is None:
            device = next(self.parameters()).device
            z = torch.randn(n, self.latent_dim, device=device)

        probs = self.decoder(z)

        return self.decoder.sample_pixels(probs)
