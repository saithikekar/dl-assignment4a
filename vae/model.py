# owner: path a (q5)
# the vae: encoder + sample + decoder
#   forward(x)          -> probs, mean, logvar   (used for training)
#   sample(n=16, z=None) -> images (n, 1, 28, 28), z comes from N(0, I) unless z is given

from torch import nn

from vae.functions import sample  # path b


class VAE(nn.Module):

    def __init__(self, latent_dim, hidden=400, out='bernoulli'):
        super().__init__()
        raise NotImplementedError('path a fills this in')

    def forward(self, x):
        raise NotImplementedError('path a fills this in')

    def sample(self, n=16, z=None):
        raise NotImplementedError('path a fills this in')
