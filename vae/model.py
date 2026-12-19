# owner: path a (q5)
# the vae, encoder + sample + decoder
# forward(x) returns probs, mean, logvar and is used for training
# sample(n, z) returns n images with shape (n, 1, 28, 28)
# z comes from a standard normal if no z is given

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
