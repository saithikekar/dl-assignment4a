# owner: path a (q1)
# decoder, takes z and returns pixel probabilities. no sampling in forward
# bernoulli: sigmoid, output shape (batch, 1, 28, 28)
# categorical: softmax over the last dim, output shape (batch, 1, 28, 28, 256)
# the classes have to be in the last dim, log_categorical in helpers_4a.py needs that

from torch import nn


class Decoder(nn.Module):

    def __init__(self, latent_dim, hidden=400, out='bernoulli'):
        super().__init__()
        raise NotImplementedError('path a fills this in')

    def forward(self, z):
        raise NotImplementedError('path a fills this in')

    def sample_pixels(self, probs):
        # draws an image from the output distribution, values from 0 to 1, shape (batch, 1, 28, 28)
        raise NotImplementedError('path a fills this in')
