# owner: path a (q1)
# decoder: z (batch, latent_dim) -> pixel probabilities, no sampling in forward
#   out='bernoulli'   -> sigmoid, shape (batch, 1, 28, 28)
#   out='categorical' -> softmax over the last dimension, shape (batch, 1, 28, 28, 256)
#                        (log_categorical in helpers_4a.py needs the 256 classes in the last dimension)

from torch import nn


class Decoder(nn.Module):

    def __init__(self, latent_dim, hidden=400, out='bernoulli'):
        super().__init__()
        raise NotImplementedError('path a fills this in')

    def forward(self, z):
        raise NotImplementedError('path a fills this in')

    def sample_pixels(self, probs):
        # draws an image from the output distribution
        # returns values from 0 to 1, shape (batch, 1, 28, 28)
        raise NotImplementedError('path a fills this in')
