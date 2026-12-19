# owner: path c (q9)
# a gaussian prior with its own mean and full covariance
#   kl(mean, logvar) -> (batch,)  kl from N(mean, diag(exp(logvar))) to this prior
#   sample(n)        -> z (n, latent_dim)


class GaussianPrior:

    def __init__(self, mu, cov):
        raise NotImplementedError('path c fills this in')

    def kl(self, mean, logvar):
        raise NotImplementedError('path c fills this in')

    def sample(self, n):
        raise NotImplementedError('path c fills this in')
