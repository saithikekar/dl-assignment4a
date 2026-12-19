# owner: path c (q9)
# gaussian prior with its own mean and full covariance
# kl(mean, logvar) returns the kl from the encoder gaussian to this prior, one value per image
# sample(n) returns n latent vectors


class GaussianPrior:

    def __init__(self, mu, cov):
        raise NotImplementedError('path c fills this in')

    def kl(self, mean, logvar):
        raise NotImplementedError('path c fills this in')

    def sample(self, n):
        raise NotImplementedError('path c fills this in')
