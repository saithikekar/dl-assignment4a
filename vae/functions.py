# owner: path b (q4)
# the two helper functions the vae needs: sample and kl

import torch


def sample(mean, logvar):
    """
    draw z from N(mean, exp(logvar)) with the reparametrization trick

    mean, logvar: (batch, latent_dim)
    returns z:    (batch, latent_dim)
    """
    # noise from a standard normal, same shape as mean
    eps = torch.randn_like(mean)

    # logvar is log(sigma^2), so sigma = exp(0.5 * logvar)
    std = torch.exp(0.5 * logvar)

    # z is now a normal function of mean and logvar, so gradients can flow
    return mean + std * eps


def kl(mean, logvar):
    """
    kl divergence from N(mean, exp(logvar)) to the standard normal N(0, I)

    mean, logvar: (batch, latent_dim)
    returns:      (batch,)  one kl value per image
    """
    # closed form, summed over the latent dimensions (not over the batch)
    return 0.5 * torch.sum(logvar.exp() + mean ** 2 - 1 - logvar, dim=1)
