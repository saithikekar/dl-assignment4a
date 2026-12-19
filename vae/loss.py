# owner: path b (q6)
# the elbo loss, built on the log probability functions of the professor (helpers_4a.py)

from helpers_4a import log_bernoulli, log_categorical
from vae.functions import kl


def elbo_loss(probs, target, mean, logvar, out='bernoulli', kl_fn=kl):
    """
    negative elbo, averaged over the batch

    probs:   the decoder output
             bernoulli:   (batch, 1, 28, 28)       probability that a pixel is 1
             categorical: (batch, 1, 28, 28, 256)  probabilities of the 256 grey values
    target:  bernoulli:   (batch, 1, 28, 28)  values 0 or 1
             categorical: (batch, 1, 28, 28)  integers 0..255
    mean, logvar: (batch, latent_dim)  from the encoder

    returns loss (one number), rec (batch,), kld (batch,)
    """
    # log p(x|z) per image: sum over everything except the batch dimension
    if out == 'bernoulli':
        log_px = log_bernoulli(target, probs, reduction='sum', dim=(1, 2, 3))      # (batch,)
    else:
        log_px = log_categorical(target, probs, reduction='sum', dim=(1, 2, 3, 4))  # (batch,)

    # the helpers return log probabilities, the loss needs minus that
    rec = -log_px               # (batch,)  reconstruction term
    kld = kl_fn(mean, logvar)   # (batch,)  kl term

    # negative elbo per image, the batch mean is the very last step
    loss = (rec + kld).mean()
    return loss, rec, kld
