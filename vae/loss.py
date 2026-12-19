# owner: path b (q6)

from helpers_4a import log_bernoulli, log_categorical
from vae.functions import kl


def elbo_loss(probs, target, mean, logvar, out='bernoulli', kl_fn=kl):
    # negative elbo. returns the loss (one number) and both terms per image
    # bernoulli probs have shape (batch, 1, 28, 28)
    # categorical probs have shape (batch, 1, 28, 28, 256), classes in the last dim

    # log p(x|z), summed over everything except the batch dim
    if out == 'bernoulli':
        log_px = log_bernoulli(target, probs, reduction='sum', dim=(1, 2, 3))
    else:
        log_px = log_categorical(target, probs, reduction='sum', dim=(1, 2, 3, 4))

    # the helpers return log probs so we flip the sign
    rec = -log_px
    kld = kl_fn(mean, logvar)

    # batch mean comes last
    loss = (rec + kld).mean()
    return loss, rec, kld
