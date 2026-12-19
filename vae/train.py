# owner: path b (q6)
# the training loop

import csv
import os

import torch

from vae.data import make_target
from vae.functions import kl
from vae.loss import elbo_loss

KEYS = ['train_loss', 'train_rec', 'train_kl', 'val_loss', 'val_rec', 'val_kl']


def run_epoch(model, loader, out='bernoulli', kl_fn=kl, optimizer=None):
    """
    one pass over the data
    with an optimizer it trains, without one it only measures (validation)

    returns the mean per image of: loss, reconstruction term, kl term
    """
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device

    sum_rec, sum_kl, n = 0.0, 0.0, 0

    # no gradients needed for validation
    with torch.set_grad_enabled(training):
        for x, _ in loader:
            x = x.to(device)
            target = make_target(x, out)

            # the bernoulli model gets the binarized image as input, the categorical one the grey image
            inp = target if out == 'bernoulli' else x

            probs, mean, logvar = model(inp)
            loss, rec, kld = elbo_loss(probs, target, mean, logvar, out=out, kl_fn=kl_fn)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # add up per image, so a smaller last batch is counted correctly
            sum_rec += rec.sum().item()
            sum_kl += kld.sum().item()
            n += x.shape[0]

    return (sum_rec + sum_kl) / n, sum_rec / n, sum_kl / n


def train(model, train_loader, val_loader, epochs=30, lr=1e-3, kl_fn=kl, log_path=None, out='bernoulli'):
    """
    trains the vae with adam and returns the history:
    a dict of lists (one value per epoch) with the keys
    train_loss, train_rec, train_kl, val_loss, val_rec, val_kl
    all values are in nats per image
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {key: [] for key in KEYS}

    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, out, kl_fn, optimizer)
        va = run_epoch(model, val_loader, out, kl_fn)

        for key, value in zip(KEYS, tr + va):
            history[key].append(value)

        print(f'epoch {epoch:2d}/{epochs}  '
              f'train {tr[0]:8.2f} (rec {tr[1]:8.2f}, kl {tr[2]:6.2f})  '
              f'val {va[0]:8.2f} (rec {va[1]:8.2f}, kl {va[2]:6.2f})')

    if log_path is not None:
        save_history(history, log_path)

    return history


def save_history(history, log_path):
    # one row per epoch, so the numbers in the report can be looked up later
    folder = os.path.dirname(log_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch'] + KEYS)
        for i in range(len(history['train_loss'])):
            writer.writerow([i + 1] + [round(history[key][i], 4) for key in KEYS])
