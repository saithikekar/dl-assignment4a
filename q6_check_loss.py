# owner: path b (q6)
# checks the elbo loss and the training loop
# run from the top folder:  py q6_check_loss.py
# the output is also saved in results/logs/q6_checks.txt (used in the report)

import math
import os

import torch
import torch.nn.functional as F
from torch import nn

from vae.data import get_loaders, make_target
from vae.functions import sample
from vae.loss import elbo_loss
from vae.train import run_epoch

torch.manual_seed(0)

lines = []


def report(text):
    print(text)
    lines.append(text)


class TinyVAE(nn.Module):
    # small stand-in vae, only used here as long as vae/model.py is not filled in

    def __init__(self, latent_dim=20, hidden=400):
        super().__init__()
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent_dim))
        self.dec = nn.Sequential(nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, 784), nn.Sigmoid())

    def forward(self, x):
        mean, logvar = self.enc(x).chunk(2, dim=1)
        z = sample(mean, logvar)
        probs = self.dec(z).view(-1, 1, 28, 28)
        return probs, mean, logvar


def get_model():
    # use the real vae as soon as path a has pushed it
    try:
        from vae.model import VAE
        return VAE(latent_dim=20), 'the real vae from vae/model.py'
    except NotImplementedError:
        return TinyVAE(latent_dim=20), 'a small stand-in vae (vae/model.py is not filled in yet)'


batch, k = 16, 20
mean = torch.randn(batch, k)
logvar = torch.randn(batch, k)

# check 1: shapes. both terms keep the batch dimension, the loss is one number
probs = torch.rand(batch, 1, 28, 28) * 0.98 + 0.01
target = (torch.rand(batch, 1, 28, 28) > 0.5).float()
loss, rec, kld = elbo_loss(probs, target, mean, logvar)
assert loss.shape == () and rec.shape == (batch,) and kld.shape == (batch,)
assert torch.allclose(loss, (rec + kld).mean())
report(f'check 1 OK: rec has shape {tuple(rec.shape)}, kl has shape {tuple(kld.shape)}, loss is one number = mean of (rec + kl)')

# check 2: the bernoulli term is the binary cross-entropy summed over the pixels of each image
ref = F.binary_cross_entropy(probs, target, reduction='none').sum(dim=(1, 2, 3))
diff = (rec - ref).abs().max().item()
assert torch.allclose(rec, ref, atol=1e-2), diff
report(f'check 2 OK: bernoulli term equals summed binary cross-entropy (max difference {diff:.1e})')

# check 3: a case we can compute by hand
# all pixel probabilities 0.5 and a standard normal posterior, then loss = 784 * ln 2 and kl = 0
half = torch.full((batch, 1, 28, 28), 0.5)
zeros = torch.zeros(batch, k)
loss_h, rec_h, kld_h = elbo_loss(half, target, zeros, zeros)
want = 784 * math.log(2)
assert abs(loss_h.item() - want) < 1e-2 and kld_h.abs().max().item() == 0
report(f'check 3 OK: p = 0.5 everywhere gives loss {loss_h.item():.2f}, by hand 784 * ln 2 = {want:.2f} (so pixels are summed, not averaged)')

# check 4: the categorical version. uniform probabilities give 784 * ln 256 per image
uniform = torch.full((batch, 1, 28, 28, 256), 1 / 256)
grey = torch.randint(0, 256, (batch, 1, 28, 28))
loss_c, rec_c, kld_c = elbo_loss(uniform, grey, zeros, zeros, out='categorical')
want_c = 784 * math.log(256)
assert rec_c.shape == (batch,) and abs(loss_c.item() - want_c) < 1e-1
report(f'check 4 OK: categorical with uniform probabilities gives {loss_c.item():.2f}, by hand 784 * ln 256 = {want_c:.2f}')

# check 5: the data. one real batch has the shapes and values we agreed on
train_loader, val_loader = get_loaders(batch_size=64)
x, labels = next(iter(train_loader))
t = make_target(x)
assert x.shape == (64, 1, 28, 28) and 0 <= x.min() and x.max() <= 1
assert set(t.unique().tolist()) <= {0.0, 1.0}
n_train, n_val = len(train_loader.dataset), len(val_loader.dataset)
report(f'check 5 OK: {n_train} train and {n_val} validation images, x has shape {tuple(x.shape)} in [0, 1], the bernoulli target is 0 or 1')

# check 6: train on one fixed batch of 64 images for 200 steps, the loss must go down a lot
model, name = get_model()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
start = None
for step in range(200):
    out_probs, m, lv = model(t)
    loss, rec, kld = elbo_loss(out_probs, t, m, lv)
    if start is None:
        start = loss.item()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
end = loss.item()
assert end < 0.7 * start, (start, end)
report(f'check 6 OK: one batch, 200 steps with {name}: loss went from {start:.1f} to {end:.1f} (rec {rec.mean().item():.1f}, kl {kld.mean().item():.1f})')

# check 7: one validation pass with the training loop code, on a new untrained model
model, name = get_model()
val_loss, val_rec, val_kl = run_epoch(model, val_loader)
report(f'check 7 OK: untrained model on the validation set: loss {val_loss:.1f} per image (784 * ln 2 = {want:.1f} is what random guessing gives)')

os.makedirs('results/logs', exist_ok=True)
with open('results/logs/q6_checks.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')

print('all checks passed, saved to results/logs/q6_checks.txt')
