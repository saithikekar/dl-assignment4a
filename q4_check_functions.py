# owner: path b (q4)
# checks that sample and kl do what they should
# run from the top folder:  py q4_check_functions.py
# the output is also saved in results/logs/q4_checks.txt (used in the report)

import os

import torch
from torch.distributions import Normal, kl_divergence

from vae.functions import sample, kl

torch.manual_seed(0)

lines = []


def report(text):
    print(text)
    lines.append(text)


batch, k = 16, 20

# some random encoder outputs to test with
mean = torch.randn(batch, k)
logvar = torch.randn(batch, k)

# shapes
z = sample(mean, logvar)
d = kl(mean, logvar)
assert z.shape == (batch, k), z.shape
assert d.shape == (batch,), d.shape
report(f'shapes: sample gives {tuple(z.shape)}, kl gives {tuple(d.shape)}')

# check 1: kl is 0 when the distribution already is the standard normal
zero = kl(torch.zeros(batch, k), torch.zeros(batch, k))
assert torch.allclose(zero, torch.zeros(batch))
report(f'check 1 OK: kl is 0 for mean 0 and logvar 0 (max value {zero.abs().max().item():.1e})')

# check 2: same numbers as the kl from torch.distributions, and never negative
q = Normal(mean, torch.exp(0.5 * logvar))
p = Normal(torch.zeros(batch, k), torch.ones(batch, k))
ref = kl_divergence(q, p).sum(dim=1)
diff = (d - ref).abs().max().item()
assert torch.allclose(d, ref, atol=1e-4), diff
assert (d >= 0).all()
report(f'check 2 OK: kl matches torch.distributions (max difference {diff:.1e}), all values >= 0')

# check 3: many samples have the mean and variance we asked for
n = 100_000
m = torch.tensor([[1.5, -2.0]]).repeat(n, 1)
lv = torch.tensor([[0.0, 1.0]]).repeat(n, 1)
s = sample(m, lv)
got_mean = s.mean(dim=0)
got_var = s.var(dim=0)
assert torch.allclose(got_mean, m[0], atol=0.03)
assert torch.allclose(got_var, lv[0].exp(), atol=0.06)
report(f'check 3 OK: {n} samples, wanted mean {m[0].tolist()} got {[round(v, 3) for v in got_mean.tolist()]}, '
       f'wanted var {[round(v, 3) for v in lv[0].exp().tolist()]} got {[round(v, 3) for v in got_var.tolist()]}')

# check 4: gradients reach mean and logvar through the sampling step
mean_g = torch.randn(batch, k, requires_grad=True)
logvar_g = torch.randn(batch, k, requires_grad=True)
sample(mean_g, logvar_g).sum().backward()
assert mean_g.grad is not None and logvar_g.grad is not None
assert torch.allclose(mean_g.grad, torch.ones(batch, k))  # dz/dmean is 1
assert logvar_g.grad.abs().sum() > 0
report('check 4 OK: after backward both mean and logvar have a gradient (dz/dmean = 1 everywhere)')

os.makedirs('results/logs', exist_ok=True)
with open('results/logs/q4_checks.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')

print('all checks passed, saved to results/logs/q4_checks.txt')
