# Deep Learning assignment 4A: variational auto-encoders

This is the code for our report. Group: Rucha Kelkar, Sai Nilesh Thikekar and Bhuvaneswari Srinivasan.

## Setup

We used Python 3 with PyTorch, torchvision and matplotlib.

```
pip install -r requirements.txt
```

Run every script from this top folder, otherwise the imports do not work.
MNIST is downloaded into `data/` the first time a script needs it.
On Windows we started the scripts with `py` in place of `python`.

## Which script belongs to which question

| Question | Run this | What it does | Output |
| --- | --- | --- | --- |
| Q1 | `python q1_untrained_samples.py` | samples from the untrained decoder, Bernoulli and categorical | `results/figures/q1_*.png` |
| Q4 | `python q4_check_functions.py` | tests `sample` and `kl` | `results/logs/q4_checks.txt` |
| Q6 | `python q6_check_loss.py` | tests the ELBO loss and the training loop | `results/logs/q6_checks.txt` |
| Q7 | `python q7_train.py` | trains the VAE with latent size 20 for 30 epochs and makes the loss curves, reconstructions and samples | `results/figures/q7_*.png`, `results/logs/q7_bernoulli_z20.csv` |
| Q8 | `python q8_latent2d.py` | trains with latent size 2 and plots the latent space | `results/figures/q8_*.png`, `results/logs/q8_z2.csv` |
| Q9 | `python -m vae.prior` and then `python q9_prior.py` | tests the new prior, then trains with it and plots the latent space | `results/figures/q9_*.png`, `results/logs/q9_z2_prior.csv` |

Q2, Q3 and Q5 have no script of their own. Their code is in `vae/encoder.py`, `vae/functions.py` and `vae/model.py`.

## Files

```
helpers_4a.py        the helper functions from the gist in the assignment, unchanged
vae/data.py          loads MNIST, 50,000 images for training and 10,000 for validation
vae/decoder.py       decoder with Bernoulli and categorical output (Q1)
vae/encoder.py       encoder (Q2)
vae/functions.py     sample and kl (Q4)
vae/model.py         the VAE (Q5)
vae/loss.py          ELBO loss (Q6)
vae/train.py         training loop (Q6)
vae/prior.py         Gaussian prior with its own mean and covariance (Q9)
vae/plots.py         plot functions
results/figures/     all figures of the report
results/logs/        loss per epoch of every run and the output of the check scripts
notes/               notes we kept while working
```

## Good to know

- All runs use seed 0.
- The trained weights are not in the repo. The options `--figures-only` (Q7) and `--plots-only` (Q8, Q9) only work after a full run, because that run saves the weights in `results/models/`.
- The comments "path a", "path b" and "path c" at the top of the files say who wrote them: Rucha did Q1, Q2, Q5 and Q7, Sai did Q3, Q4 and Q6, and Bhuvaneswari did Q8 and Q9.
