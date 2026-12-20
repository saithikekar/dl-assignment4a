# owner: path c (q9)
# same as q8 but with the new gaussian prior N(m, S)
# saves results/figures/q9_latent_scatter.png, q9_latent_images.png and q9_samples.png
# run from the top folder:   py -m vae.prior   (checks first)
#                            py q9_prior.py
# redraw without training:   py q9_prior.py --plots-only

import argparse

import torch

from q8_latent2d import run, FIG
from vae.plots import show_grid
from vae.prior import GaussianPrior

M = [2.0, -1.0]
S = [[2.0, 1.5], [1.5, 2.0]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()

    prior = GaussianPrior(M, S)
    # pass the method prior.kl itself (no brackets): the loss calls it once per batch
    model, z, labels, history = run("q9", kl_fn=prior.kl, prior_mu=M, prior_cov=S,
                                    title="Q9: prior N(m, S)", plots_only=args.plots_only)

    # generate from the NEW prior: z = m + L eps. Without z=..., VAE.sample would use N(0, I).
    torch.manual_seed(0)
    model.eval()
    with torch.no_grad():
        images = model.sample(z=prior.sample(64))
    show_grid(images, FIG / "q9_samples.png", nrow=8)
    print("saved results/figures/q9_latent_scatter.png, q9_latent_images.png and q9_samples.png")
