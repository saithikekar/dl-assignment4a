# owner: path c
# all figure functions: image grids, loss curves and the two latent space plots

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Ellipse
from matplotlib.colors import Normalize

# Fixed axis limits, used for BOTH q8 and q9 so the two latent plots have the same scale.
# If a run prints a warning about points outside the axes, widen these and redraw both
# runs with --plots-only.
XLIM = (-5.0, 8.5)
YLIM = (-7.5, 6.0)

DIGIT_COLOURS = plt.cm.tab10.colors


def show_grid(images, path, nrow=8, title=None):
    """images: (n, 1, 28, 28) tensor with values 0 to 1. Saves one grid image."""
    images = images.detach().cpu().squeeze(1).numpy()
    n = len(images)
    ncol = nrow
    nrows = int(np.ceil(n / ncol))
    canvas = np.ones((nrows * 30, ncol * 30))
    for i, im in enumerate(images):
        r, c = divmod(i, ncol)
        canvas[r * 30 + 1:r * 30 + 29, c * 30 + 1:c * 30 + 29] = im
    fig, ax = plt.subplots(figsize=(ncol * 0.6, nrows * 0.6))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_curves(history, path, title=None):
    """history: dict with lists train_loss and val_loss (nats per image)."""
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], "-", label="Training", linewidth=2)
    ax.plot(epochs, history["val_loss"], "--", label="Validation", linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Negative ELBO (nats per image)")
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _prior_contour(ax, mu, cov, radius=2.0):
    """Dashed ellipse of points at Mahalanobis distance `radius` from the prior mean."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    vals, vecs = np.linalg.eigh(cov)                    # ascending eigenvalues
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * radius * np.sqrt(vals[1]), 2 * radius * np.sqrt(vals[0]),
                         angle=angle, fill=False, linestyle="--", linewidth=1.3, color="black",
                         label=f"prior, distance {radius:g}"))


def _setup_axes(ax, z):
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    z = np.asarray(z)
    outside = ((z[:, 0] < XLIM[0]) | (z[:, 0] > XLIM[1]) |
               (z[:, 1] < YLIM[0]) | (z[:, 1] > YLIM[1])).mean()
    if outside > 0.005:
        print(f"WARNING: {outside:.1%} of the points are outside the axes, "
              f"widen XLIM/YLIM in vae/plots.py and redraw both runs")


def latent_scatter(z, labels, path, title=None, prior_mu=(0.0, 0.0), prior_cov=((1.0, 0.0), (0.0, 1.0))):
    """z: (N, 2) encoder means, labels: (N,) digits. Coloured scatter plot plus prior contour."""
    z = torch.as_tensor(z).detach().cpu().numpy()
    labels = torch.as_tensor(labels).cpu().numpy()
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for d in range(10):
        m = labels == d
        ax.scatter(z[m, 0], z[m, 1], s=3, alpha=0.6, color=DIGIT_COLOURS[d], label=str(d),
                   rasterized=True)
    _prior_contour(ax, prior_mu, prior_cov)
    _setup_axes(ax, z)
    ax.legend(markerscale=4, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def latent_images(z, images, path, title=None, n=500, seed=0):
    """Same latent space, with a seeded subset of n points drawn as their own images."""
    z = torch.as_tensor(z).detach().cpu().numpy()
    images = torch.as_tensor(images).detach().cpu().numpy()
    idx = np.random.RandomState(seed).choice(len(z), size=min(n, len(z)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 7))
    for i in idx:
        thumb = OffsetImage(1.0 - images[i, 0], cmap="gray", norm=Normalize(0, 1), zoom=0.55)
        ax.add_artist(AnnotationBbox(thumb, z[i], frameon=False))
    _setup_axes(ax, z)
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # test on fake data
    import os
    os.makedirs("results/figures", exist_ok=True)
    torch.manual_seed(0)
    show_grid(torch.rand(64, 1, 28, 28), "results/figures/_test_grid.png")
    plot_curves({"train_loss": [3, 2, 1], "val_loss": [3.2, 2.2, 1.3]}, "results/figures/_test_curves.png")
    fake_z, fake_y = torch.randn(1000, 2), torch.randint(0, 10, (1000,))
    latent_scatter(fake_z, fake_y, "results/figures/_test_scatter.png", title="fake data")
    latent_images(fake_z, torch.rand(1000, 1, 28, 28), "results/figures/_test_images.png")
    print("plot tests saved in results/figures/_test_*.png (delete them afterwards)")
