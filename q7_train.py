# owner: path a (q7)
# trains the vae with latent dimension 20
# saves the loss curves, reconstructions and samples in results/figures/ (q7_*.png)
import argparse
import csv
from pathlib import Path

import torch

from vae.data import get_loaders, make_target
from vae.model import VAE
from vae.train import train, KEYS

LOG = Path("results/logs/q7_bernoulli_z20.csv")
WEIGHTS = Path("results/models/q7_bernoulli_z20.pt")
FIG = Path("results/figures")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_loader, val_loader = get_loaders(batch_size=128, seed=0)
    model = VAE(latent_dim=20, hidden=400, out="bernoulli")

    if args.figures_only:
        model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        with LOG.open(newline="") as f:
            rows = list(csv.DictReader(f))
        history = {key: [float(row[key]) for row in rows] for key in KEYS}
    else:
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        history = train(model, train_loader, val_loader, epochs=30,
                        lr=0.001, log_path=LOG)
        torch.save(model.state_dict(), WEIGHTS)

    make_figures(model, val_loader, history)


@torch.no_grad()
def make_figures(model, val_loader, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torchvision.utils import save_image

    FIG.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.manual_seed(0)
    x, _ = next(iter(val_loader))
    originals = make_target(x[:8])
    probs, _, _ = model(originals)
    samples = model.sample(64)

    # Each column pairs a validation digit with its pixel probabilities.
    fig, axes = plt.subplots(2, 8, figsize=(10, 2.6))
    for row, (images, label) in enumerate([(originals, "Original"), (probs, "Reconstruction")]):
        for ax, image in zip(axes[row], images):
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.axis("off")
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=11)
    fig.subplots_adjust(left=0.17, right=0.99, wspace=0.05, hspace=0.05)
    fig.savefig(FIG / "q7_reconstructions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    save_image(samples, FIG / "q7_samples.png", nrow=8, pad_value=1)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    epochs = range(1, len(history["train_loss"]) + 1)
    for key, label, color, style in [
        ("train_loss", "Training", "#205493", "-"),
        ("val_loss", "Validation", "#b74716", "--"),
    ]:
        ax.plot(epochs, history[key], style, color=color, label=label, linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Negative ELBO (nats per image)",
           title="Bernoulli VAE on MNIST · 20 latent dimensions", xlim=(1, len(epochs)))
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(FIG / "q7_loss_curves.png", dpi=180)
    plt.close(fig)
    print("Saved all three Q7 figures in", FIG)


if __name__ == "__main__":
    main()
