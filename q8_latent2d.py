# owner: path c (q8)
# trains with latent dimension 2 and plots the latent space
# saves results/figures/q8_latent_scatter.png and q8_latent_images.png
# run from the top folder:   py q8_latent2d.py
# redraw without training:   py q8_latent2d.py --plots-only

import argparse
import csv
from pathlib import Path

import torch

from vae.data import get_loaders, make_target
from vae.model import VAE
from vae.train import train
from vae.plots import latent_scatter, latent_images

FIG = Path("results/figures")
LOGS = Path("results/logs")
MODELS = Path("results/models")


def read_history(log_path):
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: [float(r[key]) for r in rows] for key in rows[0]}


@torch.no_grad()
def encode(model, loader):
    """Encoder mean of every validation image, in batch order -> z (N, 2), images, labels."""
    model.eval()
    device = next(model.parameters()).device
    means, images, labels = [], [], []
    for x, y in loader:
        x = make_target(x)                       # binarize as in training
        mean, logvar = model.encoder(x.to(device))
        means.append(mean.cpu())
        images.append(x.cpu())
        labels.append(y)
    return torch.cat(means), torch.cat(images), torch.cat(labels)


def run(name, kl_fn=None, prior_mu=(0.0, 0.0), prior_cov=((1.0, 0.0), (0.0, 1.0)),
        title="", plots_only=False, epochs=30):
    """Shared experiment for q8 and q9: same data, model, settings and plots.
    name: 'q8' or 'q9'. kl_fn: None for the standard normal prior, prior.kl for q9."""
    torch.manual_seed(0)
    FIG.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    tag = "q8_z2" if name == "q8" else "q9_z2_prior"
    log_path, weights = LOGS / f"{tag}.csv", MODELS / f"{tag}.pt"

    train_loader, val_loader = get_loaders(batch_size=128, seed=0)
    model = VAE(latent_dim=2)

    if plots_only:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        history = read_history(log_path)
    else:
        kwargs = {} if kl_fn is None else {"kl_fn": kl_fn}
        history = train(model, train_loader, val_loader, epochs=epochs, lr=0.001,
                        log_path=log_path, **kwargs)
        torch.save(model.state_dict(), weights)

    z, images, labels = encode(model, val_loader)
    print(f"{name}: encoded {len(z)} validation images, z has shape {tuple(z.shape)}")

    latent_scatter(z, labels, FIG / f"{name}_latent_scatter.png", title=title,
                   prior_mu=prior_mu, prior_cov=prior_cov)
    latent_images(z, images, FIG / f"{name}_latent_images.png", title=title)

    # numbers for the report (also write them into notes/path_c.md)
    print(f"{name}: final val loss {history['val_loss'][-1]:.2f} "
          f"(rec {history['val_rec'][-1]:.2f}, kl {history['val_kl'][-1]:.2f}) nats per image")
    print(f"{name}: cloud centre {[round(v, 2) for v in z.mean(dim=0).tolist()]}, "
          f"cloud covariance {[[round(v, 2) for v in r] for r in torch.cov(z.T).tolist()]}")
    return model, z, labels, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    run("q8", title="Q8: standard normal prior", plots_only=args.plots_only)
    print("saved results/figures/q8_latent_scatter.png and q8_latent_images.png")
