# owner: path a (q1)
# samples from the untrained decoder, one grid per output distribution
# saves results/figures/q1_untrained_bernoulli.png and q1_untrained_categorical.png

from pathlib import Path

import torch
from torchvision.utils import save_image

from vae.decoder import Decoder


@torch.no_grad()
def main():
    torch.manual_seed(0)
    figures = Path("results/figures")
    figures.mkdir(parents=True, exist_ok=True)

    # Use the same 64 latent vectors for both grids.
    z = torch.randn(64, 20)
    for out in ("bernoulli", "categorical"):
        decoder = Decoder(latent_dim=20, out=out).eval()
        probs = decoder(z)
        images = decoder.sample_pixels(probs)

        assert images.shape == (64, 1, 28, 28)
        assert 0 <= images.min() and images.max() <= 1
        path = figures / f"q1_untrained_{out}.png"
        save_image(images, path, nrow=8)
        print(f"Saved {path} ({images.unique().numel()} distinct pixel values)")


if __name__ == "__main__":
    main()
