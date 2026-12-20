# Path C notes (Q8, Q9)

Settings for both runs: latent dimension k = 2, Bernoulli decoder, 400 hidden units, Adam lr 0.001,
batch size 128, 30 epochs, seed 0, 50,000 train / 10,000 validation images (binarized at 0.5).
Each point in the plots is the encoder mean of one validation image (all 10,000 in the scatter,
a seeded subset of 500 in the image plot). Dashed line: points at Mahalanobis distance 2 from the prior mean.

## Q8 (latent dim 2, standard normal prior)
- command: py q8_latent2d.py
- final train loss: 144.71 nats per image
- final val loss / rec / kl: 150.17 / 144.11 / 6.07 nats per image
- cloud centre / covariance: (0.12, -0.03) / [[1.48, 0.28], [0.28, 1.96]], correlation 0.16
- shape: roughly round cloud around (0, 0), wider than the prior (variances 1.5 and 2.0 vs 1);
  the 1s and 7s lie mostly outside the radius-2 circle
- digits that overlap: 4 and 9 (one region at the top of the circle, z2 about 1);
  2, 3, 5 and 8 (left and centre, z2 about -0.5 to -1.5); 0 and 6 touch (0 at about (1, 0), 6 just below it)
- digits that are separate: 1 (a long arc along the bottom left, z2 from -1 to -4),
  7 (top, z2 from 2 to 4), part of the 5s (an arm to the right, z1 from 2 to 5)
- handwriting change along one direction (from q8_latent_images.png): along the arc of 1s,
  the strokes go from upright on the left (z1 about -3) to strongly slanted to the right at the
  bottom right (z1 about 2.5, z2 about -4). So slant changes smoothly along that direction.

## Q9 (prior m = (2, -1), S = [[2, 1.5], [1.5, 2]])
- prior checks: python -m vae.prior -> all four passed ("Prior checks passed"):
  - check 1 OK: kl matches torch.distributions (max difference 3.8e-06)
  - check 2 OK: with m = 0 and S = I it equals the Q4 kl (max difference 1.9e-06)
  - check 3 OK: 100,000 samples, sample mean [1.997, -1.007] (prior m = [2, -1]),
    sample cov [[1.991, 1.499], [1.499, 2.008]] (prior S = [[2, 1.5], [1.5, 2]])
  - check 4 OK: kl has shape (B,) and all values >= 0
- reading of the question: only the prior changes (reading 1); the encoder keeps its diagonal
  Gaussian, so posterior sampling is unchanged (z = mean + exp(0.5 logvar) * eps);
  prior sampling for generation becomes z = m + L eps with S = L L^T
- command: py q9_prior.py
- final train loss: 143.68 nats per image
- final val loss / rec / kl: 147.95 / 141.56 / 6.39 nats per image
- cloud centre / covariance: (1.82, -0.83) / [[3.38, 2.07], [2.07, 3.24]], correlation 0.63
  (prior correlation 1.5 / 2 = 0.75)
- layout: the classes lie along the tilted ellipse, from bottom left to top right:
  0 (about (-1.5, -4)), then 6, then 2/3/8 in the centre (about (2, -1.5)), 5 just below the centre,
  4/9 in a diagonal band above the centre, 7 at the top, and 1 on the right (about (5.5, -0.5))
- what changed vs Q8:
  - centre: moved from (0.12, -0.03) to (1.82, -0.83), close to the prior mean (2, -1)
  - tilt: correlation of z1 and z2 went from 0.16 to 0.63, same direction as the prior
  - overlap: the same groups overlap as in Q8 (4 with 9; 2, 3, 5, 8), and 0, 1, 6, 7 stay apart;
    the neighbourhoods are the same, only placed differently. The cloud is again wider than the
    prior (variances about 3.3 vs 2)
  - loss: val 147.95 vs 150.17 (2.2 nats lower), both still falling at epoch 30.
    Not evidence that this prior is better: any Gaussian prior is an affine transform of N(0, I)
    (z' = L^-1 (z - m)), the KL is unchanged under that transform, and the decoder's first linear
    layer can absorb it, so both models can reach the same optimum. One seed, one run each.
- q9_samples.png (64 images, z = m + L eps, pixels sampled): grainy binary images because every
  pixel is sampled independently given z. Some clear digits (0, 1, 7, a few 9s and 3s), many
  blurry mixes of 3/5/8 and 4/9, which matches the overlapping regions in the scatter plot.

## Problems and fixes
- OMP Error #15 (two copies of libiomp5md.dll in the Anaconda base env): fixed with
  `set KMP_DUPLICATE_LIB_OK=TRUE` before running
- ModuleNotFoundError: No module named 'vae.data' / 'vae': the scripts were run outside the repo
  (separate path_c_files folder) and from inside the vae folder. Fixed by copying the files into the
  repo and running everything from the top folder (python -m vae.prior, python q8_latent2d.py)
