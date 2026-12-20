# owner: path c (q9)
# multivariate gaussian prior N(m, S): its KL term and how to sample from it
# test with:  py -m vae.prior

import torch


class GaussianPrior:
    """Prior p(z) = N(m, S) with a full covariance matrix S."""

    def __init__(self, mu, cov):
        self.mu = torch.as_tensor(mu, dtype=torch.float32)            # (k,)
        self.cov = torch.as_tensor(cov, dtype=torch.float32)          # (k, k)
        self.k = self.mu.numel()
        self.L = torch.linalg.cholesky(self.cov)                       # S = L L^T, fails if S is not positive definite
        self.cov_inv = torch.cholesky_inverse(self.L)                  # S^-1
        self.logdet = 2.0 * torch.log(torch.diagonal(self.L)).sum()    # ln det S

    def kl(self, mean, logvar):
        """KL( N(mean, diag(exp(logvar))) || N(m, S) ), one number per image -> (B,)"""
        mu, cov_inv, logdet = (t.to(mean.device) for t in (self.mu, self.cov_inv, self.logdet))
        trace = (torch.diagonal(cov_inv) * logvar.exp()).sum(dim=1)    # tr(S^-1 D), (B,)
        d = mean - mu                                                  # (B, k)
        maha = ((d @ cov_inv) * d).sum(dim=1)                          # (mean-m)^T S^-1 (mean-m), (B,)
        return 0.5 * (trace + maha - self.k + logdet - logvar.sum(dim=1))

    def sample(self, n):
        """z = m + L eps with eps ~ N(0, I) -> (n, k)"""
        eps = torch.randn(n, self.k)
        return self.mu + eps @ self.L.T


if __name__ == "__main__":
    from torch.distributions import MultivariateNormal, kl_divergence
    from vae.functions import kl as kl_standard

    torch.manual_seed(0)
    B, k = 16, 2
    mean, logvar = torch.randn(B, k), torch.randn(B, k)
    prior = GaussianPrior([2.0, -1.0], [[2.0, 1.5], [1.5, 2.0]])

    # check 1: same as torch.distributions
    q = MultivariateNormal(mean, torch.diag_embed(logvar.exp()))
    ref = kl_divergence(q, MultivariateNormal(prior.mu, prior.cov))
    diff1 = (prior.kl(mean, logvar) - ref).abs().max().item()
    assert diff1 < 1e-4, diff1
    print(f"check 1 OK: kl matches torch.distributions (max difference {diff1:.1e})")

    # check 2: m = 0 and S = I give the Q4 formula
    std = GaussianPrior(torch.zeros(k), torch.eye(k))
    diff2 = (std.kl(mean, logvar) - kl_standard(mean, logvar)).abs().max().item()
    assert diff2 < 1e-5, diff2
    print(f"check 2 OK: with m = 0 and S = I it equals the Q4 kl (max difference {diff2:.1e})")

    # check 3: 100,000 draws have the requested mean and covariance
    z = prior.sample(100_000)
    got_mu, got_cov = z.mean(dim=0), torch.cov(z.T)
    assert torch.allclose(got_mu, prior.mu, atol=0.03) and torch.allclose(got_cov, prior.cov, atol=0.05)
    print(f"check 3 OK: sample mean {[round(v, 3) for v in got_mu.tolist()]}, "
          f"sample cov {[[round(v, 3) for v in r] for r in got_cov.tolist()]}")

    # check 4: the KL is never negative and has one value per image
    vals = prior.kl(mean, logvar)
    assert vals.shape == (B,) and (vals >= 0).all()
    print("check 4 OK: shape (B,) and all values >= 0")
    print("Prior checks passed")
