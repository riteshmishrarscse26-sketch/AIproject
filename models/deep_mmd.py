"""Deep Maximum Mean Discrepancy (Deep MMD) for AI-Generated Content Detection.

Implements the physics-driven Deep MMD framework from NSG-VD:
Computes the kernel discrepancy between candidate test features and reference
real features in a learned reproducing kernel Hilbert space (RKHS).
"""

import math
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepMMDProjection(nn.Module):
    """Deep neural network projection phi(x) that maps raw NSG features

    into a learned space optimized for MMD discrepancy maximization.
    """

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        out_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

            x: Tensor of shape (B, in_dim) or (B, T, in_dim).

        Returns:
            Normalized projection of shape (B, out_dim) or (B, T, out_dim).
        """
        if x.dim() == 3:
            b, t, d = x.shape
            x_flat = x.view(b * t, d)
            out_flat = self.net(x_flat)
            out = out_flat.view(b, t, -1)
        else:
            out = self.net(x)
        # L2-normalize feature vectors on unit sphere
        return F.normalize(out, p=2, dim=-1)


class MultiScaleRBFKernel(nn.Module):
    """Multi-scale Radial Basis Function (RBF) Kernel:

    k(x, y) = sum_m beta_m * exp(- ||x - y||^2 / (2 * sigma_m^2))
    """

    def __init__(self, sigmas: Optional[List[float]] = None):
        super().__init__()
        if sigmas is None:
            sigmas = [0.1, 0.5, 1.0, 2.0, 5.0]
        self.sigmas = nn.Parameter(torch.tensor(sigmas, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Computes pairwise multi-scale RBF kernel matrix K(X, Y).

        Args:
            x: Tensor of shape (N, D)
            y: Tensor of shape (M, D)

        Returns:
            Kernel matrix of shape (N, M)
        """
        # Pairwise squared Euclidean distance: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x * y^T
        dist_sq = torch.cdist(x, y, p=2) ** 2  # (N, M)

        # Multi-scale mixture
        kernel_val = torch.zeros_like(dist_sq)
        for sigma in self.sigmas:
            gamma = 1.0 / (2.0 * (sigma ** 2) + 1e-8)
            kernel_val = kernel_val + torch.exp(-gamma * dist_sq)

        return kernel_val / len(self.sigmas)


class DeepMMD(nn.Module):
    """Deep MMD Detector.

    Trains the feature projection phi to maximize discrepancy between real
    and AI-generated distributions, while minimizing intra-real variance.
    """

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        out_dim: int = 64,
        sigmas: Optional[List[float]] = None,
        lambda_reg: float = 0.01,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.projection = DeepMMDProjection(
            in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, dropout=dropout
        )
        self.kernel = MultiScaleRBFKernel(sigmas=sigmas)
        self.lambda_reg = lambda_reg
        self.register_buffer("real_bank", None)
        self.register_buffer("threshold", torch.tensor(0.5))

    def compute_mmd2(
        self, x: torch.Tensor, y: torch.Tensor, clamp_zero: bool = False
    ) -> torch.Tensor:
        """Computes squared MMD between sample sets X and Y:

        MMD^2(X, Y) = E[k(x, x')] - 2E[k(x, y)] + E[k(y, y')]
        """
        n = x.size(0)
        m = y.size(0)
        if n == 0 or m == 0:
            return torch.tensor(0.0, device=x.device)

        k_xx = self.kernel(x, x)
        k_yy = self.kernel(y, y)
        k_xy = self.kernel(x, y)

        # Unbiased estimator (remove diagonal terms when computing within-distribution)
        if n > 1:
            e_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (n * (n - 1))
        else:
            e_xx = k_xx.mean()

        if m > 1:
            e_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (m * (m - 1))
        else:
            e_yy = k_yy.mean()

        e_xy = k_xy.mean()

        mmd2 = e_xx - 2.0 * e_xy + e_yy
        if clamp_zero:
            return torch.clamp(mmd2, min=0.0)
        return mmd2

    def forward(
        self,
        real_features: torch.Tensor,
        fake_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calculates Deep MMD training loss.

        Args:
            real_features: (B_real, D)
            fake_features: (B_fake, D) (optional for inference)

        Returns:
            loss: Objective to optimize (maximize MMD between real and fake, minimize intra-real variance)
            mmd_val: Discrepancy metric between real and fake
        """
        phi_real = self.projection(real_features)

        if fake_features is None:
            intra_real = self.compute_mmd2(phi_real, phi_real, clamp_zero=False)
            return intra_real, torch.clamp(intra_real, min=0.0)

        phi_fake = self.projection(fake_features)

        mmd_rf = self.compute_mmd2(phi_real, phi_fake, clamp_zero=False)
        intra_real = self.compute_mmd2(phi_real, phi_real, clamp_zero=False)

        # Objective: Maximize real-fake discrepancy, minimize intra-real variance
        loss = -mmd_rf + self.lambda_reg * intra_real
        return loss, torch.clamp(mmd_rf, min=0.0)

    def update_real_bank(self, real_features: torch.Tensor, max_size: int = 500):
        """Updates internal reference bank of real features for inference."""
        with torch.no_grad():
            phi_real = self.projection(real_features)
            if self.real_bank is None:
                self.real_bank = phi_real.detach()
            else:
                combined = torch.cat([self.real_bank, phi_real.detach()], dim=0)
                if combined.size(0) > max_size:
                    perm = torch.randperm(combined.size(0))[:max_size]
                    combined = combined[perm]
                self.real_bank = combined

    def score_sample(self, test_features: torch.Tensor) -> torch.Tensor:
        """Computes discrepancy score for test features against the real bank.

        Higher score implies higher probability of being AI-generated (fake).
        """
        assert self.real_bank is not None, "Real bank must be initialized prior to scoring."
        phi_test = self.projection(test_features)
        scores = []
        for i in range(phi_test.size(0)):
            t_feat = phi_test[i : i + 1]
            # MMD between single test sample feature and real reference distribution
            score = self.compute_mmd2(self.real_bank, t_feat, clamp_zero=True)
            scores.append(score)
        return torch.stack(scores)

    def predict(self, test_features: torch.Tensor, threshold: Optional[float] = None) -> torch.Tensor:
        """Binary prediction: 0 for Real, 1 for Fake."""
        th = threshold if threshold is not None else self.threshold.item()
        scores = self.score_sample(test_features)
        return (scores >= th).long()
