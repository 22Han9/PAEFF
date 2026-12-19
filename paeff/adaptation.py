"""Cross-subject adaptation modules: AMA-Mixup and Progressive Branch-wise Domain-Adversarial Alignment (PBDA)."""

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Apply identity in forward pass and scale gradients by -alpha in backward pass."""
    return _GradientReversalFn.apply(x, alpha)


class GradientReversalLayer(nn.Module):
    """Module wrapper around the gradient reversal operation."""

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return grad_reverse(x, alpha)


class BranchDomainClassifier(nn.Module):
    """Two-layer MLP subject-domain discriminator attached to an individual PAEFF branch."""

    def __init__(
        self,
        input_dim: int,
        num_subjects: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden = hidden_dim or input_dim
        self.grl = GradientReversalLayer()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_subjects),
        )

    def forward(self, feat: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return self.mlp(self.grl(feat, alpha))


class PBDAScheduler:
    """Progressive adversarial schedule with sigmoid GRL ramp-up and final cooldown."""

    def __init__(
        self,
        total_epochs: int,
        alpha_max: float = 0.25,
        lambda_dom_target: float = 0.04,
        k_alpha: float = 5.0,
        cooldown_epochs: int = 3,
    ) -> None:
        self.total_epochs = total_epochs
        self.alpha_max = alpha_max
        self.lambda_dom_target = lambda_dom_target
        self.k_alpha = k_alpha
        self.cooldown_epochs = cooldown_epochs

    def step(self, epoch: int) -> Tuple[float, float]:
        """Return (alpha(e), lambda_dom(e)) for 1-indexed epoch."""
        active_horizon = max(1, self.total_epochs - self.cooldown_epochs)
        if epoch > active_horizon:
            return 0.0, 0.0
        progress = min(1.0, float(epoch - 1) / float(max(active_horizon - 1, 1)))
        alpha = self.alpha_max * (2.0 / (1.0 + math.exp(-self.k_alpha * progress)) - 1.0)
        lambda_dom = self.lambda_dom_target * (0.25 + 0.75 * progress)
        return alpha, lambda_dom


def pbda_domain_loss(
    dom_preds: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    subject_ids: torch.Tensor,
    branch_weights: Sequence[float] = (1.0, 1.0, 1.0),
    mix_info: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Compute mixup-consistent branch-aggregated PBDA domain loss (Eqs. 14-15)."""
    pred_cross, pred_eeg, pred_fnirs = dom_preds
    beta_c, beta_e, beta_f = branch_weights
    denom = float(beta_c + beta_e + beta_f)

    if mix_info is None:
        l_c = F.cross_entropy(pred_cross, subject_ids)
        l_e = F.cross_entropy(pred_eeg, subject_ids)
        l_f = F.cross_entropy(pred_fnirs, subject_ids)
    else:
        idx_e, idx_f, lam_y, lam_e, lam_f = mix_info
        l_c = (
            lam_y * F.cross_entropy(pred_cross, subject_ids, reduction="none")
            + (1.0 - lam_y) * F.cross_entropy(pred_cross, subject_ids[idx_e], reduction="none")
        ).mean()
        l_e = (
            lam_e * F.cross_entropy(pred_eeg, subject_ids, reduction="none")
            + (1.0 - lam_e) * F.cross_entropy(pred_eeg, subject_ids[idx_e], reduction="none")
        ).mean()
        l_f = (
            lam_f * F.cross_entropy(pred_fnirs, subject_ids, reduction="none")
            + (1.0 - lam_f) * F.cross_entropy(pred_fnirs, subject_ids[idx_f], reduction="none")
        ).mean()

    return (beta_c * l_c + beta_e * l_e + beta_f * l_f) / denom


class AMAMixup:
    """Adaptive Modality-Aware Mixup (AMA-Mixup) for cross-subject EEG-fNIRS regularization."""

    def __init__(
        self,
        cross_subject_ratio: float = 0.85,
        mix_strength: float = 0.45,
        same_class_prob: float = 1.0,
        decouple_partners: bool = True,
    ) -> None:
        self.cross_subject_ratio = cross_subject_ratio
        self.mix_strength = mix_strength
        self.same_class_prob = same_class_prob
        self.decouple_partners = decouple_partners

    @staticmethod
    def _sample_partner(
        labels: torch.Tensor,
        subject_ids: torch.Tensor,
        cross_subject_ratio: float,
        same_class_prob: float,
        avoid_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = subject_ids.size(0)
        device = subject_ids.device
        idx = torch.arange(batch_size, device=device)
        same_y = labels.unsqueeze(1) == labels.unsqueeze(0)
        diff_d = subject_ids.unsqueeze(1) != subject_ids.unsqueeze(0)
        not_self = idx.unsqueeze(1) != idx.unsqueeze(0)

        want_sc = (torch.rand(batch_size, device=device) < same_class_prob).unsqueeze(1)
        want_cd = (torch.rand(batch_size, device=device) < cross_subject_ratio).unsqueeze(1)

        mask = not_self.clone()
        mask = torch.where(want_sc, mask & same_y, mask)
        mask = torch.where(want_cd, mask & diff_d, mask)
        if avoid_idx is not None:
            not_avoid = idx.unsqueeze(0) != avoid_idx.unsqueeze(1)
            refined = mask & not_avoid
            mask = torch.where(refined.any(dim=1, keepdim=True), refined, mask)

        fallback = same_y & not_self
        mask = torch.where(mask.any(dim=1, keepdim=True), mask, fallback)
        mask = torch.where(mask.any(dim=1, keepdim=True), mask, not_self)

        scores = torch.rand(batch_size, batch_size, device=device) + mask.float() * 2.0
        return scores.argmax(dim=1)

    def sample(
        self,
        labels: torch.Tensor,
        subject_ids: torch.Tensor,
        confidence: torch.Tensor,
        branch_weights: torch.Tensor,
        epoch: int,
        total_epochs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate modality-decoupled partner indices and adaptive mixing coefficients."""
        batch_size = subject_ids.size(0)
        device = subject_ids.device

        idx_e = self._sample_partner(
            labels, subject_ids, self.cross_subject_ratio, self.same_class_prob, avoid_idx=None
        )
        if self.decouple_partners and self.same_class_prob >= 0.999:
            idx_f = self._sample_partner(
                labels, subject_ids, self.cross_subject_ratio, 1.0, avoid_idx=idx_e
            )
        else:
            idx_f = idx_e

        progress = (float(epoch) / max(float(total_epochs), 1.0)) ** 0.65
        u_e = torch.rand(batch_size, device=device)
        u_f = torch.rand(batch_size, device=device)

        g_e = branch_weights[0].clamp(0.05, 0.95)
        g_f = branch_weights[1].clamp(0.05, 0.95)
        rho_e = 0.85 + 0.30 * (g_e / (g_e + g_f))
        rho_f = 0.85 + 0.30 * (g_f / (g_e + g_f))

        scale_cap = self.mix_strength * (0.35 + 0.65 * progress)
        s_e = (u_e * scale_cap * rho_e * (0.85 + 0.30 * confidence)).clamp(0.05, 0.50)
        s_f = (u_f * scale_cap * rho_f * (0.85 + 0.30 * confidence)).clamp(0.05, 0.50)

        lam_e = (1.0 - s_e).clamp(0.50, 0.95)
        lam_f = (1.0 - s_f).clamp(0.50, 0.95)
        lam_y = 0.5 * (lam_e + lam_f)
        return idx_e, idx_f, lam_y, lam_e, lam_f
