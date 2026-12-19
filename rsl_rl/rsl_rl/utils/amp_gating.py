"""Command-conditioned 6-mode soft gating & OOD confidence for K1 Conditional AMP.

Shared single source of truth used by AMPLoader, ConditionalWassersteinDiscriminator,
AmpOnPolicyRunner, and AMPPPO. Pure PyTorch (CPU & GPU).
"""

from __future__ import annotations

import torch

MODES = ("stand", "walk_fwd", "run_fwd", "backward", "sidestep", "turn")
NUM_MODES = len(MODES)

# Data-driven 6-mode prototypes derived from the 47 K1 expert files (docs/k1_amp_data_diagnosis.json)
# in symmetric command feature space: [vx, |vy|, |wz|].
# Stand scales are tightened so (0, 0, 0) stays pure stand (>=0.92) while low-speed sidestep
# (0, +-0.15, 0) cleanly activates the sidestep head (>=0.75) instead of collapsing into stand.
DEFAULT_K1_PROTOTYPES = {
    "stand": {"center": [0.000, 0.010, 0.040], "scale": [0.10, 0.075, 0.16]},
    "walk_fwd": {"center": [0.764, 0.114, 0.379], "scale": [0.35, 0.22, 0.50]},
    "run_fwd": {"center": [1.533, 0.189, 0.674], "scale": [0.50, 0.22, 0.50]},
    "backward": {"center": [-0.671, 0.087, 0.331], "scale": [0.35, 0.22, 0.50]},
    "sidestep": {"center": [0.016, 0.331, 0.136], "scale": [0.24, 0.19, 0.38]},
    "turn": {"center": [0.060, 0.093, 1.033], "scale": [0.24, 0.18, 0.47]},
}


def classify_velocity_windows_torch(vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
    """Classify 5-frame mean expert velocities (vx, vy, wz) into mode IDs 0..5.

    Matches `diagnose_k1_amp_data.classify_velocity_frames`:
        0: stand     (|vx| < 0.10, |vy| < 0.10, |wz| < 0.20)
        1: walk_fwd  (0.10 <= vx < 1.05, forward-dominated)
        2: run_fwd   (vx >= 1.05, forward-dominated)
        3: backward  (vx <= -0.10, backward-dominated)
        4: sidestep  (|vy| > |vx| and |vy| >= 0.10)
        5: turn      (lin_speed < 0.22 and |wz| >= 0.20)
    """
    labels = torch.zeros(vx.shape[0], dtype=torch.long, device=vx.device)
    lin_speed = torch.hypot(vx, vy)
    is_stand = (vx.abs() < 0.10) & (vy.abs() < 0.10) & (wz.abs() < 0.20)
    is_turn = (~is_stand) & (lin_speed < 0.22) & (wz.abs() >= 0.20)
    remaining = (~is_stand) & (~is_turn)
    is_sidestep = remaining & (vy.abs() > vx.abs()) & (vy.abs() >= 0.10)
    remaining = remaining & (~is_sidestep)
    is_backward = remaining & (vx <= -0.10)
    remaining = remaining & (~is_backward)
    is_run = remaining & (vx >= 1.05)
    is_walk = remaining & (~is_run)

    labels[is_stand] = 0
    labels[is_walk] = 1
    labels[is_run] = 2
    labels[is_backward] = 3
    labels[is_sidestep] = 4
    labels[is_turn] = 5
    return labels


class CommandModeGating:
    """Computes continuous soft-gating weights alpha(c) and OOD confidence gamma(c)."""

    def __init__(
        self,
        device: str | torch.device,
        prototypes: dict[str, dict] | None = None,
        temperature: float = 0.60,
        ood_radius: float = 1.8,
        ood_sigma: float = 1.4,
        min_gamma: float = 0.25,
        use_ood_gating: bool = True,
    ):
        self.device = torch.device(device)
        proto_dict = prototypes if prototypes is not None else DEFAULT_K1_PROTOTYPES
        self.modes = MODES
        self.num_modes = NUM_MODES
        self.temperature = float(temperature)
        self.ood_radius = float(ood_radius)
        self.ood_sigma = float(ood_sigma)
        self.min_gamma = float(min_gamma)
        self.use_ood_gating = bool(use_ood_gating)

        centers = [proto_dict[m]["center"] for m in MODES]
        scales = [proto_dict[m]["scale"] for m in MODES]
        self.centers = torch.tensor(centers, dtype=torch.float32, device=self.device)  # (K, 3)
        self.scales = torch.tensor(scales, dtype=torch.float32, device=self.device)  # (K, 3)

    @torch.no_grad()
    def compute_gating(self, cmd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute soft-gating weights alpha(c) [N, K] and OOD confidence gamma(c) [N].

        Args:
            cmd: Velocity command tensor of shape (N, 3) with columns (vx, vy, wz).
        """
        cmd = cmd.to(device=self.device, dtype=torch.float32)
        feat = torch.stack((cmd[:, 0], cmd[:, 1].abs(), cmd[:, 2].abs()), dim=-1)  # (N, 3)
        diff = (feat.unsqueeze(1) - self.centers.unsqueeze(0)) / self.scales.unsqueeze(0)  # (N, K, 3)
        d2 = (diff * diff).sum(dim=-1)  # (N, K)

        logits = -0.5 * d2 / max(self.temperature, 1e-6)
        alpha = torch.softmax(logits, dim=-1)  # (N, K)

        if self.use_ood_gating:
            min_dist = torch.sqrt(d2.min(dim=-1).values.clamp(min=0.0))  # (N,)
            excess = torch.clamp(min_dist - self.ood_radius, min=0.0)
            raw_gamma = torch.exp(-0.5 * (excess / max(self.ood_sigma, 1e-6)) ** 2)
            gamma = self.min_gamma + (1.0 - self.min_gamma) * raw_gamma
        else:
            gamma = torch.ones(cmd.shape[0], dtype=torch.float32, device=self.device)

        return alpha, gamma
