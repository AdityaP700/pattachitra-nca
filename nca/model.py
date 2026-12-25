"""Growing Neural Cellular Automaton (NCA) PyTorch implementation.

Faithfully replicates Mordvintsev et al. (Distill, 2020) "Growing Neural Cellular Automata":
- 16 channels by default (RGBA + 12 hidden)
- Alive masking via 3x3 max-pool on alpha > 0.1 (pre & post update)
- Perception: identity + Sobel-x + Sobel-y depthwise conv (or optional isotropic variant)
- Update MLP: 1x1 conv (48 -> 128) -> ReLU -> 1x1 conv (128 -> 16, zero-initialized)
- Stochastic cell update with fire_rate = 0.5
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GrowingNCA(nn.Module):
    def __init__(
        self,
        channel_n: int = 16,
        hidden_n: int = 128,
        fire_rate: float = 0.5,
        isotropic: bool = False,
    ) -> None:
        super().__init__()
        self.channel_n = channel_n
        self.hidden_n = hidden_n
        self.fire_rate = fire_rate
        self.isotropic = isotropic

        # Register fixed perception kernels as buffers (move cleanly with .to(device/dtype))
        ident = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.T.contiguous()
        lap = torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0

        # Stack depthwise filters: [3 * C, 1, 3, 3]
        if isotropic:
            kernels = torch.stack([ident, sobel_x, sobel_y, lap], dim=0)  # [4, 3, 3]
            self.register_buffer("kernels", kernels.repeat(channel_n, 1, 1).unsqueeze(1))
            perception_n = channel_n * 3  # ident, grad_mag, lap
        else:
            kernels = torch.stack([ident, sobel_x, sobel_y], dim=0)  # [3, 3, 3]
            self.register_buffer("kernels", kernels.repeat(channel_n, 1, 1).unsqueeze(1))
            perception_n = channel_n * 3

        self.perception_n = perception_n
        self.fc0 = nn.Conv2d(perception_n, hidden_n, kernel_size=1)
        self.fc1 = nn.Conv2d(hidden_n, channel_n, kernel_size=1, bias=False)

        # Distill paper: zero-initialize final layer so initial state is identity ("do nothing")
        nn.init.zeros_(self.fc1.weight)

    @staticmethod
    def get_living_mask(x: torch.Tensor) -> torch.Tensor:
        alpha = x[:, 3:4, :, :]
        return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > 0.1

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernels if self.kernels.dtype == x.dtype else self.kernels.to(dtype=x.dtype)
        # Pad with zeros (standard Distill boundary condition)
        y = F.conv2d(x, k, padding=1, groups=self.channel_n)
        if self.isotropic:
            # y has 4*C channels interleaved as [ident, dx, dy, lap] per channel
            b, _, h, w = y.shape
            y = y.view(b, self.channel_n, 4, h, w)
            ident = y[:, :, 0]
            grad_mag = torch.sqrt(y[:, :, 1] ** 2 + y[:, :, 2] ** 2 + 1e-6)
            lap = y[:, :, 3]
            return torch.stack([ident, grad_mag, lap], dim=2).reshape(b, self.channel_n * 3, h, w)
        return y

    def step(self, x: torch.Tensor, fire_rate: float | None = None, step_size: float = 1.0) -> torch.Tensor:
        pre_life_mask = self.get_living_mask(x)

        y = self.perceive(x)
        dx = self.fc1(F.relu(self.fc0(y))) * step_size

        fr = self.fire_rate if fire_rate is None else fire_rate
        if fr < 1.0:
            update_mask = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) <= fr).to(x.dtype)
            x = x + dx * update_mask
        else:
            x = x + dx

        post_life_mask = self.get_living_mask(x)
        life_mask = (pre_life_mask & post_life_mask).to(x.dtype)
        return x * life_mask

    def forward(self, x: torch.Tensor, steps: int = 1, fire_rate: float | None = None) -> torch.Tensor:
        for _ in range(steps):
            x = self.step(x, fire_rate=fire_rate)
        return x


def find_seed_pos(target: torch.Tensor) -> tuple[int, int]:
    """Return (y, x) for the single seed pixel: center if foreground, else nearest pixel with alpha > 0.5."""
    alpha = target[0, 3]  # [H, W]
    h, w = alpha.shape
    cy, cx = h // 2, w // 2
    if float(alpha[cy, cx].item()) > 0.5:
        return cy, cx
    fg = torch.nonzero(alpha > 0.5, as_tuple=False)
    if len(fg) == 0:
        return cy, cx
    dists = (fg[:, 0] - cy) ** 2 + (fg[:, 1] - cx) ** 2
    best = fg[int(torch.argmin(dists).item())]
    return int(best[0].item()), int(best[1].item())


def make_seed(
    height: int,
    width: int,
    channel_n: int = 16,
    batch_size: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed_pos: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Create a grid of zeros with a single alive seed pixel (alpha=1, hidden=1)."""
    seed = torch.zeros(batch_size, channel_n, height, width, device=device, dtype=dtype)
    sy, sx = (height // 2, width // 2) if seed_pos is None else seed_pos
    seed[:, 3:, sy, sx] = 1.0
    return seed


def make_circle_masks(
    n: int,
    height: int,
    width: int,
    device: torch.device | str = "cpu",
    r_min: float = 0.15,
    r_max: float = 0.35,
) -> torch.Tensor:
    """Generate `n` random circular damage masks (1 = keep, 0 = erase)."""
    yy = torch.linspace(-1.0, 1.0, height, device=device).view(1, height, 1)
    xx = torch.linspace(-1.0, 1.0, width, device=device).view(1, 1, width)
    cx = torch.empty(n, 1, 1, device=device).uniform_(-0.5, 0.5)
    cy = torch.empty(n, 1, 1, device=device).uniform_(-0.5, 0.5)
    r = torch.empty(n, 1, 1, device=device).uniform_(r_min, r_max)
    dist_sq = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r**2)
    keep = (dist_sq > 1.0).float().unsqueeze(1)  # [n, 1, H, W]
    return keep


def to_rgb_display(x: torch.Tensor) -> torch.Tensor:
    """Convert premultiplied RGBA state tensor [..., 4+, H, W] to RGB [..., 3, H, W] over white."""
    rgb = x[..., :3, :, :]
    a = x[..., 3:4, :, :].clamp(0.0, 1.0)
    return (1.0 - a + rgb).clamp(0.0, 1.0)
