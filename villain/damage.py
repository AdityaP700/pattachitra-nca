"""D1 Damage Library for Doomsday Mode NCA.

Every damage generator returns a boolean mask of shape `[N, 1, H, W]` where:
  - `True`  = damaged / affected cell
  - `False` = untouched cell

And `apply_damage(x, mask, mode)` either zeroes out affected cells (`mode="erase"`)
or randomises cell states in the affected region (`mode="scramble"`).

All damage types are calibrated to remove/corrupt approximately `severity` (e.g. 0.10..0.70)
of the target's alive foreground body when `fg_mask` is supplied.
"""

from __future__ import annotations

import math
import random
from typing import Literal

import torch

DamageType = Literal["holes", "slash", "half_cut", "bomb", "scramble"]
ALL_DAMAGE_TYPES: tuple[DamageType, ...] = ("holes", "slash", "half_cut", "bomb", "scramble")


def _grid_coords(height: int, width: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    yy = torch.linspace(-1.0, 1.0, height, device=device).view(height, 1).expand(height, width)
    xx = torch.linspace(-1.0, 1.0, width, device=device).view(1, width).expand(height, width)
    return yy, xx


def _sample_fg_center(fg_mask: torch.Tensor | None, height: int, width: int, device: torch.device | str) -> tuple[float, float]:
    """Sample a random (cy, cx) in [-1, 1] biased toward foreground cells if available."""
    if fg_mask is not None and fg_mask.any():
        coords = torch.nonzero(fg_mask, as_tuple=False)
        idx = random.randrange(len(coords))
        y, x = int(coords[idx, 0].item()), int(coords[idx, 1].item())
        cy = (y / max(height - 1, 1)) * 2.0 - 1.0
        cx = (x / max(width - 1, 1)) * 2.0 - 1.0
        return cy, cx
    return random.uniform(-0.55, 0.55), random.uniform(-0.55, 0.55)


def mask_holes(
    n: int,
    height: int,
    width: int,
    severity: float = 0.20,
    k_range: tuple[int, int] = (2, 5),
    fg_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """k random circular holes calibrated to hit ~`severity` of the foreground body."""
    yy, xx = _grid_coords(height, width, device)
    fg_area = float(fg_mask.float().mean().item()) if fg_mask is not None else 0.45
    # Area of k circles in [-1,1]^2 (total area 4): k * pi * r^2 ~= 4 * fg_area * severity
    masks = torch.zeros(n, 1, height, width, dtype=torch.bool, device=device)
    for i in range(n):
        k = random.randint(k_range[0], k_range[1])
        r = math.sqrt(max(1e-4, (4.0 * fg_area * severity * 1.15) / (k * math.pi)))
        r = max(0.06, min(0.55, r))
        m = torch.zeros(height, width, dtype=torch.bool, device=device)
        for _ in range(k):
            cy, cx = _sample_fg_center(fg_mask, height, width, device)
            r_j = r * random.uniform(0.75, 1.25)
            m |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_j**2)
        masks[i, 0] = m
    return masks


def mask_slash(
    n: int,
    height: int,
    width: int,
    severity: float = 0.25,
    num_lines: tuple[int, int] = (1, 2),
    fg_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Thick random diagonal/straight slash line(s) across the body."""
    yy, xx = _grid_coords(height, width, device)
    masks = torch.zeros(n, 1, height, width, dtype=torch.bool, device=device)
    for i in range(n):
        k = random.randint(num_lines[0], num_lines[1])
        # Half-width calibrated to severity (in normalized [-1, 1] coords)
        half_w = max(0.045, min(0.42, (severity * 0.62) / max(k**0.7, 1.0)))
        m = torch.zeros(height, width, dtype=torch.bool, device=device)
        for _ in range(k):
            cy, cx = _sample_fg_center(fg_mask, height, width, device)
            theta = random.uniform(0.0, math.pi)
            nx, ny = math.cos(theta), math.sin(theta)
            dist = torch.abs((xx - cx) * nx + (yy - cy) * ny)
            m |= dist <= half_w
        masks[i, 0] = m
    return masks


def mask_half_cut(
    n: int,
    height: int,
    width: int,
    severity: float = 0.45,
    fg_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Remove a random half-plane shifted to cut approximately `severity` of the foreground."""
    yy, xx = _grid_coords(height, width, device)
    masks = torch.zeros(n, 1, height, width, dtype=torch.bool, device=device)
    fg_bool = fg_mask.to(device=device, dtype=torch.bool) if fg_mask is not None else None
    for i in range(n):
        theta = random.uniform(0.0, 2.0 * math.pi)
        proj = xx * math.cos(theta) + yy * math.sin(theta)
        if fg_bool is not None and fg_bool.any():
            fg_proj = proj[fg_bool]
            q = max(0.05, min(0.95, 1.0 - severity))
            thresh = float(torch.quantile(fg_proj, q).item())
        else:
            # Map severity 0.5 -> 0.0, 0.3 -> +0.25, 0.7 -> -0.25
            thresh = (0.5 - severity) * 1.1
        masks[i, 0] = proj >= thresh
    return masks


def mask_bomb(
    n: int,
    height: int,
    width: int,
    severity: float = 0.50,
    fg_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Single large circular blast centered on the body."""
    yy, xx = _grid_coords(height, width, device)
    masks = torch.zeros(n, 1, height, width, dtype=torch.bool, device=device)
    fg_bool = fg_mask.to(device=device, dtype=torch.bool) if fg_mask is not None else None
    for i in range(n):
        cy, cx = _sample_fg_center(fg_bool, height, width, device)
        dists = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        if fg_bool is not None and fg_bool.any():
            fg_d = dists[fg_bool]
            q = max(0.05, min(0.95, severity))
            r = float(torch.quantile(fg_d, q).item())
        else:
            r = math.sqrt(max(0.02, severity * 0.65))
        masks[i, 0] = dists <= r
    return masks


def mask_scramble(
    n: int,
    height: int,
    width: int,
    severity: float = 0.50,
    fg_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Region mask for state scrambling (bomb/patch shape)."""
    return mask_bomb(n, height, width, severity=severity, fg_mask=fg_mask, device=device)


def sample_damage_mask(
    damage_type: DamageType,
    n: int,
    height: int,
    width: int,
    severity: float,
    fg_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Dispatch helper returning a `[N, 1, H, W]` boolean damage mask."""
    if damage_type == "holes":
        return mask_holes(n, height, width, severity=severity, fg_mask=fg_mask, device=device)
    if damage_type == "slash":
        return mask_slash(n, height, width, severity=severity, fg_mask=fg_mask, device=device)
    if damage_type == "half_cut":
        return mask_half_cut(n, height, width, severity=severity, fg_mask=fg_mask, device=device)
    if damage_type == "bomb":
        return mask_bomb(n, height, width, severity=severity, fg_mask=fg_mask, device=device)
    if damage_type == "scramble":
        return mask_scramble(n, height, width, severity=severity, fg_mask=fg_mask, device=device)
    raise ValueError(f"Unknown damage_type: {damage_type!r}")


def apply_damage(
    x: torch.Tensor,
    damage_mask: torch.Tensor,
    damage_type: DamageType,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """Apply damage mask `[N, 1, H, W]` (True = hit) to state tensor `[N, C, H, W]`.

    - `scramble`: replaces affected cell states with uniform/Gaussian corrupted values
      (adversarial perturbation, keeping cells alive so the NCA must overwrite corrupted state).
    - all other types: zeroes out all channels in the affected region.
    """
    m = damage_mask.to(device=x.device, dtype=torch.bool)
    if damage_type == "scramble":
        noise = torch.empty_like(x).uniform_(-noise_scale, noise_scale)
        # Keep alpha in [0, 1] so scrambled cells look visibly glitched & remain active
        noise[:, 3:4] = torch.empty_like(x[:, 3:4]).uniform_(0.2, 1.0)
        return torch.where(m, noise, x)
    return x * (~m).to(x.dtype)
