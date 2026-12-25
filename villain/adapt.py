#!/usr/bin/env python3
"""D6 Stretch — "Learns What Killed It": fine-tune a Doomsday stage on a player's own attack masks.

Loads the JSON file downloaded from `web/doomsday.html` (containing exact attack masks +
weapon types from the player's rounds), measures BEFORE recovery on those exact player attacks,
fine-tunes the checkpoint for 1,000-2,000 steps mixing the player's attacks into the damage batch,
measures AFTER recovery, logs the delta, and re-exports as `doomsday_stage{N+1}.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from nca.export import export_checkpoint_to_dict
from nca.model import GrowingNCA, find_seed_pos, make_seed
from nca.train import load_target_rgba
from villain.damage import apply_damage


def load_player_attacks(attacks_json: Path, height: int, width: int, device: torch.device) -> list[tuple[torch.Tensor, str]]:
    """Parse attack masks exported by web/doomsday.html into [(mask [1,1,H,W], mode)]."""
    raw = json.loads(attacks_json.read_text(encoding="utf-8"))
    rounds = raw.get("rounds", raw if isinstance(raw, list) else [])
    parsed: list[tuple[torch.Tensor, str]] = []
    for entry in rounds:
        grid = np.asarray(entry["mask"], dtype=np.float32)
        t = torch.from_numpy(grid).to(device)
        if t.shape != (height, width):
            t = torch.nn.functional.interpolate(
                t.unsqueeze(0).unsqueeze(0), size=(height, width), mode="nearest"
            )[0, 0]
        mask = (t > 0.5).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        mode = "scramble" if entry.get("has_scramble") else "erase"
        if mask.any():
            parsed.append((mask, mode))
    return parsed


@torch.no_grad()
def eval_on_player_attacks(
    model: GrowingNCA,
    target: torch.Tensor,
    attacks: list[tuple[torch.Tensor, str]],
    device: torch.device,
    heal_steps: int = 200,
) -> float:
    model.eval()
    _, _, h, w = target.shape
    fg_mask = target[0, 3] > 0.1
    seed_pos = find_seed_pos(target)
    base = model(make_seed(h, w, model.channel_n, 1, device, seed_pos=seed_pos), steps=200)
    scores = []
    for mask, mode in attacks:
        dtype = "scramble" if mode == "scramble" else "bomb"
        x_dmg = apply_damage(base.clone(), mask, dtype)
        x_heal = model(x_dmg, steps=heal_steps)
        rmse = torch.sqrt(((x_heal[0, :4] - target[0]) ** 2).mean(dim=0))
        hit_fg = mask[0, 0] & fg_mask
        if hit_fg.any():
            scores.append(float((rmse[hit_fg] <= 0.15).float().mean().item() * 100.0))
    return round(float(np.mean(scores)) if scores else 100.0, 2)


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune Doomsday NCA on a player's own recorded attack masks.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Current stage .pt checkpoint")
    p.add_argument("--attacks", type=Path, required=True, help="Player attacks JSON exported from web/doomsday.html")
    p.add_argument("--target", type=str, default="data/targets/doomsday_64.png")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--out-name", type=str, default="doomsday_stage6_adapted")
    p.add_argument("--out-dir", type=Path, default=Path("web/models"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = load_target_rgba(args.target, size=args.size, pad=0).to(device)
    _, _, h, w = target.shape
    seed_pos = find_seed_pos(target)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = GrowingNCA(
        channel_n=int(cfg.get("channel_n", 16)),
        hidden_n=int(cfg.get("hidden_n", 128)),
        fire_rate=float(cfg.get("fire_rate", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model"])

    attacks = load_player_attacks(args.attacks, h, w, device)
    if not attacks:
        raise ValueError(f"No non-empty attack masks found in {args.attacks}")

    before_rec = eval_on_player_attacks(model, target, attacks, device)
    print(f"BEFORE adaptation — recovery on player's {len(attacks)} attack(s): {before_rec:.2f}%", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    seed_single = make_seed(h, w, model.channel_n, 1, device, seed_pos=seed_pos)
    with torch.no_grad():
        grown = model(seed_single.clone(), steps=150)
        pool = grown.repeat(256, 1, 1, 1).clone()

    t0 = time.perf_counter()
    model.train()
    for step in trange(args.steps, desc=f"Adapting[{args.out_name}]"):
        idx = np.random.choice(len(pool), size=8, replace=False)
        x = pool[idx].clone()
        with torch.no_grad():
            cur_loss = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(cur_loss, descending=True)
            idx = idx[order.cpu().numpy()]
            x = x[order]
            x[0] = seed_single[0]
            # Apply the player's exact attack masks to the 3 best samples
            for j in range(1, 4):
                mask, mode = random.choice(attacks)
                dtype = "scramble" if mode == "scramble" else "bomb"
                x[-j : len(x) - j + 1] = apply_damage(x[-j : len(x) - j + 1], mask, dtype)

        optimizer.zero_grad(set_to_none=True)
        x_out = model(x, steps=random.randint(64, 96))
        loss = ((x_out[:, :4] - target) ** 2).mean()
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(param.grad.norm() + 1e-8)
        optimizer.step()
        pool[idx] = x_out.detach()

    after_rec = eval_on_player_attacks(model, target, attacks, device)
    elapsed = time.perf_counter() - t0
    print(f"AFTER adaptation ({args.steps} steps, {elapsed:.1f}s) — recovery: {after_rec:.2f}% (Δ {after_rec - before_rec:+.2f}%)", flush=True)

    out_ckpt = args.checkpoint.parent / f"{args.out_name}_final.pt"
    new_cfg = dict(cfg)
    new_cfg["name"] = args.out_name
    new_cfg["stage"] = int(cfg.get("stage", 5)) + 1
    new_cfg["seed_pos"] = list(seed_pos)
    torch.save({"step": int(ckpt.get("step", 0)) + args.steps, "model": model.state_dict(), "config": new_cfg}, out_ckpt)

    exported = export_checkpoint_to_dict(out_ckpt)
    exported["name"] = args.out_name
    exported["before_recovery_pct"] = before_rec
    exported["after_recovery_pct"] = after_rec
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{args.out_name}.json"
    out_json.write_text(json.dumps(exported, separators=(",", ":")), encoding="utf-8")
    print(f"Exported adapted villain -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
