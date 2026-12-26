#!/usr/bin/env python3
"""M2 Trainer for 'The Inevitable': crowd-tough, killable-but-resilient NCA boss.

Features:
- Reuses `nca.model.GrowingNCA` (16 channels, Sobel perception, ~8.3k params, fire_rate=0.5).
- Progressive damage curriculum: holes, slash, half_cut, bomb, scramble + **crowd_pressure**
  (small random circles erased across successive rollout steps, mimicking live multiplayer clicks).
- Permanent death: alive mask (`alpha > 0.1` after 3x3 max-pool) with zero hidden respawn.
- Exports `boss_<id>_v<night>.json` usable by both the FastAPI server and browser.
- Reports recovery % after 30%/50%/70% damage and steps needed to recover past 85%.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import trange

from nca.export import export_checkpoint_to_dict
from nca.model import GrowingNCA, find_seed_pos, make_seed
from nca.train import load_target_rgba
from villain.damage import apply_damage, sample_damage_mask


def apply_crowd_hit(x: torch.Tensor, fg_mask: torch.Tensor, radius_px: float = 3.0) -> torch.Tensor:
    """Erase one small random circle on the foreground (simulating a single player click)."""
    b, _, h, w = x.shape
    coords = torch.nonzero(fg_mask, as_tuple=False)
    if len(coords) == 0:
        return x
    yy = torch.arange(h, device=x.device, dtype=torch.float32).view(h, 1)
    xx = torch.arange(w, device=x.device, dtype=torch.float32).view(1, w)
    out = x.clone()
    r2 = radius_px * radius_px
    for i in range(b):
        cy, cx = coords[random.randrange(len(coords))]
        hit = ((yy - cy.float()) ** 2 + (xx - cx.float()) ** 2) <= r2
        out[i, :, hit] = 0.0
    return out


@torch.no_grad()
def evaluate_boss(
    model: GrowingNCA,
    target: torch.Tensor,
    device: torch.device,
    trials: int = 20,
) -> dict[str, Any]:
    """Measure recovery % after 30/50/70% damage and steps needed to reach 85% recovery."""
    model.eval()
    _, _, h, w = target.shape
    t = target.to(device)
    fg_mask = t[0, 3] > 0.1
    seed_pos = find_seed_pos(t)
    base = model(make_seed(h, w, model.channel_n, 1, device, seed_pos=seed_pos), steps=200)
    clean_loss = float(((base[:, :4] - t) ** 2).mean().item())
    healthy_alive = int((base[0, 3] > 0.1).sum().item())

    # Verify permanent death: all-zero grid stays all-zero after 100 steps
    dead_check = model(torch.zeros_like(base), steps=100)
    permanent_death_ok = int((dead_check[0, 3] > 0.1).sum().item()) == 0

    report: dict[str, Any] = {
        "clean_loss_200": round(clean_loss, 6),
        "healthy_alive_cells": healthy_alive,
        "permanent_death_verified": permanent_death_ok,
        "severities": {},
    }
    for sev in (0.30, 0.50, 0.70):
        x = base.repeat(trials, 1, 1, 1)
        masks = sample_damage_mask("bomb", trials, h, w, severity=sev, fg_mask=fg_mask, device=device)
        x = apply_damage(x, masks, "bomb")
        steps_to_85 = None
        for step in range(1, 201):
            x = model.step(x)
            if steps_to_85 is None and step % 5 == 0:
                rmse = torch.sqrt(((x[:, :4] - t) ** 2).mean(dim=1))
                recs = []
                for i in range(trials):
                    hit_fg = masks[i, 0] & fg_mask
                    if hit_fg.any():
                        recs.append(float((rmse[i][hit_fg] <= 0.15).float().mean().item() * 100.0))
                if recs and float(np.mean(recs)) >= 85.0:
                    steps_to_85 = step
        rmse = torch.sqrt(((x[:, :4] - t) ** 2).mean(dim=1))
        final_recs = []
        for i in range(trials):
            hit_fg = masks[i, 0] & fg_mask
            if hit_fg.any():
                final_recs.append(float((rmse[i][hit_fg] <= 0.15).float().mean().item() * 100.0))
        report["severities"][f"{int(sev * 100)}%"] = {
            "recovery_pct_200": round(float(np.mean(final_recs)) if final_recs else 100.0, 2),
            "steps_to_85pct": steps_to_85,
        }
    return report


def train_boss(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    target = load_target_rgba(args.target, size=args.size, pad=0).to(device)
    _, _, h, w = target.shape
    fg_mask = target[0, 3] > 0.1
    seed_pos = find_seed_pos(target)

    model = GrowingNCA(channel_n=16, hidden_n=128, fire_rate=0.5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(args.steps * 0.45), int(args.steps * 0.80)], gamma=0.3
    )

    seed_single = make_seed(h, w, 16, 1, device, seed_pos=seed_pos)
    # Keep sample pool in CPU RAM so 6 GB GPUs never OOM at 64x64; only active batch moves to GPU
    pool = seed_single.cpu().repeat(args.pool_size, 1, 1, 1).clone()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = f"boss_{args.boss_id}_v{args.night}"
    latest_ckpt = ckpt_dir / f"{tag}_latest.pt"
    final_ckpt = ckpt_dir / f"{tag}_final.pt"

    start_step = 0
    loss_log: list[float] = []
    if args.resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        pool = ck["pool"].to(device="cpu", dtype=torch.float32)
        start_step = int(ck["step"])
        loss_log = list(ck.get("loss_log", []))
        print(f"Resumed {tag} at step {start_step}/{args.steps}", flush=True)

    t0 = time.perf_counter()
    pbar = trange(start_step, args.steps, desc=f"Boss[{tag}]", disable=args.no_tqdm)
    for step in pbar:
        frac = step / max(1, args.steps)
        idx = np.random.choice(args.pool_size, size=args.batch_size, replace=False)
        x = pool[idx].to(device=device, dtype=torch.float32)

        with torch.no_grad():
            cur_loss = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(cur_loss, descending=True)
            idx = idx[order.cpu().numpy()]
            x = x[order]
            x[0] = seed_single[0]

            # Progressive curriculum across training fraction
            if frac < 0.25:
                dtypes, sev_lo, sev_hi = ("holes",), 0.10, 0.20
            elif frac < 0.50:
                dtypes, sev_lo, sev_hi = ("holes", "slash", "half_cut"), 0.20, 0.40
            else:
                dtypes, sev_lo, sev_hi = ("holes", "slash", "half_cut", "bomb", "scramble"), 0.35, 0.65

            for j in range(1, 4):
                dt = random.choice(dtypes)
                sev = random.uniform(sev_lo, sev_hi)
                m = sample_damage_mask(dt, 1, h, w, severity=sev, fg_mask=fg_mask, device=device)
                x[-j : len(x) - j + 1] = apply_damage(x[-j : len(x) - j + 1], m, dt)

        n_steps = random.randint(64, 96)
        optimizer.zero_grad(set_to_none=True)

        # Crowd pressure: apply small random clicks mid-rollout on the top-2 healthiest samples
        x_cur = x
        crowd_active = frac >= 0.30
        for s_i in range(n_steps):
            x_cur = model.step(x_cur)
            if crowd_active and s_i in (16, 32, 48):
                # Apply crowd clicks without breaking autograd version counters
                hit_tail = apply_crowd_hit(x_cur[-2:].detach(), fg_mask, radius_px=max(2.0, h * 0.045))
                x_cur = torch.cat([x_cur[:-2], hit_tail], dim=0)

        loss = ((x_cur[:, :4] - target) ** 2).mean()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(p.grad.norm() + 1e-8)
        optimizer.step()
        scheduler.step()

        pool[idx] = x_cur.detach().cpu()
        lv = float(loss.item())
        loss_log.append(lv)

        if (step + 1) % 250 == 0 or step == args.steps - 1:
            sps = (step + 1 - start_step) / max(time.perf_counter() - t0, 1e-6)
            pbar.set_postfix(loss=f"{lv:.5f}", sps=f"{sps:.1f}")
            if args.no_tqdm:
                print(f"  [{tag}] step {step + 1}/{args.steps} | loss={lv:.5f} | {sps:.2f} steps/s", flush=True)

        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            cfg = {"boss_id": args.boss_id, "night": args.night, "size": h, "seed_pos": list(seed_pos)}
            torch.save(
                {
                    "step": step + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "pool": pool.detach().to(device="cpu", dtype=torch.float16),
                    "loss_log": loss_log,
                    "config": cfg,
                },
                latest_ckpt,
            )

    elapsed = time.perf_counter() - t0
    eval_report = evaluate_boss(model, target, device)

    cfg = {
        "boss_id": args.boss_id,
        "night": args.night,
        "size": h,
        "channel_n": 16,
        "hidden_n": 128,
        "fire_rate": 0.5,
        "seed_pos": list(seed_pos),
        "healthy_alive_cells": eval_report["healthy_alive_cells"],
    }
    torch.save({"step": args.steps, "model": model.state_dict(), "loss_log": loss_log, "config": cfg}, final_ckpt)

    out_dir = Path(args.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = export_checkpoint_to_dict(final_ckpt)
    exported.update(
        {
            "boss_id": args.boss_id,
            "night": args.night,
            "healthy_alive_cells": eval_report["healthy_alive_cells"],
            "learned_from_players": 0,
            "learned_from_hits": 0,
            "eval": eval_report,
        }
    )
    export_path = out_dir / f"{tag}.json"
    export_path.write_text(json.dumps(exported, separators=(",", ":")), encoding="utf-8")

    summary = {
        "tag": tag,
        "steps": args.steps,
        "size": f"{h}x{w}",
        "train_time_s": round(elapsed, 2),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "export_json": export_path.as_posix(),
        **eval_report,
    }
    print("\n" + json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Train a crowd-tough boss for The Inevitable.")
    p.add_argument("--target", type=str, default="assets/bosses/boss_seed_1.png")
    p.add_argument("--boss-id", type=int, default=1)
    p.add_argument("--night", type=int, default=0)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints/inevitable")
    p.add_argument("--export-dir", type=str, default="server/models")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-tqdm", action="store_true")
    train_boss(p.parse_args())


if __name__ == "__main__":
    main()
