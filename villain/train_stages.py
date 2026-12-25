#!/usr/bin/env python3
"""D2 Curriculum Trainer: 5 adaptive stages for Doomsday Mode NCA.

Stage 1 starts from scratch (same GrowingNCA as nca/model.py: 16 channels, 128 hidden,
sample pool 1,024, batch 8, worst -> seed, best 3 damaged per batch).
Each subsequent stage fine-tunes from the previous stage's final checkpoint ("it adapts"):

  - Stage 1: holes only, ~10% of body removed, 8,000 steps
  - Stage 2: holes + slash, ~20%, +4,000 steps
  - Stage 3: holes + slash + half_cut, ~35%, +4,000 steps
  - Stage 4: holes + slash + half_cut + bomb, ~50%, +5,000 steps
  - Stage 5: all types incl. scramble, 50-70%, +6,000 steps

Saves checkpoints every 1,000 steps (Google Drive friendly) and supports seamless `--resume`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import trange

from nca.model import GrowingNCA, find_seed_pos, make_seed
from nca.train import load_target_rgba, render_gifs
from villain.damage import DamageType, apply_damage, sample_damage_mask


@dataclass(frozen=True)
class StageSpec:
    stage: int
    name: str
    damage_types: tuple[DamageType, ...]
    severity_min: float
    severity_max: float
    steps: int
    lr: float
    lr_decay_step: int
    description: str


STAGES: tuple[StageSpec, ...] = (
    StageSpec(1, "doomsday_stage1", ("holes",), 0.08, 0.14, 8000, 2e-3, 2500, "Holes only (~10% body)"),
    StageSpec(2, "doomsday_stage2", ("holes", "slash"), 0.16, 0.25, 4000, 8e-4, 2000, "Holes + slash (~20% body)"),
    StageSpec(3, "doomsday_stage3", ("holes", "slash", "half_cut"), 0.30, 0.42, 4000, 5e-4, 2000, "+ Half-cut (~35% body)"),
    StageSpec(4, "doomsday_stage4", ("holes", "slash", "half_cut", "bomb"), 0.45, 0.56, 5000, 4e-4, 2500, "+ Bomb (~50% body)"),
    StageSpec(5, "doomsday_stage5", ("holes", "slash", "half_cut", "bomb", "scramble"), 0.50, 0.70, 6000, 3e-4, 3000, "All incl. scramble (50-70% body)"),
)


def train_stage(
    spec: StageSpec,
    target: torch.Tensor,
    device: torch.device,
    ckpt_dir: Path,
    prev_ckpt: Path | None,
    batch_size: int = 8,
    pool_size: int = 1024,
    damage_n: int = 3,
    channel_n: int = 16,
    hidden_n: int = 128,
    fire_rate: float = 0.5,
    min_steps: int = 64,
    max_steps: int = 96,
    save_every: int = 1000,
    resume: bool = True,
    steps_override: int | None = None,
    use_compile: bool = False,
    seed: int = 42,
    no_tqdm: bool = False,
    render_media: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(seed + spec.stage)
    np.random.seed(seed + spec.stage)
    random.seed(seed + spec.stage)

    _, _, h, w = target.shape
    fg_mask = target[0, 3] > 0.1
    seed_pos = find_seed_pos(target)

    total_steps = steps_override if steps_override is not None else spec.steps
    decay_step = min(spec.lr_decay_step, max(1, total_steps // 2))

    model = GrowingNCA(channel_n=channel_n, hidden_n=hidden_n, fire_rate=fire_rate).to(device)
    if use_compile:
        model.step = torch.compile(model.step)

    optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[decay_step], gamma=0.1)

    seed_single = make_seed(h, w, channel_n, batch_size=1, device=device, seed_pos=seed_pos)
    pool = seed_single.repeat(pool_size, 1, 1, 1).clone()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / f"{spec.name}_latest.pt"
    final_ckpt = ckpt_dir / f"{spec.name}_final.pt"

    start_step = 0
    loss_log: list[float] = []

    if resume and final_ckpt.exists():
        f_data = torch.load(final_ckpt, map_location="cpu", weights_only=False)
        if int(f_data.get("step", 0)) >= total_steps:
            print(f"[Stage {spec.stage}] Already finished ({total_steps} steps) at {final_ckpt}; skipping.", flush=True)
            return {
                "stage": spec.stage,
                "name": spec.name,
                "steps": int(f_data["step"]),
                "checkpoint": final_ckpt.as_posix(),
                "skipped_existing": True,
            }

    if resume and latest_ckpt.exists():
        print(f"[Stage {spec.stage}] Resuming from {latest_ckpt}...", flush=True)
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        pool = ckpt["pool"].to(device=device, dtype=torch.float32)
        start_step = int(ckpt["step"])
        loss_log = list(ckpt.get("loss_log", []))
        print(f"  Resumed at step {start_step}/{total_steps}", flush=True)
    elif prev_ckpt is not None and prev_ckpt.exists():
        print(f"[Stage {spec.stage}] Adapting (fine-tuning) from {prev_ckpt}...", flush=True)
        prev = torch.load(prev_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(prev["model"])
        # Warm-start pool with grown states from the previous stage so adaptation starts immediately
        with torch.no_grad():
            grown = model(seed_single.clone(), steps=120)
            pool = grown.repeat(pool_size, 1, 1, 1).clone()

    t0 = time.perf_counter()
    pbar = trange(start_step, total_steps, desc=f"Doomsday S{spec.stage}", disable=no_tqdm)

    for step in pbar:
        batch_idx = np.random.choice(pool_size, size=batch_size, replace=False)
        x = pool[batch_idx].clone()

        with torch.no_grad():
            cur_loss = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(cur_loss, descending=True)
            batch_idx = batch_idx[order.cpu().numpy()]
            x = x[order]
            # Replace worst sample with a fresh single-pixel seed
            x[0] = seed_single[0]

            # Damage the best 3 samples in the batch using this stage's curriculum
            n_dmg = min(damage_n, batch_size - 1)
            for j in range(1, n_dmg + 1):
                dtype = random.choice(spec.damage_types)
                sev = random.uniform(spec.severity_min, spec.severity_max)
                mask = sample_damage_mask(dtype, 1, h, w, severity=sev, fg_mask=fg_mask, device=device)
                x[-j : len(x) - j + 1] = apply_damage(x[-j : len(x) - j + 1], mask, dtype)

        n_steps = random.randint(min_steps, max_steps)
        optimizer.zero_grad(set_to_none=True)
        x_out = model(x, steps=n_steps)
        loss = ((x_out[:, :4] - target) ** 2).mean()
        loss.backward()

        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(p.grad.norm() + 1e-8)

        optimizer.step()
        scheduler.step()

        pool[batch_idx] = x_out.detach()
        loss_val = float(loss.item())
        loss_log.append(loss_val)

        if (step + 1) % 200 == 0 or step == total_steps - 1:
            elapsed = time.perf_counter() - t0
            sps = (step + 1 - start_step) / max(elapsed, 1e-6)
            pbar.set_postfix(loss=f"{loss_val:.5f}", sps=f"{sps:.1f}")
            if no_tqdm and ((step + 1) % 500 == 0 or step == total_steps - 1):
                print(
                    f"  [S{spec.stage}] step {step + 1}/{total_steps} | loss={loss_val:.5f} | {sps:.2f} steps/s",
                    flush=True,
                )

        if save_every > 0 and (step + 1) % save_every == 0:
            cfg = {
                "stage": spec.stage,
                "name": spec.name,
                "size": h,
                "channel_n": channel_n,
                "hidden_n": hidden_n,
                "fire_rate": fire_rate,
                "seed_pos": list(seed_pos),
                "damage_types": list(spec.damage_types),
                "severity_range": [spec.severity_min, spec.severity_max],
            }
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

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    steps_done = max(1, total_steps - start_step)
    sps = steps_done / max(total_time, 1e-6)

    cfg = {
        "stage": spec.stage,
        "name": spec.name,
        "size": h,
        "channel_n": channel_n,
        "hidden_n": hidden_n,
        "fire_rate": fire_rate,
        "seed_pos": list(seed_pos),
        "damage_types": list(spec.damage_types),
        "severity_range": [spec.severity_min, spec.severity_max],
        "description": spec.description,
    }
    torch.save({"step": total_steps, "model": model.state_dict(), "loss_log": loss_log, "config": cfg}, final_ckpt)
    torch.save(
        {
            "step": total_steps,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "pool": pool.detach().to(device="cpu", dtype=torch.float16),
            "loss_log": loss_log,
            "config": cfg,
        },
        latest_ckpt,
    )

    growth_gif, regrowth_gif = "", ""
    if render_media:
        g_path, r_path = render_gifs(model, target, Path("media") / spec.name, device=device, scale=4)
        growth_gif, regrowth_gif = g_path.as_posix(), r_path.as_posix()

    return {
        "stage": spec.stage,
        "name": spec.name,
        "description": spec.description,
        "damage_types": list(spec.damage_types),
        "severity_range": [spec.severity_min, spec.severity_max],
        "size": f"{h}x{w}",
        "steps": total_steps,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "train_time_s": round(total_time, 2),
        "steps_per_sec": round(sps, 2),
        "final_train_loss": round(float(np.mean(loss_log[-50:])) if loss_log else 0.0, 6),
        "checkpoint": final_ckpt.as_posix(),
        "growth_gif": growth_gif,
        "regrowth_gif": regrowth_gif,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train all 5 Doomsday Mode curriculum stages.")
    p.add_argument("--target", type=str, default="data/targets/doomsday_64.png")
    p.add_argument("--size", type=int, default=64, help="64 (main) or 48 (fast test)")
    p.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=1024)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/doomsday"))
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--steps-override", type=int, default=None, help="Override steps per stage for quick smoke tests")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-gifs", action="store_true")
    p.add_argument("--no-tqdm", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = load_target_rgba(args.target, size=args.size, pad=0).to(device)

    results = []
    prev_ckpt: Path | None = None
    for spec in STAGES:
        if spec.stage > 1:
            cand = args.checkpoint_dir / f"doomsday_stage{spec.stage - 1}_final.pt"
            if cand.exists():
                prev_ckpt = cand
        if spec.stage not in args.stages:
            continue
        res = train_stage(
            spec=spec,
            target=target,
            device=device,
            ckpt_dir=args.checkpoint_dir,
            prev_ckpt=prev_ckpt,
            batch_size=args.batch_size,
            pool_size=args.pool_size,
            save_every=args.save_every,
            resume=not args.no_resume,
            steps_override=args.steps_override,
            use_compile=args.compile,
            no_tqdm=args.no_tqdm,
            render_media=not args.no_gifs,
        )
        results.append(res)
        prev_ckpt = args.checkpoint_dir / f"{spec.name}_final.pt"
        Path("experiments/doomsday_train_log.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
