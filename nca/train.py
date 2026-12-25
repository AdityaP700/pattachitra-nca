#!/usr/bin/env python3
"""Train, checkpoint/resume, evaluate, and render GIFs for Growing NCA models.

Supports:
- Baseline Distill Growing NCA (sample pool 1024, batch 8, worst->seed, 3 damaged per batch)
- Per-parameter gradient normalization & LR decay (2e-3 -> 2e-4)
- Checkpoint every N steps (default 1000) & seamless resume across Colab restarts
- M4 optimization flags: --bf16, --channels-last, --compile, --channel-n, --hidden-n, --isotropic
- M5 metrics: loss@200, % pixels recovered after 30% cut, stability (loss@1000 vs loss@200)
- Growth (0-300 steps) and regrowth-after-cut GIF rendering
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import requests
import torch
from PIL import Image
from tqdm import trange

from nca.model import GrowingNCA, find_seed_pos, make_circle_masks, make_seed, to_rgb_display

DISTILL_EMOJI_URL = (
    "https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72/1f98e.png"
)


def load_target_rgba(target_arg: str, size: int = 56, pad: int = 0) -> torch.Tensor:
    """Load premultiplied RGBA target tensor [1, 4, H, W] in [0, 1]."""
    if target_arg == "emoji":
        cache_path = Path("data/targets/_verify_emoji_40.png")
        if not cache_path.exists():
            resp = requests.get(DISTILL_EMOJI_URL, timeout=20)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (size + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
            canvas.paste(img, ((canvas.width - img.width) // 2, (canvas.height - img.height) // 2))
            arr = np.asarray(canvas, dtype=np.float32) / 255.0
            arr[..., :3] *= arr[..., 3:4]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(np.round(arr * 255), 0, 255).astype(np.uint8), "RGBA").save(cache_path)
        img = Image.open(cache_path).convert("RGBA")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Already premultiplied
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    path = Path(target_arg)
    if not path.exists():
        # Try resolving as motif name inside data/targets/
        cand = Path("data/targets") / f"{target_arg}_{size}.png"
        if cand.exists():
            path = cand
        else:
            cand2 = Path("data/targets") / f"{target_arg}.png"
            if cand2.exists():
                path = cand2
            else:
                raise FileNotFoundError(f"Could not find target {target_arg!r}")

    img = Image.open(path).convert("RGBA")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    if pad > 0:
        canvas = Image.new("RGBA", (size + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
        canvas.paste(img, (pad, pad))
        img = canvas
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # data/targets PNGs are already premultiplied; ensure rgb <= alpha for numerical safety
    arr[..., :3] = np.minimum(arr[..., :3], arr[..., 3:4])
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def evaluate_model(
    model: GrowingNCA,
    target: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Compute M5 metrics:
    (a) loss_200: RGBA MSE after 200 growth steps from a single seed
    (b) recovery_pct: % of damaged foreground pixels recovered within 100 steps after cutting 30%
    (c) loss_1000: RGBA MSE at step 1,000 and stability_ratio = loss_1000 / loss_200
    """
    model.eval()
    _, _, h, w = target.shape
    t = target.to(device)
    seed_pos = find_seed_pos(t)
    x = make_seed(h, w, model.channel_n, batch_size=1, device=device, seed_pos=seed_pos)

    # Grow 200 steps
    x200 = model(x, steps=200)
    loss_200 = float(((x200[:, :4] - t) ** 2).mean().item())

    # Stability: continue to 1000 steps
    x1000 = model(x200.clone(), steps=800)
    loss_1000 = float(((x1000[:, :4] - t) ** 2).mean().item())
    stability_ratio = loss_1000 / max(loss_200, 1e-9)

    # Damage test: cut ~30% of alive foreground pixels via a centered/offset circle
    fg_mask = (t[0, 3] > 0.1)  # [H, W]
    fg_count = int(fg_mask.sum().item())
    # Find circle radius that removes ~30% of foreground pixels
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    fg_coords = torch.nonzero(fg_mask, as_tuple=False).float()
    if len(fg_coords) > 0:
        cy, cx = fg_coords.mean(dim=0)
        # Offset slightly so cut hits a salient region
        cy = cy - 0.08 * h
        cx = cx + 0.08 * w
        dists = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        fg_dists = dists[fg_mask]
        k = max(1, int(round(0.30 * fg_count)))
        radius = float(torch.kthvalue(fg_dists, min(k, len(fg_dists))).values.item())
        cut_mask = (dists <= radius)  # True = cut
    else:
        cut_mask = torch.zeros(h, w, dtype=torch.bool, device=device)

    damaged = x200.clone()
    damaged[:, :, cut_mask] = 0.0
    healed = model(damaged, steps=100)

    damaged_fg = cut_mask & fg_mask
    if damaged_fg.any():
        # Pixel is "recovered" if per-pixel RGBA L2 error <= 0.15 (visually faithful)
        err = torch.sqrt(((healed[0, :4] - t[0]) ** 2).mean(dim=0))
        recovered = (err[damaged_fg] <= 0.15).float().mean().item() * 100.0
        post_cut_loss = float(((healed[:, :4] - t) ** 2).mean().item())
    else:
        recovered = 100.0
        post_cut_loss = loss_200

    return {
        "loss_200": round(loss_200, 6),
        "loss_1000": round(loss_1000, 6),
        "stability_ratio": round(stability_ratio, 4),
        "recovery_pct": round(recovered, 2),
        "post_cut_loss_100": round(post_cut_loss, 6),
    }


@torch.no_grad()
def render_gifs(
    model: GrowingNCA,
    target: torch.Tensor,
    out_prefix: Path,
    device: torch.device,
    scale: int = 4,
) -> tuple[Path, Path]:
    """Render growth (0-300 steps) and regrowth-after-cut GIFs (<10 MB each)."""
    model.eval()
    _, _, h, w = target.shape
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    def frame_from_state(s: torch.Tensor) -> np.ndarray:
        rgb = to_rgb_display(s)[0].permute(1, 2, 0).cpu().numpy()
        u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, "RGB").resize((w * scale, h * scale), Image.Resampling.NEAREST)
        return np.asarray(im)

    # 1. Growth GIF: 0 -> 300 steps (capture every 3 steps = 100 frames)
    seed_pos = find_seed_pos(target)
    x = make_seed(h, w, model.channel_n, batch_size=1, device=device, seed_pos=seed_pos)
    growth_frames = [frame_from_state(x)]
    for step in range(1, 301):
        x = model.step(x)
        if step % 3 == 0:
            growth_frames.append(frame_from_state(x))
    # Hold final frame briefly
    growth_frames.extend([growth_frames[-1]] * 12)
    growth_path = out_prefix.with_name(f"{out_prefix.name}_growth.gif")
    imageio.mimsave(growth_path, growth_frames, fps=24, loop=0)

    # 2. Regrowth GIF: start from grown state (step 150), make 2 dramatic cuts, heal 150 steps
    x_grown = make_seed(h, w, model.channel_n, batch_size=1, device=device, seed_pos=seed_pos)
    x_grown = model(x_grown, steps=150)
    regrowth_frames = [frame_from_state(x_grown)] * 10

    # Cut 1: circular bite (~30% of motif)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    cut1 = ((xx - 0.15) ** 2 + (yy + 0.10) ** 2) <= (0.42**2)
    x_cut = x_grown.clone()
    x_cut[:, :, cut1] = 0.0
    regrowth_frames.extend([frame_from_state(x_cut)] * 6)
    for step in range(1, 141):
        x_cut = model.step(x_cut)
        if step % 2 == 0:
            regrowth_frames.append(frame_from_state(x_cut))
    regrowth_frames.extend([regrowth_frames[-1]] * 10)

    # Cut 2: horizontal slice across bottom-left
    cut2 = (xx < 0.05) & (yy > -0.15)
    x_cut[:, :, cut2] = 0.0
    regrowth_frames.extend([frame_from_state(x_cut)] * 6)
    for step in range(1, 141):
        x_cut = model.step(x_cut)
        if step % 2 == 0:
            regrowth_frames.append(frame_from_state(x_cut))
    regrowth_frames.extend([regrowth_frames[-1]] * 12)

    regrowth_path = out_prefix.with_name(f"{out_prefix.name}_regrowth.gif")
    imageio.mimsave(regrowth_path, regrowth_frames, fps=24, loop=0)
    return growth_path, regrowth_path


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    target = load_target_rgba(args.target, size=args.size, pad=args.pad).to(device)
    _, _, h, w = target.shape

    model = GrowingNCA(
        channel_n=args.channel_n,
        hidden_n=args.hidden_n,
        fire_rate=args.fire_rate,
        isotropic=args.isotropic,
    ).to(device)

    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        target = target.to(memory_format=torch.channels_last)

    if args.compile:
        # Compile single step (1 static graph) instead of unrolling 64..96 random-length rollouts
        model.step = torch.compile(model.step)
    run_model = model

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[args.lr_decay_step], gamma=0.1
    )

    seed_pos = find_seed_pos(target)
    seed_single = make_seed(h, w, args.channel_n, batch_size=1, device=device, seed_pos=seed_pos)
    pool = seed_single.repeat(args.pool_size, 1, 1, 1).clone()

    start_step = 0
    loss_log: list[float] = []
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / f"{args.name}_latest.pt"

    if args.resume and latest_ckpt.exists():
        print(f"Resuming from {latest_ckpt}...", flush=True)
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        pool = ckpt["pool"].to(device=device, dtype=torch.float32)
        start_step = int(ckpt["step"])
        loss_log = list(ckpt.get("loss_log", []))
        print(f"  Resumed at step {start_step}/{args.steps}", flush=True)

    use_bf16 = bool(args.bf16 and device.type == "cuda")
    t0 = time.perf_counter()

    pbar = trange(start_step, args.steps, desc=f"NCA[{args.name}]", disable=args.no_tqdm)
    for step in pbar:
        batch_idx = np.random.choice(args.pool_size, size=args.batch_size, replace=False)
        x = pool[batch_idx].clone()

        # Sort batch by current RGBA MSE descending: worst -> index 0, best -> last 3
        with torch.no_grad():
            cur_loss = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(cur_loss, descending=True)
            batch_idx = batch_idx[order.cpu().numpy()]
            x = x[order]
            # Replace worst sample with a fresh single-pixel seed
            x[0] = seed_single[0]
            # Damage the 3 lowest-loss samples with circular holes
            n_dmg = min(args.damage_n, args.batch_size - 1)
            if n_dmg > 0:
                masks = make_circle_masks(n_dmg, h, w, device=device)
                x[-n_dmg:] = x[-n_dmg:] * masks

        if args.channels_last:
            x = x.to(memory_format=torch.channels_last)

        n_steps = random.randint(args.min_steps, args.max_steps)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            x_out = run_model(x, steps=n_steps)
            loss = ((x_out[:, :4] - target) ** 2).mean()

        loss.backward()

        # Per-parameter gradient normalization (Distill 2020)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(p.grad.norm() + 1e-8)

        optimizer.step()
        scheduler.step()

        pool[batch_idx] = x_out.detach().to(pool.dtype)
        loss_val = float(loss.item())
        loss_log.append(loss_val)

        if (step + 1) % 200 == 0 or step == args.steps - 1:
            elapsed = time.perf_counter() - t0
            sps = (step + 1 - start_step) / max(elapsed, 1e-6)
            pbar.set_postfix(loss=f"{loss_val:.5f}", sps=f"{sps:.1f}")
            if args.no_tqdm and ((step + 1) % 500 == 0 or step == args.steps - 1):
                print(
                    f"  [{args.name}] step {step + 1}/{args.steps} | loss={loss_val:.5f} | {sps:.2f} steps/s",
                    flush=True,
                )

        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            cfg_dict["seed_pos"] = list(seed_pos)
            torch.save(
                {
                    "step": step + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "pool": pool.detach().to(device="cpu", dtype=torch.float16),
                    "loss_log": loss_log,
                    "config": cfg_dict,
                },
                latest_ckpt,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    steps_done = max(1, args.steps - start_step)
    steps_per_sec = steps_done / max(total_time, 1e-6)

    # Save lightweight final checkpoint (model weights + metadata only, ~45 KB)
    final_ckpt = ckpt_dir / f"{args.name}_final.pt"
    cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg_dict["seed_pos"] = list(seed_pos)
    torch.save(
        {
            "step": args.steps,
            "model": model.state_dict(),
            "loss_log": loss_log,
            "config": cfg_dict,
        },
        final_ckpt,
    )
    # Also save full resumable state to latest_ckpt
    torch.save(
        {
            "step": args.steps,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "pool": pool.detach().to(device="cpu", dtype=torch.float16),
            "loss_log": loss_log,
            "config": cfg_dict,
        },
        latest_ckpt,
    )

    metrics = evaluate_model(model, target, device)

    growth_gif, regrowth_gif = "", ""
    if args.render_gifs:
        g_path, r_path = render_gifs(
            model, target, Path(args.media_dir) / args.name, device=device, scale=args.gif_scale
        )
        growth_gif, regrowth_gif = g_path.as_posix(), r_path.as_posix()

    result = {
        "name": args.name,
        "target": args.target,
        "size": f"{h}x{w}",
        "steps": args.steps,
        "channel_n": args.channel_n,
        "hidden_n": args.hidden_n,
        "batch_size": args.batch_size,
        "bf16": use_bf16,
        "channels_last": args.channels_last,
        "compile": args.compile,
        "isotropic": args.isotropic,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "train_time_s": round(total_time, 2),
        "steps_per_sec": round(steps_per_sec, 2),
        "final_train_loss": round(float(np.mean(loss_log[-50:])) if loss_log else 0.0, 6),
        **metrics,
        "checkpoint": final_ckpt.as_posix(),
        "growth_gif": growth_gif,
        "regrowth_gif": regrowth_gif,
    }
    print("\n" + json.dumps(result, indent=2))
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Growing Neural Cellular Automaton.")
    p.add_argument("--target", type=str, required=True, help="Target motif name, PNG path, or 'emoji'")
    p.add_argument("--name", type=str, default=None, help="Run/motif name (defaults to target stem)")
    p.add_argument("--size", type=int, default=56)
    p.add_argument("--pad", type=int, default=0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pool-size", type=int, default=1024)
    p.add_argument("--damage-n", type=int, default=3)
    p.add_argument("--min-steps", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=96)
    p.add_argument("--channel-n", type=int, default=16)
    p.add_argument("--hidden-n", type=int, default=128)
    p.add_argument("--fire-rate", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-decay-step", type=int, default=2000)
    p.add_argument("--isotropic", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--render-gifs", action="store_true")
    p.add_argument("--media-dir", type=str, default="media")
    p.add_argument("--gif-scale", type=int, default=4)
    p.add_argument("--no-tqdm", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.name:
        args.name = Path(args.target).stem
    train(args)


if __name__ == "__main__":
    main()
