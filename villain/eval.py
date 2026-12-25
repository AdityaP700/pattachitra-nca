#!/usr/bin/env python3
"""D3 Evaluation: Benchmark every Doomsday stage x every damage type at 30%, 50%, 70%.

Measures % of target foreground pixels recovered after 200 NCA steps (per-pixel RGBA
RMSE <= threshold), averaged over 50 randomized trials per cell.

Writes:
  - `experiments/doomsday_eval.md` (Markdown report + acceptance checks)
  - `web/models/doomsday_eval.json` (published live on the Doomsday Mode web page)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nca.model import GrowingNCA, find_seed_pos, make_seed
from nca.train import load_target_rgba
from villain.damage import ALL_DAMAGE_TYPES, DamageType, apply_damage, sample_damage_mask


@torch.no_grad()
def evaluate_stage(
    ckpt_path: Path,
    target: torch.Tensor,
    device: torch.device,
    severities: tuple[float, ...] = (0.30, 0.50, 0.70),
    trials: int = 50,
    heal_steps: int = 200,
    err_threshold: float = 0.15,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = GrowingNCA(
        channel_n=int(cfg.get("channel_n", 16)),
        hidden_n=int(cfg.get("hidden_n", 128)),
        fire_rate=float(cfg.get("fire_rate", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _, _, h, w = target.shape
    t = target.to(device)
    fg_mask = t[0, 3] > 0.1
    seed_pos = tuple(cfg.get("seed_pos", find_seed_pos(t)))

    # Pre-grow a clean base state (200 steps)
    base_state = model(make_seed(h, w, model.channel_n, batch_size=1, device=device, seed_pos=seed_pos), steps=200)
    clean_loss = float(((base_state[:, :4] - t) ** 2).mean().item())

    grid: dict[str, dict[str, float]] = {}
    for dtype in ALL_DAMAGE_TYPES:
        grid[dtype] = {}
        for sev in severities:
            # Batch all `trials` together in chunks of 25 for fast GPU evaluation
            rec_scores: list[float] = []
            remaining = trials
            while remaining > 0:
                b = min(25, remaining)
                remaining -= b
                x = base_state.repeat(b, 1, 1, 1)
                masks = sample_damage_mask(dtype, b, h, w, severity=sev, fg_mask=fg_mask, device=device)
                x_dmg = apply_damage(x, masks, dtype)
                x_healed = model(x_dmg, steps=heal_steps)
                # Per-pixel RGBA RMSE: [b, H, W]
                rmse = torch.sqrt(((x_healed[:, :4] - t) ** 2).mean(dim=1))
                for i in range(b):
                    hit_fg = masks[i, 0] & fg_mask
                    if hit_fg.any():
                        pct = float((rmse[i][hit_fg] <= err_threshold).float().mean().item() * 100.0)
                    else:
                        pct = 100.0
                    rec_scores.append(pct)
            grid[dtype][f"{int(round(sev * 100))}%"] = round(float(np.mean(rec_scores)), 2)

    mean_50 = round(float(np.mean([grid[dt]["50%"] for dt in ALL_DAMAGE_TYPES])), 2)
    mean_70 = round(float(np.mean([grid[dt]["70%"] for dt in ALL_DAMAGE_TYPES])), 2)
    return {
        "stage": int(cfg.get("stage", 0)),
        "name": ckpt_path.stem.replace("_final", ""),
        "steps": int(ckpt.get("step", 0)),
        "clean_loss_200": round(clean_loss, 6),
        "mean_recovery_50": mean_50,
        "mean_recovery_70": mean_70,
        "matrix": grid,
    }


def write_markdown_report(results: list[dict[str, Any]], out_md: Path, trials: int, heal_steps: int) -> None:
    lines = [
        "# Doomsday Mode — Stage Evaluation Matrix",
        "",
        f"Measured % of damaged foreground pixels recovered within **{heal_steps} NCA steps** "
        f"(per-pixel RGBA RMSE ≤ 0.15), averaged over **{trials} randomized trials** per cell.",
        "",
        "## Summary Across Stages",
        "",
        "| Stage | Steps | Clean Loss@200 | Mean Recovery @ 50% | Mean Recovery @ 70% |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| Stage {r['stage']} (`{r['name']}`) | {r['steps']} | {r['clean_loss_200']:.6f} | "
            f"**{r['mean_recovery_50']:.2f}%** | **{r['mean_recovery_70']:.2f}%** |"
        )

    lines.extend(["", "## Full Matrix (Stage × Damage Type × Severity)", ""])
    lines.append("| Stage | Damage Type | 30% Cut | 50% Cut | 70% Cut |")
    lines.append("|---|---|---:|---:|---:|")
    for r in results:
        for dt in ALL_DAMAGE_TYPES:
            row = r["matrix"][dt]
            lines.append(
                f"| Stage {r['stage']} | `{dt}` | {row['30%']:.2f}% | {row['50%']:.2f}% | {row['70%']:.2f}% |"
            )

    # Acceptance criteria check
    lines.extend(["", "## Acceptance Checks", ""])
    if len(results) >= 2:
        monotonic = all(
            results[i]["mean_recovery_70"] >= results[i - 1]["mean_recovery_70"]
            for i in range(1, len(results))
        )
        lines.append(f"- Monotonic improvement on heaviest (70%) damage across stages: **{'PASS' if monotonic else 'CHECK'}**")
    if results:
        s5 = results[-1]
        s5_pass = s5["mean_recovery_50"] >= 90.0
        lines.append(
            f"- Stage {s5['stage']} recovers ≥ 90% after 50% damage: "
            f"**{s5['mean_recovery_50']:.2f}% ({'PASS' if s5_pass else 'NEEDS MORE STEPS/CURRICULUM'})**"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote evaluation report -> {out_md}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate all 5 Doomsday Mode stages.")
    p.add_argument("--target", type=str, default="data/targets/doomsday_64.png")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/doomsday"))
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--heal-steps", type=int, default=200)
    p.add_argument("--out-md", type=Path, default=Path("experiments/doomsday_eval.md"))
    p.add_argument("--out-json", type=Path, default=Path("web/models/doomsday_eval.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target = load_target_rgba(args.target, size=args.size, pad=0).to(device)

    results = []
    for stage in range(1, 6):
        ckpt = args.checkpoint_dir / f"doomsday_stage{stage}_final.pt"
        if not ckpt.exists():
            print(f"[warn] Missing {ckpt}, skipping stage {stage}")
            continue
        print(f"Evaluating Stage {stage} ({args.trials} trials x 5 damage types x 3 severities)...", flush=True)
        res = evaluate_stage(ckpt, target, device, trials=args.trials, heal_steps=args.heal_steps)
        results.append(res)
        print(
            f"  Stage {stage}: clean_loss={res['clean_loss_200']:.5f} | "
            f"mean@50%={res['mean_recovery_50']:.2f}% | mean@70%={res['mean_recovery_70']:.2f}%",
            flush=True,
        )

    write_markdown_report(results, args.out_md, trials=args.trials, heal_steps=args.heal_steps)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"trials": args.trials, "heal_steps": args.heal_steps, "stages": results}, indent=2), encoding="utf-8")
    print(f"Wrote web eval JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
