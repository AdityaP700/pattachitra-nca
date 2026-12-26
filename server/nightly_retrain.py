#!/usr/bin/env python3
"""M5 Nightly Retrain ('it learns from you'): fine-tune a surviving boss on the day's attack logs.

Reads `logs/attacks_<boss_id>_*.jsonl` (anonymous `t, x, y, r` records only), replays
real attack bursts as damage sequences, fine-tunes `boss_<id>_v<night>.json`, and exports
`boss_<id>_v<night+1>.json` with `learned_from_players` and `learned_from_hits`.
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

from nca.model import find_seed_pos, make_seed
from nca.train import load_target_rgba
from server.train_boss import evaluate_boss
from server.world import load_model_from_json


def load_attack_bursts(log_paths: list[Path], burst_size: int = 8) -> tuple[list[list[dict[str, float]]], int]:
    hits: list[dict[str, float]] = []
    for p in log_paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                hits.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not hits:
        return [], 0
    bursts = [hits[i : i + burst_size] for i in range(0, len(hits), burst_size)]
    return bursts, len(hits)


def apply_burst(x: torch.Tensor, burst: list[dict[str, float]]) -> torch.Tensor:
    _, _, h, w = x.shape
    yy = torch.arange(h, device=x.device, dtype=torch.float32).view(h, 1)
    xx = torch.arange(w, device=x.device, dtype=torch.float32).view(1, w)
    mask = torch.zeros(h, w, dtype=torch.bool, device=x.device)
    for hit in burst:
        cx, cy, r = float(hit["x"]), float(hit["y"]), float(hit["r"])
        mask |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r * r)
    out = x.clone()
    out[:, :, mask] = 0.0
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Nightly retrain of The Inevitable on anonymous attack logs.")
    p.add_argument("--model-json", type=Path, required=True, help="Current boss_<id>_v<night>.json")
    p.add_argument("--target", type=str, default="assets/bosses/boss_seed_1.png")
    p.add_argument("--logs", type=Path, nargs="+", required=True, help="One or more logs/attacks_*.jsonl files")
    p.add_argument("--players-count", type=int, default=0, help="Total unique sessions today (from /api/status)")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--out-dir", type=Path, default=Path("server/models"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model_from_json(args.model_json)
    model = model.to(device)
    size = int(meta.get("grid_size", 64))
    boss_id = int(meta.get("boss_id", 1))
    next_night = int(meta.get("night", 0)) + 1

    target = load_target_rgba(args.target, size=size, pad=0).to(device)
    seed_pos = tuple(meta.get("seed_pos", find_seed_pos(target)))

    bursts, total_hits = load_attack_bursts(args.logs)
    if not bursts:
        raise ValueError("No attack hits found in provided log files.")
    print(f"Loaded {total_hits} hits in {len(bursts)} bursts from {len(args.logs)} log file(s).", flush=True)

    before = evaluate_boss(model, target, device, trials=10)
    print(f"BEFORE nightly retrain: clean_loss={before['clean_loss_200']} | {before['severities']}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    seed_single = make_seed(size, size, model.channel_n, 1, device, seed_pos=seed_pos)
    with torch.no_grad():
        grown = model(seed_single.clone(), steps=160)
        pool = grown.repeat(256, 1, 1, 1).clone()

    t0 = time.perf_counter()
    model.train()
    for _ in trange(args.steps, desc=f"Nightly[boss_{boss_id}_v{next_night}]"):
        idx = np.random.choice(len(pool), size=8, replace=False)
        x = pool[idx].clone()
        with torch.no_grad():
            cur_loss = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(cur_loss, descending=True)
            idx = idx[order.cpu().numpy()]
            x = x[order]
            x[0] = seed_single[0]
            for j in range(1, 4):
                x[-j : len(x) - j + 1] = apply_burst(x[-j : len(x) - j + 1], random.choice(bursts))

        optimizer.zero_grad(set_to_none=True)
        x_out = model(x, steps=random.randint(64, 96))
        loss = ((x_out[:, :4] - target) ** 2).mean()
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(param.grad.norm() + 1e-8)
        optimizer.step()
        pool[idx] = x_out.detach()

    after = evaluate_boss(model, target, device, trials=10)
    elapsed = time.perf_counter() - t0
    print(f"AFTER nightly retrain ({elapsed:.1f}s): clean_loss={after['clean_loss_200']} | {after['severities']}", flush=True)

    # Export updated JSON directly
    out_data: dict[str, Any] = {
        "boss_id": boss_id,
        "night": next_night,
        "channel_n": model.channel_n,
        "hidden_n": model.hidden_n,
        "perception_n": model.perception_n,
        "fire_rate": model.fire_rate,
        "isotropic": model.isotropic,
        "grid_size": size,
        "seed_pos": list(seed_pos),
        "healthy_alive_cells": after["healthy_alive_cells"],
        "learned_from_players": int(meta.get("learned_from_players", 0)) + args.players_count,
        "learned_from_hits": int(meta.get("learned_from_hits", 0)) + total_hits,
        "eval": after,
        "fc0_weight": np.round(model.fc0.weight.detach().cpu().squeeze(-1).squeeze(-1).numpy(), 5).tolist(),
        "fc0_bias": np.round(model.fc0.bias.detach().cpu().numpy(), 5).tolist(),
        "fc1_weight": np.round(model.fc1.weight.detach().cpu().squeeze(-1).squeeze(-1).numpy(), 5).tolist(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"boss_{boss_id}_v{next_night}.json"
    out_path.write_text(json.dumps(out_data, separators=(",", ":")), encoding="utf-8")
    print(
        f"Exported {out_path} — Night {next_night}: learned from {out_data['learned_from_players']} players, "
        f"{out_data['learned_from_hits']} hits.",
        flush=True,
    )


if __name__ == "__main__":
    main()
