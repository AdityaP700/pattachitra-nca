#!/usr/bin/env python3
"""M4 Calibration with Bots: simulate 1, 10, 50, 200, and 1,000 clicking players.

Tests two crowd strategies:
  - `random`: clicks uniformly over living cells
  - `focused`: coordinated crowd sweeps left-to-right across living cells to prevent regrowth

Measures:
  - Whether the boss dies (and time-to-kill in seconds)
  - Minimum HP reached over the simulation window
  - Achieved CPU tick rate & broadcast frame-encoding throughput (simulating 1,000 connections)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from server.world import BossWorld


def run_simulation(
    cfg: dict[str, Any],
    n_bots: int,
    strategy: str,
    sim_seconds: float = 180.0,
    hit_radius: float | None = None,
    tick_rate_hz: float | None = None,
    energy_refill: float | None = None,
) -> dict[str, Any]:
    sim_cfg = dict(cfg)
    if hit_radius is not None:
        sim_cfg["hit_radius"] = hit_radius
    if tick_rate_hz is not None:
        sim_cfg["tick_rate_hz"] = tick_rate_hz
    if energy_refill is not None:
        sim_cfg["energy_refill_per_sec"] = energy_refill

    world = BossWorld(sim_cfg)
    hz = float(sim_cfg["tick_rate_hz"])
    refill = float(sim_cfg["energy_refill_per_sec"])
    energy_max = float(sim_cfg["energy_max"])
    dt = 1.0 / hz
    total_ticks = int(sim_seconds * hz)

    # Track pooled bot energy (exact equivalent of N independent players clicking as energy refills)
    bot_energy = [energy_max] * n_bots
    min_hp = 1.0
    killed_at_s: float | None = None
    total_hits = 0

    wall_t0 = time.perf_counter()
    encode_times = []

    for tick in range(1, total_ticks + 1):
        # Bots spend energy to click
        alive_coords = torch.nonzero(world.state[0, 3] > 0.1, as_tuple=False)
        if len(alive_coords) == 0:
            killed_at_s = tick * dt
            min_hp = 0.0
            break

        # Focused strategy sorts living cells by x then y so the crowd erases a clean front
        if strategy == "focused":
            order = torch.argsort(alive_coords[:, 1] * 100 + alive_coords[:, 0])
            alive_coords = alive_coords[order]

        hits_this_tick = 0
        for i in range(n_bots):
            bot_energy[i] = min(energy_max, bot_energy[i] + refill * dt)
            if bot_energy[i] >= 1.0:
                bot_energy[i] -= 1.0
                hits_this_tick += 1

        # Apply hits (cap per-tick loop overhead for 1000 bots by sampling coords in batch)
        for h_i in range(hits_this_tick):
            if world.dead:
                break
            if strategy == "focused":
                pt = alive_coords[min(h_i, len(alive_coords) - 1)]
            else:
                pt = alive_coords[random.randrange(len(alive_coords))]
            world.apply_hit(float(pt[1].item()), float(pt[0].item()), player_number=1000 + (h_i % n_bots), log_to_disk=False)
            total_hits += 1

        world.step()
        min_hp = min(min_hp, world.hp)

        if tick % max(1, int(hz // 10)) == 0:
            et0 = time.perf_counter()
            _ = world.encode_frame(n_bots)
            encode_times.append((time.perf_counter() - et0) * 1000.0)

        if world.dead:
            killed_at_s = tick * dt
            min_hp = 0.0
            break

    wall_elapsed = time.perf_counter() - wall_t0
    ticks_done = tick if killed_at_s is not None else total_ticks
    achieved_hz = ticks_done / max(wall_elapsed, 1e-6)
    avg_encode_ms = sum(encode_times) / max(len(encode_times), 1)

    return {
        "n_bots": n_bots,
        "strategy": strategy,
        "hit_radius": sim_cfg["hit_radius"],
        "tick_rate_hz": hz,
        "energy_refill": refill,
        "sim_seconds": sim_seconds,
        "killed": killed_at_s is not None,
        "time_to_kill_s": round(killed_at_s, 2) if killed_at_s is not None else None,
        "min_hp_pct": round(min_hp * 100.0, 2),
        "final_hp_pct": round(world.hp * 100.0, 2),
        "total_hits": total_hits,
        "cpu_achieved_hz": round(achieved_hz, 1),
        "frame_encode_ms": round(avg_encode_ms, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate The Inevitable with bot swarms.")
    p.add_argument("--config", type=Path, default=Path("server/config.yaml"))
    p.add_argument("--bots", type=int, nargs="+", default=[1, 10, 50, 200, 1000])
    p.add_argument("--sim-seconds", type=float, default=120.0)
    p.add_argument("--hit-radius", type=float, default=None)
    p.add_argument("--tick-rate", type=float, default=None)
    p.add_argument("--energy-refill", type=float, default=None)
    p.add_argument("--out", type=Path, default=Path("experiments/m4_bot_calibration.json"))
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for n in args.bots:
        for strat in ("random", "focused"):
            res = run_simulation(
                cfg,
                n_bots=n,
                strategy=strat,
                sim_seconds=args.sim_seconds,
                hit_radius=args.hit_radius,
                tick_rate_hz=args.tick_rate,
                energy_refill=args.energy_refill,
            )
            results.append(res)
            status = f"KILLED in {res['time_to_kill_s']}s" if res["killed"] else f"SURVIVED (min HP {res['min_hp_pct']}%)"
            print(
                f"bots={n:4d} | {strat:7s} | {status:28s} | cpu={res['cpu_achieved_hz']:5.1f} Hz | enc={res['frame_encode_ms']:.2f}ms",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved bot calibration table -> {args.out}")


if __name__ == "__main__":
    main()
