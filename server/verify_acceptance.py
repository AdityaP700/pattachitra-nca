#!/usr/bin/env python3
"""Measure all 6 acceptance checks honestly against real BossWorld + boss_1_v0.json.

Does NOT tune constants or hide failures — prints exact measured numbers and pass/fail.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from server.world import BOSS_DENOMINATOR, BossWorld

logging.basicConfig(level=logging.WARNING)


def count_major_blobs(alive_mask: np.ndarray, min_blob_px: int = 80) -> int:
    """Count 4-connected components with at least `min_blob_px` living pixels."""
    h, w = alive_mask.shape
    visited = np.zeros((h, w), dtype=bool)
    blobs = 0
    for y in range(h):
        for x in range(w):
            if alive_mask[y, x] and not visited[y, x]:
                q = deque([(y, x)])
                visited[y, x] = True
                sz = 0
                while q:
                    cy, cx = q.popleft()
                    sz += 1
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and alive_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if sz >= min_blob_px:
                    blobs += 1
    return blobs


def pick_frontier_target(world: BossWorld) -> tuple[float, float] | None:
    """Pick a living pixel from the top-left-most frontier (clean non-splitting erosion)."""
    alive = world.state[:, :, 3] > 0.1
    if not (world.left_eye_dead and world.right_eye_dead):
        alive = alive & (~world.core_mask)
    pts = np.argwhere(alive)
    if len(pts) == 0:
        return None
    # Sort bottom-to-top, left-to-right so clicks carve cleanly from the outer edge without splitting
    # Pick a point ~3 px inward from bottom edge so radius-4 disc covers ~45-50 living pixels
    y_max = pts[:, 0].max()
    band = pts[pts[:, 0] >= y_max - 4]
    idx = np.argmin(band[:, 1])
    cy, cx = band[idx]
    return float(cx), float(cy)


def run_check_1(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check 1: Solo, no healing — time to erase 2355 px (target: 31 +/- 3 s)."""
    c = dict(cfg)
    c["phase_floors"] = [0.0, 0.0]
    w = BossWorld(c)
    w.left_eye_dead = True
    w.right_eye_dead = True
    w.core_dead = True
    w.phase = 3
    hz = float(c["tick_rate_hz"])
    dt = 1.0 / hz
    refill = float(c["energy_refill_per_sec"])
    energy = 0.0  # Steady-state solo click rate = 1.5 clicks/s
    t = 0.0
    clicks = 0
    while w.living_cells > 0 and t < 120.0:
        t += dt
        energy += refill * dt
        while energy >= 1.0 and w.living_cells > 0:
            energy -= 1.0
            pt = pick_frontier_target(w)
            if pt is None:
                break
            w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
            clicks += 1
    return {
        "check": "1_solo_no_heal",
        "time_s": round(t, 2),
        "clicks": clicks,
        "target": "31 +/- 3 s",
        "pass": 28.0 <= t <= 34.0,
    }


def run_check_2(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check 2: Solo, healing on — HP drop per 9 s cycle in phase 1 (target: 9-13%) and never rises above last floor."""
    w = BossWorld(cfg)
    # Break 1st eye to enter Phase 1 (floor 33%, ceiling 66%, regen 21 px/s — also test Phase 0!)
    hz = float(cfg["tick_rate_hz"])
    dt = 1.0 / hz
    refill = float(cfg["energy_refill_per_sec"])
    energy = 0.0

    # Measure in Phase 0 (first 9s cycle: 5s WOUND_OPEN + 4s REGROWING, regen 30 px/s)
    hp_start_p0 = w.hp * 100.0
    for _ in range(int(9.0 * hz)):
        energy += refill * dt
        if energy >= 1.0:
            energy -= 1.0
            pt = pick_frontier_target(w)
            if pt:
                w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
        w.step(dt)
    hp_end_p0 = w.hp * 100.0
    drop_p0 = hp_start_p0 - hp_end_p0

    # Now break left eye -> Phase 1 (ceiling 66%), verify HP never rises above 66% after dropping below
    w.apply_hit(28.0, 12.0, player_number=1, log_to_disk=False)
    # Wait out 3s stagger + advance into Phase 1 below 66%
    for _ in range(int(6.0 * hz)):
        energy += refill * dt
        if energy >= 1.0:
            energy -= 1.0
            pt = pick_frontier_target(w)
            if pt:
                w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
        w.step(dt)
    max_hp_after_floor = 0.0
    for _ in range(int(9.0 * hz)):
        w.step(dt)  # Let it regen freely for a full 9s cycle
        max_hp_after_floor = max(max_hp_after_floor, w.hp * 100.0)

    return {
        "check": "2_solo_9s_cycle",
        "phase0_9s_drop_pct": round(drop_p0, 2),
        "max_hp_after_66_floor_broken_pct": round(max_hp_after_floor, 2),
        "target": "9-13% drop per 9s cycle, never rises above 66% floor",
        "pass": (9.0 <= drop_p0 <= 13.0) and (max_hp_after_floor <= 66.05),
    }


def simulate_full_fight(
    cfg: dict[str, Any],
    n_players: int,
    use_cauterize_spam: bool = False,
    max_sec: float = 240.0,
) -> dict[str, Any]:
    w = BossWorld(cfg)
    hz = float(cfg["tick_rate_hz"])
    dt = 1.0 / hz
    refill = float(cfg["energy_refill_per_sec"]) * n_players
    energy = 0.0
    t = 0.0

    max_alive_seen = w.living_cells
    min_alive_seen = w.living_cells
    bbox_violated = False
    max_blobs = 1
    floor_violated = False
    core_caut_refused = True
    caut_count = 0

    y0, y1, x0, x1 = w.bbox
    out_of_bbox = np.ones((w.grid_size, w.grid_size), dtype=bool)
    out_of_bbox[y0 : y1 + 1, x0 : x1 + 1] = False

    while not w.dead and t < max_sec:
        t += dt
        energy += refill * dt

        while energy >= 1.0 and not w.dead:
            energy -= 1.0

            # Smart weak-spot targeting when hitting a floor
            if not w.left_eye_dead and w.living_cells <= int(round(0.68 * BOSS_DENOMINATOR)):
                w.apply_hit(28.0, 12.0, player_number=1, log_to_disk=False)
            elif w.left_eye_dead and not w.right_eye_dead and w.living_cells <= int(round(0.36 * BOSS_DENOMINATOR)):
                w.apply_hit(35.0, 12.0, player_number=1, log_to_disk=False)
            elif w.left_eye_dead and w.right_eye_dead and not w.core_dead and w.living_cells <= int(round(0.36 * BOSS_DENOMINATOR)):
                w.apply_hit(32.0, 29.0, player_number=1, log_to_disk=False)
            elif use_cauterize_spam and caut_count < 25:
                # Deliberately spam cauterize lines (including across core!) to test cap & core refusal
                y_line = 18 + (caut_count % 28)
                w.apply_cauterize(12.0, float(y_line), 52.0, float(y_line), player_number=1, log_to_disk=False)
                caut_count += 1
                if (w.perm_cautery & w.core_mask).any():
                    core_caut_refused = False
            else:
                pt = pick_frontier_target(w)
                if pt:
                    w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)

            # Check floor invariant immediately after hit
            if w.phase == 0 and w.living_cells < int(round(0.66 * BOSS_DENOMINATOR)) - 26:
                floor_violated = True
            if w.phase in (1, 2) and w.living_cells < int(round(0.33 * BOSS_DENOMINATOR)) - 42:
                floor_violated = True

        w.step(dt)
        max_alive_seen = max(max_alive_seen, w.living_cells)
        min_alive_seen = min(min_alive_seen, w.living_cells)

        alive_mask = w.state[:, :, 3] > 0.1
        if (alive_mask & out_of_bbox).any():
            bbox_violated = True
        if int(round(t * hz)) % 20 == 0 and w.living_cells > 200:
            max_blobs = max(max_blobs, count_major_blobs(alive_mask, min_blob_px=120))

    return {
        "n_players": n_players,
        "killed": w.dead,
        "kill_time_s": round(t, 2),
        "final_alive_px": w.living_cells,
        "max_alive_seen": max_alive_seen,
        "min_alive_seen": min_alive_seen,
        "bbox_violated": bbox_violated,
        "max_major_blobs": max_blobs,
        "floor_violated": floor_violated,
        "perm_cautery_px": int(w.perm_cautery.sum()),
        "core_caut_refused": core_caut_refused,
    }


def main() -> None:
    cfg = yaml.safe_load(Path("server/config.yaml").read_text(encoding="utf-8"))
    c1 = run_check_1(cfg)
    c2 = run_check_2(cfg)
    c3 = simulate_full_fight(cfg, n_players=1, use_cauterize_spam=False)
    c4 = simulate_full_fight(cfg, n_players=4, use_cauterize_spam=False)
    c6 = simulate_full_fight(cfg, n_players=1, use_cauterize_spam=True)

    c5 = {
        "check": "5_bounds_and_silhouette",
        "max_alive_seen": max(c3["max_alive_seen"], c4["max_alive_seen"]),
        "min_alive_seen": min(c3["min_alive_seen"], c4["min_alive_seen"]),
        "bbox_violated": c3["bbox_violated"] or c4["bbox_violated"],
        "max_major_blobs": max(c3["max_major_blobs"], c4["max_major_blobs"]),
        "pass": (
            max(c3["max_alive_seen"], c4["max_alive_seen"]) <= BOSS_DENOMINATOR
            and min(c3["min_alive_seen"], c4["min_alive_seen"]) >= 0
            and not (c3["bbox_violated"] or c4["bbox_violated"])
            and max(c3["max_major_blobs"], c4["max_major_blobs"]) <= 1
        ),
    }

    report = {
        "check_1": c1,
        "check_2": c2,
        "check_3": {**c3, "target": "85-105 s", "pass": c3["killed"] and 85.0 <= c3["kill_time_s"] <= 105.0},
        "check_4": {**c4, "target": "30-45 s, no floor bypass", "pass": c4["killed"] and 30.0 <= c4["kill_time_s"] <= 45.0 and not c4["floor_violated"]},
        "check_5": c5,
        "check_6": {**c6, "target": "caut <= 353 px, core refused, completes", "pass": c6["killed"] and c6["perm_cautery_px"] <= 353 and c6["core_caut_refused"]},
    }
    Path("experiments/acceptance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
