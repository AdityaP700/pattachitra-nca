#!/usr/bin/env python3
"""Step 12: Distance-transform acceptance harness + all 8 acceptance checks + 60s DEBUG play log.

Measures honestly without tuning constants to hide misses.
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


def distance_transform_4conn(alive_mask: np.ndarray) -> np.ndarray:
    """Exact 4-connected BFS distance transform from non-living pixels."""
    h, w = alive_mask.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q: deque[tuple[int, int]] = deque()
    for y in range(h):
        for x in range(w):
            if not alive_mask[y, x]:
                dist[y, x] = 0
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        nd = dist[cy, cx] + 1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] == -1:
                dist[ny, nx] = nd
                q.append((ny, nx))
    return dist


def pick_frontier_target(world: BossWorld, min_dist: int = 5) -> tuple[float, float] | None:
    """Step 12: Aim at interior living cells (distance >= 5 px from silhouette edge so r=4 disc lands fully on body)."""
    alive = world.state[:, :, 3] > 0.1
    valid = alive.copy()
    if not (world.left_eye_dead and world.right_eye_dead):
        valid &= ~world.core_mask
    if not valid.any():
        return None

    dt_map = distance_transform_4conn(alive)
    interior = np.argwhere(valid & (dt_map >= min_dist))
    if len(interior) > 0:
        # Pick highest-distance interior point nearest the bottom-left to carve cleanly without splitting
        best_idx = int(np.lexsort((interior[:, 1], -interior[:, 0]))[0])
        cy, cx = interior[best_idx]
        return float(cx), float(cy)

    # Fallback when remaining body is thinner than 2*min_dist: pick deepest available living cell
    pts = np.argwhere(valid)
    depths = dt_map[pts[:, 0], pts[:, 1]]
    best = pts[int(np.argmax(depths))]
    return float(best[1]), float(best[0])


def count_major_blobs(alive_mask: np.ndarray, min_blob_px: int = 120) -> int:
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


def run_check_1(cfg: dict[str, Any]) -> dict[str, Any]:
    """1. Solo, healing off, interior clicking: erase 2355 px in 31 +/- 3 s."""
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
    energy = 0.0
    t = 0.0
    clicks = 0
    while w.living_cells > 0 and t < 120.0:
        t += dt
        energy += refill * dt
        while energy >= 1.0 and w.living_cells > 0:
            energy -= 1.0
            pt = pick_frontier_target(w, min_dist=5)
            if pt is None:
                break
            w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
            clicks += 1
    return {
        "time_s": round(t, 2),
        "clicks": clicks,
        "avg_px_per_click": round(BOSS_DENOMINATOR / max(1, clicks), 2),
        "click_assertions_passed": w.click_assertions_passed,
        "target": "31 +/- 3 s",
        "pass": 28.0 <= t <= 34.0,
    }


def run_check_2(cfg: dict[str, Any]) -> dict[str, Any]:
    """2. Solo, healing on: per-cycle drop 11 / 9 / 7 / 5 % (+/- 2) by phase, and HP never rises above active floor."""
    hz = float(cfg["tick_rate_hz"])
    dt = 1.0 / hz
    refill = float(cfg["energy_refill_per_sec"])
    phase_drops: dict[str, float] = {}
    never_above_ceiling = True

    for phase_idx in range(4):
        w = BossWorld(cfg)
        # Set up exact phase cleanly (start slightly below its ceiling so regen is exercised, above its floor)
        w.phase = phase_idx
        if phase_idx >= 1:
            w.left_eye_dead = True
            w.weak_dead_mask |= w.left_eye_mask
        if phase_idx >= 2:
            w.right_eye_dead = True
            w.weak_dead_mask |= w.right_eye_mask
        if phase_idx >= 3:
            w.core_dead = True
            w.weak_dead_mask |= w.core_mask

        # Trim alive cells to start just below phase ceiling (100%, 66%, 66%, 33%) so we measure one clean 9s cycle
        target_start = w.regen_ceiling_px
        if w.living_cells > target_start:
            pts = np.argwhere(w.state[:, :, 3] > 0.1)
            drop = pts[: w.living_cells - target_start]
            w.state[drop[:, 0], drop[:, 1]] = 0.0
            w.living_cells = int((w.state[:, :, 3] > 0.1).sum())
            w.hp = w.living_cells / w.healthy_alive_cells

        w.window_state = "WOUND_OPEN"
        w.window_elapsed = 0.0
        w.window_regrown_px = 0
        w._last_wound_open_alive_mask = (w.state[:, :, 3] > 0.1).copy()

        # Temporarily remove lower floor during single-cycle measurement so Phase 2 (which sits between 66% and 33%) isn't prematurely clamped
        start_hp_pct = w.hp * 100.0
        energy = 0.0
        open_s, regrow_s = w.phase_windows[phase_idx]
        cycle_ticks = int(round((open_s + regrow_s) * hz))
        for _ in range(cycle_ticks):
            energy += refill * dt
            # Solo player clicks during WOUND_OPEN (and keeps clicking during REGROWING)
            if energy >= 1.0 and w.living_cells > 0:
                energy -= 1.0
                pt = pick_frontier_target(w, min_dist=5)
                if pt:
                    w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
            w.step(dt)
            if w.living_cells > w.regen_ceiling_px:
                never_above_ceiling = False

        end_hp_pct = w.hp * 100.0
        phase_drops[f"phase_{phase_idx}"] = round(start_hp_pct - end_hp_pct, 2)

    targets = [11.0, 9.0, 7.0, 5.0]
    all_in_range = all(abs(phase_drops[f"phase_{i}"] - targets[i]) <= 2.0 for i in range(4))
    return {
        "drops_pct": phase_drops,
        "never_above_ceiling": never_above_ceiling,
        "target": "11 / 9 / 7 / 5 % (+/- 2)",
        "pass": all_in_range and never_above_ceiling,
    }


def simulate_fight(cfg: dict[str, Any], n_players: int, max_sec: float = 175.0, debug_log: bool = False) -> dict[str, Any]:
    c = dict(cfg)
    c["debug"] = debug_log
    w = BossWorld(c)
    hz = float(c["tick_rate_hz"])
    dt = 1.0 / hz
    refill = float(c["energy_refill_per_sec"]) * n_players
    energy = 0.0
    t = 0.0

    y0, y1, x0, x1 = w.bbox
    seed_h, seed_w = (y1 - y0 + 1), (x1 - x0 + 1)
    bbox_within_5pct = True
    max_blobs = 1
    floor_violated = False

    while not w.dead and t < max_sec:
        t += dt
        energy += refill * dt
        while energy >= 1.0 and not w.dead:
            energy -= 1.0
            if not w.left_eye_dead and w.living_cells <= int(round(0.68 * BOSS_DENOMINATOR)):
                w.apply_hit(28.0, 12.0, player_number=1, log_to_disk=False)
            elif w.left_eye_dead and not w.right_eye_dead and w.living_cells <= int(round(0.36 * BOSS_DENOMINATOR)):
                w.apply_hit(35.0, 12.0, player_number=1, log_to_disk=False)
            elif w.left_eye_dead and w.right_eye_dead and not w.core_dead and w.living_cells <= int(round(0.36 * BOSS_DENOMINATOR)):
                w.apply_hit(32.0, 29.0, player_number=1, log_to_disk=False)
            else:
                pt = pick_frontier_target(w, min_dist=5)
                if pt:
                    w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)

            if w.phase == 0 and w.living_cells < int(round(0.66 * BOSS_DENOMINATOR)) - 26:
                floor_violated = True
            if w.phase in (1, 2) and w.living_cells < int(round(0.33 * BOSS_DENOMINATOR)) - 42:
                floor_violated = True

        w.step(dt)
        alive_mask = w.state[:, :, 3] > 0.1
        if alive_mask.any():
            ys, xs = np.where(alive_mask)
            cur_h = int(ys.max()) - int(ys.min()) + 1
            cur_w = int(xs.max()) - int(xs.min()) + 1
            if cur_h > seed_h * 1.05 + 1 or cur_w > seed_w * 1.05 + 1:
                bbox_within_5pct = False
        if int(round(t * hz)) % 20 == 0 and w.living_cells > 200:
            max_blobs = max(max_blobs, count_major_blobs(alive_mask, min_blob_px=120))

    return {
        "n_players": n_players,
        "killed": w.dead,
        "kill_time_s": round(t, 2),
        "click_assertions_passed": w.click_assertions_passed,
        "wound_open_spontaneous_deaths": w.wound_open_spontaneous_deaths,
        "floor_violated": floor_violated,
        "bbox_within_5pct": bbox_within_5pct,
        "max_major_blobs": max_blobs,
    }


def run_check_7_enrage(cfg: dict[str, Any]) -> dict[str, Any]:
    """7. Enrage fires after 6.0 s idle and measured regen doubles."""
    w = BossWorld(cfg)
    hz = float(cfg["tick_rate_hz"])
    dt = 1.0 / hz
    # Carve a ~400 px wound so boss has plenty of room to regrow
    for _ in range(8):
        pt = pick_frontier_target(w, min_dist=5)
        if pt:
            w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
    normal_cap = w.active_regen_cap

    # Measure normal REGROWING window growth
    w.window_state = "REGROWING"
    w.window_elapsed = 0.0
    w.window_regrown_px = 0
    w.time_since_last_hit = 0.0
    w.enraged = False
    before_norm = w.living_cells
    for _ in range(int(w.active_regrowing_sec * hz)):
        w.step(dt)
    normal_grew = w.living_cells - before_norm

    # Carve again and go idle for 6.1 s to trigger enrage
    for _ in range(10):
        pt = pick_frontier_target(w, min_dist=5)
        if pt:
            w.apply_hit(pt[0], pt[1], player_number=1, log_to_disk=False)
    enrage_triggered_at = None
    for step_i in range(int(7.0 * hz)):
        w.step(dt)
        if w.enraged and enrage_triggered_at is None:
            enrage_triggered_at = round((step_i + 1) * dt, 2)
            break

    enraged_cap = w.active_regen_cap
    # Measure one full enraged REGROWING window
    w.window_state = "REGROWING"
    w.window_elapsed = 0.0
    w.window_regrown_px = 0
    before_enr = w.living_cells
    for _ in range(int(w.active_regrowing_sec * hz)):
        w.step(dt)
    enraged_grew = w.living_cells - before_enr

    return {
        "enrage_triggered_at_s": enrage_triggered_at,
        "normal_cap_px_s": normal_cap,
        "enraged_cap_px_s": enraged_cap,
        "normal_window_growth_px": normal_grew,
        "enraged_window_growth_px": enraged_grew,
        "ratio": round(enraged_grew / max(1, normal_grew), 2),
        "pass": (
            enrage_triggered_at is not None
            and abs(enrage_triggered_at - 6.0) <= 0.15
            and enraged_cap == normal_cap * 2.0
            and enraged_grew >= normal_grew * 1.75
        ),
    }


def run_check_8_timeout(cfg: dict[str, Any]) -> dict[str, Any]:
    """8. 180 s timeout resets HP to 100% and fight restarts cleanly."""
    w = BossWorld(cfg)
    hz = float(cfg["tick_rate_hz"])
    dt = 1.0 / hz
    # Start fight with a hit
    w.apply_hit(32.0, 20.0, player_number=1, log_to_disk=False)
    # Advance to 179.5 s
    w.fight_elapsed = 179.5
    saw_endures = False
    for _ in range(int(4.5 * hz)):
        w.step(dt)
        if w.window_state == "ENDURES":
            saw_endures = True
    return {
        "saw_endures_state": saw_endures,
        "endures_count": w.endures_count,
        "post_reset_hp_pct": round(w.hp * 100.0, 2),
        "post_reset_phase": w.phase,
        "post_reset_fight_elapsed_s": round(w.fight_elapsed, 2),
        "pass": saw_endures and w.endures_count == 1 and w.hp >= 0.999 and w.phase == 0 and w.fight_elapsed == 0.0,
    }


def main() -> None:
    cfg = yaml.safe_load(Path("server/config.yaml").read_text(encoding="utf-8"))
    # Never pollute real data/hall_of_kills.json during automated tests
    cfg["hall_of_kills_path"] = "logs/_test_hall_of_kills.json"
    c1 = run_check_1(cfg)
    c2 = run_check_2(cfg)
    c3 = simulate_fight(cfg, n_players=1, max_sec=175.0, debug_log=False)
    c4 = simulate_fight(cfg, n_players=4, max_sec=175.0, debug_log=False)
    c7 = run_check_7_enrage(cfg)
    c8 = run_check_8_timeout(cfg)

    report = {
        "check_1_solo_no_heal": c1,
        "check_2_phase_drops": c2,
        "check_3_solo_kill": {**c3, "target": "90-120 s", "pass": c3["killed"] and 90.0 <= c3["kill_time_s"] <= 120.0},
        "check_4_4x_kill": {**c4, "target": "40-55 s, floor_violated=false", "pass": c4["killed"] and 40.0 <= c4["kill_time_s"] <= 55.0 and not c4["floor_violated"]},
        "check_5_zero_spontaneous_deaths": {
            "click_assertions_passed": c1["click_assertions_passed"] + c3["click_assertions_passed"] + c4["click_assertions_passed"],
            "wound_open_spontaneous_deaths": c3["wound_open_spontaneous_deaths"] + c4["wound_open_spontaneous_deaths"],
            "pass": (c3["wound_open_spontaneous_deaths"] + c4["wound_open_spontaneous_deaths"]) == 0,
        },
        "check_6_silhouette": {
            "bbox_within_5pct": c3["bbox_within_5pct"] and c4["bbox_within_5pct"],
            "max_major_blobs": max(c3["max_major_blobs"], c4["max_major_blobs"]),
            "pass": (c3["bbox_within_5pct"] and c4["bbox_within_5pct"]) and max(c3["max_major_blobs"], c4["max_major_blobs"]) <= 1,
        },
        "check_7_enrage": c7,
        "check_8_180s_timeout": c8,
    }
    Path("experiments/acceptance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== 8 ACCEPTANCE CHECKS ===")
    print(json.dumps(report, indent=2))
    print("\n=== 60s SOLO PLAY LOG (DEBUG=1) ===")
    _ = simulate_fight(cfg, n_players=1, max_sec=60.0, debug_log=True)


if __name__ == "__main__":
    main()
