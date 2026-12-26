"""Live CPU NCA boss world state (Steps 0-11):
- Step 7: NCA does NOT advance during WOUND_OPEN (or stagger); zero-tolerance click & spontaneous-death assertions.
- Step 8: Measurement-driven regrowth cap during REGROWING (stops stepping once net growth >= cap * window_sec).
- Step 9: Inverted competitive per-phase regen [30, 40, 55, 70] px/s and windows [5.0/4.0, 4.5/4.5, 4.0/5.0, 3.5/5.5].
- Step 10: Enrage after 6.0 s with no damage (2x regen cap + red pulse flag, clears on next hit).
- Step 11: 180 s hard fight timeout -> 3.0 s regrow to 100% ("THE INEVITABLE ENDURES") and clean restart.
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

logger = logging.getLogger("inevitable.world")

# 32-byte little-endian binary frame header + H*W*4 RGBA bytes:
# flags bits:
#   0: is_dead
#   1: is_regrowing (1 = REGROWING pulsing, 0 = WOUND_OPEN / STAGGER)
#   2: is_staggered
#   3: left_eye_dead
#   4: right_eye_dead
#   5: core_dead
#   6..7: phase (0..3)
#   8: is_enraged (red pulse)
#   9: is_enduring ("THE INEVITABLE ENDURES" 3s reset)
HEADER_STRUCT = struct.Struct("<4sIIIIIII")

BOSS_DENOMINATOR = 2355


class NumpyGrowingNCA:
    """Exact pure-NumPy implementation of GrowingNCA (16ch, Sobel x/y, 1x1 MLP, fire_rate=0.5)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.channel_n = int(data["channel_n"])
        self.hidden_n = int(data["hidden_n"])
        self.fire_rate = float(data.get("fire_rate", 0.5))
        self.isotropic = bool(data.get("isotropic", False))
        self.fc0_w_t = np.asarray(data["fc0_weight"], dtype=np.float32).T.copy()
        self.fc0_b = np.asarray(data["fc0_bias"], dtype=np.float32)
        self.fc1_w_t = np.asarray(data["fc1_weight"], dtype=np.float32).T.copy()

    @staticmethod
    def living_mask(x: np.ndarray) -> np.ndarray:
        a = np.pad(x[:, :, 3], 1, mode="constant", constant_values=0.0)
        m = np.maximum.reduce(
            [
                a[0:-2, 0:-2], a[0:-2, 1:-1], a[0:-2, 2:],
                a[1:-1, 0:-2], a[1:-1, 1:-1], a[1:-1, 2:],
                a[2:, 0:-2],   a[2:, 1:-1],   a[2:, 2:],
            ]
        )
        return m > 0.1

    def perceive(self, x: np.ndarray) -> np.ndarray:
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        sx = (
            -p[0:-2, 0:-2] + p[0:-2, 2:]
            - 2.0 * p[1:-1, 0:-2] + 2.0 * p[1:-1, 2:]
            - p[2:, 0:-2] + p[2:, 2:]
        ) * 0.125
        sy = (
            -p[0:-2, 0:-2] - 2.0 * p[0:-2, 1:-1] - p[0:-2, 2:]
            + p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        ) * 0.125
        h, w, c = x.shape
        return np.stack([x, sx, sy], axis=3).reshape(h, w, 3 * c)

    def step(self, x: np.ndarray) -> np.ndarray:
        pre = self.living_mask(x)
        y = self.perceive(x)
        h = np.maximum(0.0, y @ self.fc0_w_t + self.fc0_b)
        dx = h @ self.fc1_w_t
        if self.fire_rate < 1.0:
            fire = (np.random.random((x.shape[0], x.shape[1], 1)) <= self.fire_rate).astype(np.float32)
            x = x + dx * fire
        else:
            x = x + dx
        post = self.living_mask(x)
        return x * (pre & post)[:, :, None].astype(np.float32)

    def rollout(self, x: np.ndarray, steps: int) -> np.ndarray:
        for _ in range(steps):
            x = self.step(x)
        return x


def load_model_from_json(model_path: Path) -> tuple[Any, dict[str, Any]]:
    data = json.loads(model_path.read_text(encoding="utf-8"))
    import torch
    from nca.model import GrowingNCA

    model = GrowingNCA(
        channel_n=int(data["channel_n"]),
        hidden_n=int(data["hidden_n"]),
        fire_rate=float(data.get("fire_rate", 0.5)),
        isotropic=bool(data.get("isotropic", False)),
    )
    with torch.no_grad():
        fc0_w = torch.tensor(data["fc0_weight"], dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
        fc0_b = torch.tensor(data["fc0_bias"], dtype=torch.float32)
        fc1_w = torch.tensor(data["fc1_weight"], dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
        model.fc0.weight.copy_(fc0_w)
        model.fc0.bias.copy_(fc0_b)
        model.fc1.weight.copy_(fc1_w)
    model.eval()
    return model, data


class BossWorld:
    """Single global live NCA boss instance running on CPU (pure NumPy)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.grid_size = int(cfg.get("grid_size", 64))
        self.tick_rate_hz = float(cfg.get("tick_rate_hz", 20.0))
        self.hit_radius = float(cfg.get("hit_radius", 4.0))

        # Step 9 serialized constants
        self.phase_floors = [float(f) for f in cfg.get("phase_floors", [0.66, 0.33])]
        self.phase_regen_caps = [float(c) for c in cfg.get("phase_regen_caps", [30.0, 40.0, 55.0, 70.0])]
        default_windows = [[5.0, 4.0], [4.5, 4.5], [4.0, 5.0], [3.5, 5.5]]
        self.phase_windows = [(float(w[0]), float(w[1])) for w in cfg.get("phase_windows", default_windows)]
        self.stagger_sec = float(cfg.get("stagger_sec", 3.0))

        # Step 10 & Step 11 serialized constants
        self.enrage_idle_sec = float(cfg.get("enrage_idle_sec", 6.0))
        self.fight_timeout_sec = float(cfg.get("fight_timeout_sec", 180.0))
        self.endures_regrow_sec = float(cfg.get("endures_regrow_sec", 3.0))

        # Step 5 serialized constants
        self.cauterize_line_px = int(cfg.get("cauterize_line_px", 40))
        self.cauterize_cap_px = min(
            int(math.floor(float(cfg.get("cauterize_cap_fraction", 0.15)) * BOSS_DENOMINATOR)),
            353,
        )

        self.debug_enabled = bool(cfg.get("debug", False) or os.environ.get("DEBUG", "") in ("1", "true", "TRUE"))

        self.logs_dir = Path(cfg.get("logs_dir", "logs"))
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.hall_path = Path(cfg.get("hall_of_kills_path", "data/hall_of_kills.json"))
        self.hall_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.hall_path.exists():
            self.hall_path.write_text("[]", encoding="utf-8")

        self.model: NumpyGrowingNCA | None = None
        self.meta: dict[str, Any] = {}
        self.state: np.ndarray | None = None
        self._healthy_spawn_state: np.ndarray | None = None
        self.boss_id: int = 1
        self.night: int = 0
        self.learned_players: int = 0
        self.learned_hits: int = 0
        self.healthy_alive_cells: int = BOSS_DENOMINATOR
        self.living_cells: int = 0
        self.hp: float = 1.0
        self.dead: bool = False
        self.died_at: str | None = None
        self.final_hit_player: int | None = None
        self.total_hits: int = 0
        self.players_ever: int = 0
        self.step_count: int = 0

        self._yy, self._xx = np.mgrid[0 : self.grid_size, 0 : self.grid_size].astype(np.float32)
        self._last_reset_date = self._today_ist()

        # Combat state machine (Steps 7-11)
        self.window_state: str = "WOUND_OPEN"  # "WOUND_OPEN" | "REGROWING" | "ENDURES"
        self.window_elapsed: float = 0.0
        self.window_regrown_px: int = 0
        self.stagger_remaining: float = 0.0
        self.fight_started: bool = False
        self.fight_elapsed: float = 0.0
        self.time_since_last_hit: float = 0.0
        self.enraged: bool = False
        self.endures_elapsed: float = 0.0
        self.endures_count: int = 0
        self._endures_start_state: np.ndarray | None = None

        # Step 7 assertion telemetry
        self.wound_open_spontaneous_deaths: int = 0
        self.click_assertions_passed: int = 0
        self._last_wound_open_alive_mask: np.ndarray | None = None

        self.temp_cautery = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        self.perm_cautery = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        self.weak_dead_mask = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        self.silhouette_mask = np.ones((self.grid_size, self.grid_size), dtype=bool)
        self.bbox: tuple[int, int, int, int] = (0, self.grid_size - 1, 0, self.grid_size - 1)

        # Weak-spot masks (Boss #1 Obsidian Titan 64x64)
        self.left_eye_mask = ((self._yy - 12.0) ** 2 + (self._xx - 28.0) ** 2) <= (2.0**2)
        self.right_eye_mask = ((self._yy - 12.0) ** 2 + (self._xx - 35.0) ** 2) <= (2.0**2)
        self.core_mask = ((self._yy - 29.0) ** 2 + (self._xx - 32.0) ** 2) <= (3.0**2)
        self.left_eye_dead: bool = False
        self.right_eye_dead: bool = False
        self.core_dead: bool = False
        self.phase: int = 0

        # Step 0 instrumentation (5s sliding window)
        self._sim_time: float = 0.0
        self._erased_events: deque[tuple[float, int]] = deque()
        self._regrown_events: deque[tuple[float, int]] = deque()
        self._step_events: deque[float] = deque()
        self._last_debug_log_t: float = 0.0

        model_path = Path(cfg["model_path"])
        if model_path.exists():
            self.load_boss(model_path, preserve_state=False)

    def _today_ist(self) -> str:
        try:
            tz = ZoneInfo(self.cfg.get("daily_reset_tz", "Asia/Kolkata"))
            return datetime.now(tz).strftime("%Y-%m-%d")
        except Exception:
            return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @property
    def active_wound_open_sec(self) -> float:
        return self.phase_windows[min(self.phase, len(self.phase_windows) - 1)][0]

    @property
    def active_regrowing_sec(self) -> float:
        return self.phase_windows[min(self.phase, len(self.phase_windows) - 1)][1]

    @property
    def active_floor_px(self) -> int:
        if self.phase == 0:
            return int(round(self.phase_floors[0] * self.healthy_alive_cells))
        if self.phase in (1, 2):
            return int(round(self.phase_floors[1] * self.healthy_alive_cells))
        return 0

    @property
    def regen_ceiling_px(self) -> int:
        if self.phase == 0:
            return self.healthy_alive_cells
        if self.phase in (1, 2):
            return int(round(self.phase_floors[0] * self.healthy_alive_cells))
        return int(round(self.phase_floors[1] * self.healthy_alive_cells))

    @property
    def active_regen_cap(self) -> float:
        base = self.phase_regen_caps[min(self.phase, len(self.phase_regen_caps) - 1)]
        return base * 2.0 if self.enraged else base

    @property
    def is_regrowing_now(self) -> bool:
        return (
            (not self.dead)
            and (self.window_state == "REGROWING")
            and (self.stagger_remaining <= 0.0)
        )

    def _prune_debug(self) -> None:
        cutoff = self._sim_time - 5.0
        while self._erased_events and self._erased_events[0][0] < cutoff:
            self._erased_events.popleft()
        while self._regrown_events and self._regrown_events[0][0] < cutoff:
            self._regrown_events.popleft()
        while self._step_events and self._step_events[0] < cutoff:
            self._step_events.popleft()

    def debug_stats(self) -> dict[str, float | int | str | bool]:
        self._prune_debug()
        win = max(1.0, min(5.0, self._sim_time)) if self._sim_time > 0 else 5.0
        erased = sum(v for _, v in self._erased_events) / win
        regrown = sum(v for _, v in self._regrown_events) / win
        steps_s = len(self._step_events) / win
        return {
            "erased_per_sec": round(erased, 2),
            "regrown_per_sec": round(regrown, 2),
            "net_per_sec": round(regrown - erased, 2),
            "alive_px": int(self.living_cells),
            "nca_steps_per_sec": round(steps_s, 1),
            "window_state": "STAGGER" if self.stagger_remaining > 0 else self.window_state,
            "phase": self.phase,
            "enraged": self.enraged,
            "fight_elapsed_s": round(self.fight_elapsed, 1),
            "perm_cautery_px": int(self.perm_cautery.sum()),
        }

    def _reset_combat_state(self) -> None:
        assert self._healthy_spawn_state is not None
        self.state = self._healthy_spawn_state.copy()
        alive_mask = self.state[:, :, 3] > 0.1
        self.living_cells = int(alive_mask.sum())
        self.hp = min(1.0, self.living_cells / self.healthy_alive_cells)
        self.dead = False
        self.died_at = None
        self.final_hit_player = None
        self.window_state = "WOUND_OPEN"
        self.window_elapsed = 0.0
        self.window_regrown_px = 0
        self.stagger_remaining = 0.0
        self.fight_started = False
        self.fight_elapsed = 0.0
        self.time_since_last_hit = 0.0
        self.enraged = False
        self.endures_elapsed = 0.0
        self._endures_start_state = None
        self.temp_cautery.fill(False)
        self.perm_cautery.fill(False)
        self.weak_dead_mask.fill(False)
        self.left_eye_dead = False
        self.right_eye_dead = False
        self.core_dead = False
        self.phase = 0
        self._last_wound_open_alive_mask = alive_mask.copy()

    def load_boss(self, model_path: Path, preserve_state: bool = False) -> None:
        meta = json.loads(model_path.read_text(encoding="utf-8"))
        model = NumpyGrowingNCA(meta)
        self.model = model
        self.meta = meta
        self.boss_id = int(meta.get("boss_id", 1))
        self.night = int(meta.get("night", 0))
        self.learned_players = int(meta.get("learned_from_players", 0))
        self.learned_hits = int(meta.get("learned_from_hits", 0))
        self.grid_size = int(meta.get("grid_size", self.grid_size))
        self._yy, self._xx = np.mgrid[0 : self.grid_size, 0 : self.grid_size].astype(np.float32)
        self.healthy_alive_cells = BOSS_DENOMINATOR if self.boss_id == 1 else int(meta.get("healthy_alive_cells", BOSS_DENOMINATOR))

        if not preserve_state or self.state is None or self.dead:
            sy, sx = meta.get("seed_pos", [self.grid_size // 2, self.grid_size // 2])
            x = np.zeros((self.grid_size, self.grid_size, model.channel_n), dtype=np.float32)
            x[int(sy), int(sx), 3:] = 1.0
            x = model.rollout(x, steps=180)

            alive_mask = x[:, :, 3] > 0.1
            alive_count = int(alive_mask.sum())
            if alive_count > self.healthy_alive_cells:
                excess = alive_count - self.healthy_alive_cells
                ys, xs = np.where(alive_mask)
                drop = np.argsort(x[ys, xs, 3])[:excess]
                x[ys[drop], xs[drop]] = 0.0

            self._healthy_spawn_state = x.copy()
            alive_mask = x[:, :, 3] > 0.1
            ys, xs = np.where(alive_mask)
            if len(ys) > 0:
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
                self.bbox = (y0, y1, x0, x1)
                sil = np.zeros((self.grid_size, self.grid_size), dtype=bool)
                sil[max(0, y0 - 1) : min(self.grid_size, y1 + 2), max(0, x0 - 1) : min(self.grid_size, x1 + 2)] = True
                self.silhouette_mask = sil

            self.total_hits = 0
            self.step_count = 0
            self._reset_combat_state()

    def _log_attack(self, x: float, y: float, r: float) -> None:
        date_str = self._today_ist()
        log_file = self.logs_dir / f"attacks_{self.boss_id}_{date_str}.jsonl"
        rec = {
            "boss_id": self.boss_id,
            "t": round(time.time(), 3),
            "x": round(x, 2),
            "y": round(y, 2),
            "r": round(r, 2),
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _record_death(self, final_player: int) -> None:
        self.dead = True
        self.died_at = datetime.now(timezone.utc).isoformat()
        self.final_hit_player = final_player
        self.hp = 0.0
        self.living_cells = 0
        hall = json.loads(self.hall_path.read_text(encoding="utf-8"))
        hall.insert(
            0,
            {
                "boss_id": self.boss_id,
                "night": self.night,
                "died_at": self.died_at,
                "players_ever": self.players_ever,
                "total_hits": self.total_hits,
                "final_hit_player_number": final_player,
            },
        )
        self.hall_path.write_text(json.dumps(hall, indent=2), encoding="utf-8")

    def _update_weak_spots(self) -> None:
        if self.state is None:
            return
        alive = self.state[:, :, 3] > 0.1

        if not self.left_eye_dead and int((alive & self.left_eye_mask).sum()) == 0:
            self.left_eye_dead = True
            self.weak_dead_mask |= self.left_eye_mask
            self.phase = min(3, self.phase + 1)
            self.stagger_remaining = max(self.stagger_remaining, self.stagger_sec)
            logger.info("Left eye destroyed! Phase -> %d, regen cap -> %.1f px/s, 3s stagger.", self.phase, self.active_regen_cap)

        if not self.right_eye_dead and int((alive & self.right_eye_mask).sum()) == 0:
            self.right_eye_dead = True
            self.weak_dead_mask |= self.right_eye_mask
            self.phase = min(3, self.phase + 1)
            self.stagger_remaining = max(self.stagger_remaining, self.stagger_sec)
            logger.info("Right eye destroyed! Phase -> %d, regen cap -> %.1f px/s, 3s stagger.", self.phase, self.active_regen_cap)

        if self.left_eye_dead and self.right_eye_dead and not self.core_dead:
            if int((alive & self.core_mask).sum()) == 0:
                self.core_dead = True
                self.weak_dead_mask |= self.core_mask
                self.phase = 3
                self.stagger_remaining = max(self.stagger_remaining, self.stagger_sec)
                logger.info("Chest core destroyed! Final phase (no floor), regen cap -> %.1f px/s, 3s stagger.", self.active_regen_cap)

    def _apply_erasure_mask(
        self,
        hit_mask: np.ndarray,
        player_number: int,
        set_perm_cautery: bool = False,
    ) -> int:
        if self.dead or self.state is None or self.window_state == "ENDURES":
            return 0

        # Step 10 & 11: Track fight start and clear enrage on any landed hit
        self.fight_started = True
        self.time_since_last_hit = 0.0
        if self.enraged:
            self.enraged = False

        mask = hit_mask.copy()
        if not (self.left_eye_dead and self.right_eye_dead):
            mask &= ~self.core_mask
        if set_perm_cautery:
            mask &= ~self.core_mask

        prev_alive = self.state[:, :, 3] > 0.1
        alive_px_before = int(prev_alive.sum())

        weak_unlocked = self.left_eye_mask | self.right_eye_mask | (
            self.core_mask if (self.left_eye_dead and self.right_eye_dead) else np.zeros_like(self.core_mask)
        )
        target_erase = mask & prev_alive
        weak_erase = target_erase & weak_unlocked
        body_erase = target_erase & (~weak_unlocked)

        floor_px = self.active_floor_px
        max_body_erase = max(0, alive_px_before - int(weak_erase.sum()) - floor_px)
        body_coords = np.argwhere(body_erase)
        if len(body_coords) > max_body_erase:
            logger.warning(
                "Damage clamped at phase %d floor (%d px): requested %d body px, allowed %d.",
                self.phase,
                floor_px,
                len(body_coords),
                max_body_erase,
            )
            clamped_body = np.zeros_like(body_erase)
            if max_body_erase > 0:
                keep = body_coords[:max_body_erase]
                clamped_body[keep[:, 0], keep[:, 1]] = True
            body_erase = clamped_body

        final_erase = weak_erase | body_erase
        erased_n = int(final_erase.sum())

        if erased_n > 0:
            self.state[final_erase] = 0.0
            self.weak_dead_mask |= (final_erase & weak_unlocked)
            if self.window_state == "WOUND_OPEN" or self.stagger_remaining > 0.0:
                self.temp_cautery |= final_erase

        if set_perm_cautery:
            new_caut = mask & (~self.perm_cautery)
            cur_caut = int(self.perm_cautery.sum())
            remaining_cap = max(0, self.cauterize_cap_px - cur_caut)
            caut_coords = np.argwhere(new_caut)
            if len(caut_coords) > remaining_cap:
                logger.warning("Permanent cauterize cap (%d px) hit! Remaining budget: %d px.", self.cauterize_cap_px, remaining_cap)
                if remaining_cap > 0:
                    chosen = caut_coords[:remaining_cap]
                    self.perm_cautery[chosen[:, 0], chosen[:, 1]] = True
            elif len(caut_coords) > 0:
                self.perm_cautery |= new_caut
            self.state[self.perm_cautery & final_erase] = 0.0

        # Step 7 EXACT ZERO-TOLERANCE ASSERTION on every click
        alive_after_mask = self.state[:, :, 3] > 0.1
        alive_px_after = int(alive_after_mask.sum())
        expected_after = alive_px_before - erased_n
        if alive_px_after != expected_after:
            diff_coords = np.argwhere((prev_alive & (~alive_after_mask)) & (~final_erase)).tolist()
            logger.error(
                "STEP 7 ASSERTION FAILED: alive_after=%d != expected=%d (before=%d, erased=%d). Unexpected dead coords: %s",
                alive_px_after, expected_after, alive_px_before, erased_n, diff_coords[:10],
            )
            raise AssertionError(
                f"Step 7 click assertion failed: alive_after={alive_px_after} != {expected_after}, coords={diff_coords[:10]}"
            )
        self.click_assertions_passed += 1
        self._last_wound_open_alive_mask = alive_after_mask.copy()

        self._update_weak_spots()

        self.living_cells = min(self.healthy_alive_cells, alive_px_after)
        self.hp = max(0.0, min(1.0, self.living_cells / self.healthy_alive_cells))

        if erased_n > 0:
            self._erased_events.append((self._sim_time, erased_n))
        if alive_px_after == 0:
            self._record_death(player_number)
        return erased_n

    def apply_hit(
        self,
        x: float,
        y: float,
        player_number: int,
        radius: float | None = None,
        log_to_disk: bool = True,
    ) -> bool:
        if self.dead or self.state is None or self.window_state == "ENDURES":
            return False
        r = self.hit_radius if radius is None else radius
        cx = max(0.0, min(float(self.grid_size - 1), float(x)))
        cy = max(0.0, min(float(self.grid_size - 1), float(y)))
        disc = ((self._xx - cx) ** 2 + (self._yy - cy) ** 2) <= (r * r)
        self.total_hits += 1
        if log_to_disk:
            self._log_attack(cx, cy, r)
        self._apply_erasure_mask(disc, player_number=player_number, set_perm_cautery=False)
        return True

    def apply_cauterize(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        player_number: int,
        log_to_disk: bool = True,
    ) -> bool:
        if self.dead or self.state is None or self.window_state == "ENDURES":
            return False
        dx, dy = float(x1 - x0), float(y1 - y0)
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            ux, uy = 1.0, 0.0
            sx, sy = x0 - self.cauterize_line_px * 0.5, y0
        else:
            ux, uy = dx / dist, dy / dist
            sx, sy = x0, y0

        line_mask = np.zeros((self.grid_size, self.grid_size), dtype=bool)
        for i in range(self.cauterize_line_px):
            px = int(round(sx + ux * i))
            py = int(round(sy + uy * i))
            if 0 <= px < self.grid_size and 0 <= py < self.grid_size:
                line_mask[py, px] = True

        self.total_hits += 1
        if log_to_disk:
            self._log_attack(float(x0), float(y0), float(self.cauterize_line_px) * 0.5)
        self._apply_erasure_mask(line_mask, player_number=player_number, set_perm_cautery=True)
        return True

    def step(self, dt: float | None = None) -> None:
        if self.dead or self.state is None or self.model is None:
            return

        step_dt = (1.0 / self.tick_rate_hz) if dt is None else dt
        self._sim_time += step_dt

        # Step 11: Handle active 3.0s "THE INEVITABLE ENDURES" regrow-to-100% reset
        if self.window_state == "ENDURES":
            self.endures_elapsed += step_dt
            frac = min(1.0, self.endures_elapsed / max(0.1, self.endures_regrow_sec))
            assert self._healthy_spawn_state is not None and self._endures_start_state is not None
            # Smoothly restore missing healthy pixels over 3.0 s
            missing = (self._healthy_spawn_state[:, :, 3] > 0.1) & (self._endures_start_state[:, :, 3] <= 0.1)
            ys, xs = np.where(missing)
            n_restore = int(round(len(ys) * frac))
            blended = self._endures_start_state.copy()
            if n_restore > 0:
                blended[ys[:n_restore], xs[:n_restore]] = self._healthy_spawn_state[ys[:n_restore], xs[:n_restore]]
            self.state = blended
            self.living_cells = min(self.healthy_alive_cells, int((self.state[:, :, 3] > 0.1).sum()))
            self.hp = min(1.0, self.living_cells / self.healthy_alive_cells)
            if self.endures_elapsed >= self.endures_regrow_sec:
                self.endures_count += 1
                self._reset_combat_state()
                logger.info("THE INEVITABLE ENDURES — fight restarted at 100%% HP.")
            return

        # Track fight timeout (180 s) & idle enrage (6.0 s) once fight starts
        if self.fight_started:
            self.fight_elapsed += step_dt
            self.time_since_last_hit += step_dt
            if not self.enraged and self.time_since_last_hit >= self.enrage_idle_sec:
                self.enraged = True
                logger.warning("Boss ENRAGED after %.1fs idle! Regen cap doubled to %.1f px/s.", self.time_since_last_hit, self.active_regen_cap)
            if self.fight_elapsed >= self.fight_timeout_sec:
                self.window_state = "ENDURES"
                self.endures_elapsed = 0.0
                self._endures_start_state = self.state.copy()
                self.enraged = False
                logger.warning("180s timeout reached — THE INEVITABLE ENDURES!")
                return

        # Advance stagger or per-phase WOUND_OPEN / REGROWING window state machine
        if self.stagger_remaining > 0.0:
            self.stagger_remaining = max(0.0, self.stagger_remaining - step_dt)
        else:
            self.window_elapsed += step_dt
            if self.window_state == "WOUND_OPEN" and self.window_elapsed >= self.active_wound_open_sec:
                self.window_state = "REGROWING"
                self.window_elapsed -= self.active_wound_open_sec
                self.temp_cautery.fill(False)
                self.window_regrown_px = 0
            elif self.window_state == "REGROWING" and self.window_elapsed >= self.active_regrowing_sec:
                self.window_state = "WOUND_OPEN"
                self.window_elapsed -= self.active_regrowing_sec
                self.window_regrown_px = 0
                self._last_wound_open_alive_mask = (self.state[:, :, 3] > 0.1).copy()

        # STEP 7: During WOUND_OPEN (or STAGGER), NCA MUST NOT ADVANCE AT ALL!
        if self.window_state == "WOUND_OPEN" or self.stagger_remaining > 0.0:
            cur_alive_mask = self.state[:, :, 3] > 0.1
            if self._last_wound_open_alive_mask is not None:
                spont_dead = self._last_wound_open_alive_mask & (~cur_alive_mask)
                if spont_dead.any():
                    coords = np.argwhere(spont_dead).tolist()
                    self.wound_open_spontaneous_deaths += len(coords)
                    logger.error("STEP 7 VIOLATION: %d spontaneous death(s) during WOUND_OPEN at %s", len(coords), coords[:10])
                    raise AssertionError(f"Spontaneous deaths during WOUND_OPEN: {coords[:10]}")
            self._last_wound_open_alive_mask = cur_alive_mask.copy()
            self._maybe_log_debug()
            return

        # STEP 8: REGROWING — control regrowth by MEASUREMENT, not by time!
        window_growth_target = int(round(self.active_regen_cap * self.active_regrowing_sec))
        ceiling = min(self.healthy_alive_cells, self.regen_ceiling_px)
        prev_alive = self.state[:, :, 3] > 0.1
        prev_count = int(prev_alive.sum())

        # Stop stepping for this window as soon as net growth reaches cap * window_sec or ceiling
        if self.window_regrown_px >= window_growth_target or prev_count >= ceiling:
            self._maybe_log_debug()
            return

        nxt = self.model.step(self.state)
        self.step_count += 1
        self._step_events.append(self._sim_time)

        blocked = (~self.silhouette_mask) | self.perm_cautery | self.weak_dead_mask
        nxt[blocked] = 0.0

        # Prevent spontaneous boundary deaths during REGROWING from shrinking below prev_alive
        # (Wait: allow natural NCA animation, only clamp newly revived excess to hit exact measured cap!)
        nxt_alive = nxt[:, :, 3] > 0.1
        newly_revived = nxt_alive & (~prev_alive)
        revived_n = int(newly_revived.sum())

        remaining_window_growth = max(0, window_growth_target - self.window_regrown_px)
        max_by_ceiling = max(0, ceiling - int((nxt_alive & prev_alive).sum()))
        allowed = min(revived_n, remaining_window_growth, max_by_ceiling)

        if revived_n > allowed:
            ys, xs = np.where(newly_revived)
            drop_idx = np.argsort(nxt[ys, xs, 3])[: revived_n - allowed]
            nxt[ys[drop_idx], xs[drop_idx]] = 0.0

        alive_mask = nxt[:, :, 3] > 0.1
        alive_count = int(alive_mask.sum())
        if alive_count > self.healthy_alive_cells:
            excess = alive_count - self.healthy_alive_cells
            ys, xs = np.where(alive_mask)
            drop = np.argsort(nxt[ys, xs, 3])[:excess]
            nxt[ys[drop], xs[drop]] = 0.0
            alive_count = self.healthy_alive_cells

        self.state = nxt
        self.living_cells = alive_count
        self.hp = max(0.0, min(1.0, alive_count / self.healthy_alive_cells))

        net_grew = max(0, alive_count - prev_count)
        if net_grew > 0:
            self.window_regrown_px += net_grew
            self._regrown_events.append((self._sim_time, net_grew))

        self._maybe_log_debug()

        if alive_count == 0:
            self._record_death(self.final_hit_player or 0)

    def _maybe_log_debug(self) -> None:
        if self.debug_enabled and (self._sim_time - self._last_debug_log_t >= 5.0):
            self._last_debug_log_t = self._sim_time
            st = self.debug_stats()
            print(
                f"[DEBUG t={self._sim_time:5.1f}s] erased/s={st['erased_per_sec']:6.2f} | "
                f"regrown/s={st['regrown_per_sec']:6.2f} | net/s={st['net_per_sec']:+6.2f} | "
                f"alive={st['alive_px']:4d} | steps/s={st['nca_steps_per_sec']:4.1f} | "
                f"{st['window_state']} P{st['phase']}{' ENRAGED' if st['enraged'] else ''}",
                flush=True,
            )

    def encode_frame(self, online_players: int) -> bytes:
        if self.state is None:
            rgba = np.zeros((self.grid_size, self.grid_size, 4), dtype=np.uint8)
        else:
            rgba = np.round(np.clip(self.state[:, :, :4], 0.0, 1.0) * 255.0).astype(np.uint8)
        flags = (
            (1 if self.dead else 0)
            | ((1 if self.is_regrowing_now else 0) << 1)
            | ((1 if self.stagger_remaining > 0.0 else 0) << 2)
            | ((1 if self.left_eye_dead else 0) << 3)
            | ((1 if self.right_eye_dead else 0) << 4)
            | ((1 if self.core_dead else 0) << 5)
            | ((self.phase & 0x3) << 6)
            | ((1 if self.enraged else 0) << 8)
            | ((1 if self.window_state == "ENDURES" else 0) << 9)
        )
        header = HEADER_STRUCT.pack(
            b"INCA",
            int(round(self.hp * 10000)),
            int(online_players),
            int(self.total_hits),
            int(self.boss_id),
            int(self.night),
            int(flags),
            int(self.learned_players),
        )
        return header + rgba.tobytes()

    def status_dict(self, online_players: int) -> dict[str, Any]:
        return {
            "boss_id": self.boss_id,
            "night": self.night,
            "grid_size": self.grid_size,
            "hp": round(self.hp, 4),
            "hp_pct": round(self.hp * 100.0, 2),
            "living_cells": self.living_cells,
            "healthy_alive_cells": self.healthy_alive_cells,
            "dead": self.dead,
            "died_at": self.died_at,
            "final_hit_player_number": self.final_hit_player,
            "players_online": online_players,
            "players_ever": self.players_ever,
            "total_hits": self.total_hits,
            "learned_from_players": self.learned_players,
            "learned_from_hits": self.learned_hits,
            "energy_max": float(self.cfg.get("energy_max", 6.0)),
            "energy_refill_per_sec": float(self.cfg.get("energy_refill_per_sec", 1.5)),
            "window_state": "STAGGER" if self.stagger_remaining > 0.0 else self.window_state,
            "is_regrowing": self.is_regrowing_now,
            "enraged": self.enraged,
            "phase": self.phase,
            "fight_elapsed_s": round(self.fight_elapsed, 1),
            "active_floor_px": self.active_floor_px,
            "active_regen_cap": self.active_regen_cap,
            "weak_spots": {
                "left_eye_dead": self.left_eye_dead,
                "right_eye_dead": self.right_eye_dead,
                "core_dead": self.core_dead,
            },
            "debug": self.debug_stats(),
        }

    def check_daily_ist_rollover(self) -> bool:
        today = self._today_ist()
        if today == self._last_reset_date:
            return False
        self._last_reset_date = today
        models_dir = Path(self.cfg.get("models_dir", "server/models"))
        if self.dead:
            next_id = self.boss_id + 1
            cand = models_dir / f"boss_{next_id}_v0.json"
            if cand.exists():
                self.load_boss(cand, preserve_state=False)
                return True
        else:
            cand = models_dir / f"boss_{self.boss_id}_v{self.night + 1}.json"
            if cand.exists():
                self.load_boss(cand, preserve_state=True)
                return True
        return False
