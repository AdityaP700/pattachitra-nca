"""Live CPU NCA boss world state, HP tracking, permanent death, and anonymous attack logging.

Uses a lightweight pure-NumPy GrowingNCA engine (~20 MB RAM, zero CUDA DLL overhead,
0.3 s cold start) so the server runs effortlessly on Windows laptops and 256-512 MB Fly.io VMs.
"""

from __future__ import annotations

import json
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

# 32-byte little-endian binary frame header + H*W*4 RGBA bytes:
# magic(4s) | hp_bp(I, 0..10000) | players(I) | total_hits(I) | boss_id(I) | night(I) | flags(I) | learned_players(I)
HEADER_STRUCT = struct.Struct("<4sIIIIIII")


class NumpyGrowingNCA:
    """Exact pure-NumPy implementation of GrowingNCA (16ch, Sobel x/y, 1x1 MLP, fire_rate=0.5)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.channel_n = int(data["channel_n"])
        self.hidden_n = int(data["hidden_n"])
        self.fire_rate = float(data.get("fire_rate", 0.5))
        self.isotropic = bool(data.get("isotropic", False))
        # fc0_w: [H_dim, 3*C], fc0_b: [H_dim], fc1_w: [C, H_dim]
        self.fc0_w_t = np.asarray(data["fc0_weight"], dtype=np.float32).T.copy()  # [3*C, H_dim]
        self.fc0_b = np.asarray(data["fc0_bias"], dtype=np.float32)  # [H_dim]
        self.fc1_w_t = np.asarray(data["fc1_weight"], dtype=np.float32).T.copy()  # [H_dim, C]

    @staticmethod
    def living_mask(x: np.ndarray) -> np.ndarray:
        """3x3 max-pool on alpha (channel 3) > 0.1. x shape: [H, W, C]."""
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
        """Depthwise identity + Sobel-x + Sobel-y interleaved per channel -> [H, W, 3*C]."""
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
        # Interleave [ident, sx, sy] per channel to match PyTorch depthwise repeat order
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
    """Load PyTorch GrowingNCA when called by training scripts, else NumpyGrowingNCA."""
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
        self.hit_radius = float(cfg.get("hit_radius", 2.5))
        self.logs_dir = Path(cfg.get("logs_dir", "logs"))
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.hall_path = Path(cfg.get("hall_of_kills_path", "data/hall_of_kills.json"))
        self.hall_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.hall_path.exists():
            self.hall_path.write_text("[]", encoding="utf-8")

        self.model: NumpyGrowingNCA | None = None
        self.meta: dict[str, Any] = {}
        self.state: np.ndarray | None = None  # [H, W, C] float32
        self.boss_id: int = 1
        self.night: int = 0
        self.learned_players: int = 0
        self.learned_hits: int = 0
        self.healthy_alive_cells: int = 1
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

        model_path = Path(cfg["model_path"])
        if model_path.exists():
            self.load_boss(model_path, preserve_state=False)

    def _today_ist(self) -> str:
        try:
            tz = ZoneInfo(self.cfg.get("daily_reset_tz", "Asia/Kolkata"))
            return datetime.now(tz).strftime("%Y-%m-%d")
        except Exception:
            return datetime.now(timezone.utc).strftime("%Y-%m-%d")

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

        if not preserve_state or self.state is None or self.dead:
            sy, sx = meta.get("seed_pos", [self.grid_size // 2, self.grid_size // 2])
            x = np.zeros((self.grid_size, self.grid_size, model.channel_n), dtype=np.float32)
            x[int(sy), int(sx), 3:] = 1.0
            x = model.rollout(x, steps=180)
            self.state = x
            alive = int((x[:, :, 3] > 0.1).sum())
            self.healthy_alive_cells = max(1, int(meta.get("healthy_alive_cells", alive)) or alive)
            self.living_cells = alive
            self.hp = min(1.0, self.living_cells / self.healthy_alive_cells)
            self.dead = False
            self.died_at = None
            self.final_hit_player = None
            self.total_hits = 0
            self.step_count = 0

    def _log_attack(self, x: float, y: float, r: float) -> None:
        """Append anonymous attack record (boss_id, t, x, y, r ONLY — zero PII)."""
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

    def apply_hit(
        self,
        x: float,
        y: float,
        player_number: int,
        radius: float | None = None,
        log_to_disk: bool = True,
    ) -> bool:
        """Erase a circle of cells at (x, y). Returns True if hit landed."""
        if self.dead or self.state is None:
            return False
        r = self.hit_radius if radius is None else radius
        cx = max(0.0, min(float(self.grid_size - 1), float(x)))
        cy = max(0.0, min(float(self.grid_size - 1), float(y)))
        mask = ((self._xx - cx) ** 2 + (self._yy - cy) ** 2) <= (r * r)
        self.state[mask] = 0.0
        self.total_hits += 1
        if log_to_disk:
            self._log_attack(cx, cy, r)

        alive = int((self.state[:, :, 3] > 0.1).sum())
        self.living_cells = alive
        self.hp = min(1.0, alive / self.healthy_alive_cells)
        if alive == 0:
            self._record_death(player_number)
        return True

    def step(self) -> None:
        """Advance the live NCA by 1 step. Dead worlds stay frozen forever."""
        if self.dead or self.state is None or self.model is None:
            return
        self.state = self.model.step(self.state)
        self.step_count += 1
        alive = int((self.state[:, :, 3] > 0.1).sum())
        self.living_cells = alive
        self.hp = min(1.0, alive / self.healthy_alive_cells)
        if alive == 0:
            self._record_death(self.final_hit_player or 0)

    def encode_frame(self, online_players: int) -> bytes:
        """Build a single compact binary WebSocket frame (32B header + H*W*4 RGBA uint8)."""
        if self.state is None:
            rgba = np.zeros((self.grid_size, self.grid_size, 4), dtype=np.uint8)
        else:
            rgba = np.round(np.clip(self.state[:, :, :4], 0.0, 1.0) * 255.0).astype(np.uint8)
        flags = 1 if self.dead else 0
        header = HEADER_STRUCT.pack(
            b"INCA",
            int(round(self.hp * 10000)),
            int(online_players),
            int(self.total_hits),
            int(self.boss_id),
            int(self.night),
            flags,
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
        }

    def check_daily_ist_rollover(self) -> bool:
        """At 00:00 IST, spawn next boss if dead or hot-swap nightly retrained weights if alive."""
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
