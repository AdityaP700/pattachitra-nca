#!/usr/bin/env python3
"""M3 Server: FastAPI + WebSocket live multiplayer NCA boss ('The Inevitable').

- Single global CPU NCA world ticking at `tick_rate_hz` (default 20 Hz)
- Broadcasts compact binary RGBA frames to all connected clients at `broadcast_fps` (default 10 Hz)
- Anonymous players ('Player #4821'), zero accounts, zero PII
- In-memory salted SHA-256 IP rate limiting (never written to disk or logs)
- Per-connection server-enforced energy bar
- Permanent death recorded to `data/hall_of_kills.json`
- Admin hot-reload endpoint (`POST /api/reload`) gated by `ADMIN_TOKEN` env var
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from server.world import BossWorld

CONFIG_PATH = Path(os.environ.get("INEVITABLE_CONFIG", "server/config.yaml"))
_IP_SALT = secrets.token_bytes(16)  # Ephemeral per-process salt; IPs never hit disk


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def hash_ip(ip: str) -> str:
    return hashlib.sha256(_IP_SALT + ip.encode("utf-8")).hexdigest()[:24]


@dataclass
class ClientSession:
    ws: WebSocket
    player_number: int
    ip_hash: str
    energy: float
    last_energy_t: float = field(default_factory=time.monotonic)
    hits_sent: int = 0


class ConnectionManager:
    def __init__(self, cfg: dict[str, Any], world: BossWorld) -> None:
        self.cfg = cfg
        self.world = world
        self.max_connections = int(cfg.get("max_connections", 1200))
        self.energy_max = float(cfg.get("energy_max", 10.0))
        self.energy_refill = float(cfg.get("energy_refill_per_sec", 2.0))
        self.ip_rate_limit = int(cfg.get("ip_rate_limit_per_sec", 12))
        self.clients: dict[WebSocket, ClientSession] = {}
        self._ip_hits: dict[str, deque[float]] = {}
        self._next_player_num = random.randint(1000, 4999)

    def _check_ip_rate(self, ip_hash: str, now: float) -> bool:
        q = self._ip_hits.setdefault(ip_hash, deque())
        cutoff = now - 1.0
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.ip_rate_limit:
            return False
        q.append(now)
        return True

    async def connect(self, ws: WebSocket) -> ClientSession | None:
        if len(self.clients) >= self.max_connections:
            await ws.close(code=1013, reason="Server full")
            return None
        await ws.accept()
        self._next_player_num += 1
        pnum = self._next_player_num
        self.world.players_ever += 1
        raw_ip = (ws.client.host if ws.client else "unknown") or "unknown"
        sess = ClientSession(
            ws=ws,
            player_number=pnum,
            ip_hash=hash_ip(raw_ip),
            energy=self.energy_max,
        )
        self.clients[ws] = sess
        # Send welcome handshake JSON
        await ws.send_json(
            {
                "type": "welcome",
                "player_number": pnum,
                "status": self.world.status_dict(len(self.clients)),
            }
        )
        return sess

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.pop(ws, None)

    def consume_hit(self, sess: ClientSession) -> tuple[bool, float]:
        now = time.monotonic()
        elapsed = now - sess.last_energy_t
        sess.energy = min(self.energy_max, sess.energy + elapsed * self.energy_refill)
        sess.last_energy_t = now
        if sess.energy < 1.0:
            return False, sess.energy
        if not self._check_ip_rate(sess.ip_hash, now):
            return False, sess.energy
        sess.energy -= 1.0
        sess.hits_sent += 1
        return True, sess.energy

    async def broadcast_frame(self, frame: bytes) -> None:
        if not self.clients:
            return
        dead_ws: list[WebSocket] = []
        conns = list(self.clients.keys())
        results = await asyncio.gather(
            *(ws.send_bytes(frame) for ws in conns),
            return_exceptions=True,
        )
        for ws, res in zip(conns, results):
            if isinstance(res, Exception):
                dead_ws.append(ws)
        for ws in dead_ws:
            self.disconnect(ws)


cfg = load_config()
world = BossWorld(cfg)
manager = ConnectionManager(cfg, world)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    tick_dt = 1.0 / max(1.0, float(cfg.get("tick_rate_hz", 20.0)))
    bcast_dt = 1.0 / max(1.0, float(cfg.get("broadcast_fps", 10.0)))

    async def tick_loop():
        while True:
            t0 = time.monotonic()
            # Tick when players are online or boss is still actively healing (<99% HP)
            if manager.clients or (not world.dead and world.hp < 0.99):
                world.step()
            world.check_daily_ist_rollover()
            dt = time.monotonic() - t0
            await asyncio.sleep(max(0.0, tick_dt - dt))

    async def broadcast_loop():
        while True:
            t0 = time.monotonic()
            if manager.clients:
                frame = world.encode_frame(len(manager.clients))
                await manager.broadcast_frame(frame)
            dt = time.monotonic() - t0
            await asyncio.sleep(max(0.0, bcast_dt - dt))

    t_tick = asyncio.create_task(tick_loop())
    t_bcast = asyncio.create_task(broadcast_loop())
    try:
        yield
    finally:
        t_tick.cancel()
        t_bcast.cancel()


app = FastAPI(title="The Inevitable — Live Multiplayer NCA Boss", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return world.status_dict(len(manager.clients))


@app.get("/api/hall-of-kills")
async def get_hall_of_kills() -> list[dict[str, Any]]:
    return json.loads(world.hall_path.read_text(encoding="utf-8"))


@app.post("/api/reload")
async def reload_weights(
    model_file: str,
    preserve_state: bool = True,
    x_admin_token: str | None = Header(default=None),
) -> dict[str, Any]:
    expected = os.environ.get("ADMIN_TOKEN", "")
    if not expected or x_admin_token != expected:
        raise HTTPException(status_code=403, detail="Invalid or unset ADMIN_TOKEN")
    p = Path(cfg.get("models_dir", "server/models")) / Path(model_file).name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {p.name}")
    world.load_boss(p, preserve_state=preserve_state)
    return {"ok": True, "status": world.status_dict(len(manager.clients))}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    sess = await manager.connect(ws)
    if sess is None:
        return
    try:
        # Immediately push current frame so client renders in <100ms
        await ws.send_bytes(world.encode_frame(len(manager.clients)))
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "cauterize" and "x0" in msg and "y0" in msg:
                ok, energy = manager.consume_hit(sess)
                if ok:
                    world.apply_cauterize(
                        float(msg["x0"]),
                        float(msg["y0"]),
                        float(msg.get("x1", msg["x0"])),
                        float(msg.get("y1", msg["y0"])),
                        sess.player_number,
                    )
                await ws.send_json({"type": "ack", "ok": ok, "energy": round(energy, 2), "debug": world.debug_stats()})
            elif msg.get("type") == "debug":
                await ws.send_json({"type": "debug", "debug": world.debug_stats()})
            elif "x" in msg and "y" in msg:
                ok, energy = manager.consume_hit(sess)
                if ok:
                    world.apply_hit(float(msg["x"]), float(msg["y"]), sess.player_number)
                await ws.send_json({"type": "ack", "ok": ok, "energy": round(energy, 2), "debug": world.debug_stats()})
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception:
        manager.disconnect(ws)
