/**
 * The Inevitable — Minecraft-Style Blocky Pixel RPG Client (M6)
 * Live binary WebSocket NCA frames + segmented energy blocks + pixel hit sparks +
 * floating -1/CRIT pops + screen shake + 8-bit chiptune SFX + Share Card + Hall of Kills.
 */
(() => {
  const canvas = document.getElementById("boss-canvas");
  const ctx = canvas.getContext("2d");
  const arenaBox = document.getElementById("arena-box");
  const off = document.createElement("canvas");
  off.width = 64;
  off.height = 64;
  const offCtx = off.getContext("2d");

  const connDot = document.getElementById("conn-dot");
  const nightBanner = document.getElementById("night-banner");
  const bossNameEl = document.getElementById("boss-name");
  const playerChip = document.getElementById("player-chip");
  const hpVal = document.getElementById("hp-val");
  const hpBar = document.getElementById("hp-bar");
  const onlineVal = document.getElementById("online-val");
  const hitsVal = document.getElementById("hits-val");
  const myHitsVal = document.getElementById("my-hits-val");
  const energyText = document.getElementById("energy-text");
  const energySlotsEl = document.getElementById("energy-slots");
  const tauntPop = document.getElementById("taunt-pop");
  const deathOverlay = document.getElementById("death-overlay");
  const deathSub = document.getElementById("death-sub");
  const hallList = document.getElementById("hall-list");
  const serverInput = document.getElementById("server-url");
  const connStatus = document.getElementById("conn-status");
  const btnXShare = document.getElementById("btn-x-share");
  const btnSound = document.getElementById("btn-sound");
  const btnView = document.getElementById("btn-view");
  const regenInd = document.getElementById("regen-ind");
  const floorTick66 = document.getElementById("floor-tick-66");
  const floorTick33 = document.getElementById("floor-tick-33");
  const debugOverlay = document.getElementById("debug-overlay");
  const sfx = window.BossSFX;

  let debugVisible = false;
  let lastDebugLogT = 0;
  let holdStartT = 0;
  let holdStartGrid = null;
  let holdCurrentCanvas = null;
  let slashTrails = [];
  let leftEyeDead = false;
  let rightEyeDead = false;
  let coreDead = false;
  let currentPhase = 0;
  let bossDead = false;

  window.addEventListener("keydown", (e) => {
    if (e.key === "F1") {
      e.preventDefault();
      debugVisible = !debugVisible;
      debugOverlay.classList.toggle("hidden", !debugVisible);
    }
  });

  function updateDebugUI(d) {
    if (!d) return;
    if (debugVisible) {
      debugOverlay.textContent =
        `[F1 DEBUG — 5s window]\n` +
        `erased/s : ${d.erased_per_sec}\n` +
        `regrown/s: ${d.regrown_per_sec}\n` +
        `net/s    : ${d.net_per_sec >= 0 ? "+" : ""}${d.net_per_sec}\n` +
        `alive px : ${d.alive_px} / 2355\n` +
        `NCA st/s : ${d.nca_steps_per_sec}\n` +
        `state    : ${d.window_state} (P${d.phase}) | caut=${d.perm_cautery_px}/353`;
    }
    const now = performance.now();
    if (debugVisible && now - lastDebugLogT >= 5000) {
      lastDebugLogT = now;
      console.log("[DEBUG 5s]", d);
    }
  }

  // Pixel Art mode renders crisp 64x64 boss art masked by the live NCA alpha/healing field
  // (freshly regrowing edges glow as living NCA tissue); toggle to RAW NCA anytime.
  let viewMode = "pixel"; // "pixel" | "raw"
  let spritePixels = null;
  let loadedSpriteBossId = -1;

  function loadBossSprite(id) {
    if (loadedSpriteBossId === id) return;
    loadedSpriteBossId = id;
    const img = new Image();
    img.onload = () => {
      const sc = document.createElement("canvas");
      sc.width = gridSize;
      sc.height = gridSize;
      const sctx = sc.getContext("2d");
      sctx.drawImage(img, 0, 0, gridSize, gridSize);
      spritePixels = sctx.getImageData(0, 0, gridSize, gridSize).data;
    };
    img.src = `sprites/boss_${id}.png`;
  }
  loadBossSprite(1);

  if (btnView) {
    btnView.addEventListener("click", () => {
      viewMode = viewMode === "pixel" ? "raw" : "pixel";
      btnView.textContent = viewMode === "pixel" ? "VIEW: PIXEL" : "VIEW: RAW NCA";
    });
  }

  const BOSS_NAMES = {
    1: "OBSIDIAN TITAN",
    2: "ABYSSAL GOLEM",
    3: "CRIMSON FIEND",
    4: "MOSS COLOSSUS",
    5: "TRI-EYE SPECTER",
    6: "BRONZE MINOTAUR",
    7: "IRON BEAST",
    8: "VOID WARLORD",
  };

  const params = new URLSearchParams(location.search);
  const defaultWs =
    params.get("server") ||
    (location.hostname === "localhost" || location.hostname === "127.0.0.1"
      ? `ws://${location.hostname}:8000/ws`
      : "wss://YOUR-SERVER-HOST/ws");
  serverInput.value = defaultWs;

  let ws = null;
  let gridSize = 64;
  let hpPct = 100;
  let bossId = 1;
  let night = 0;
  let learnedPlayers = 0;
  let myHits = 0;
  let energyMax = 6;
  let energyRefill = 1.5;
  let energy = 6;
  let wasEnergyFull = true;
  let lastEnergyT = performance.now();
  let dippedBelow80 = false;
  let wasDead = false;
  let tauntTimer = null;
  let lastRGBA = null;

  // Pixel FX: blocky particles & floating damage numbers
  let sparks = [];
  let floaters = [];

  if (btnSound && sfx) {
    btnSound.addEventListener("click", () => {
      const m = sfx.toggleMute();
      btnSound.textContent = m ? "SFX: OFF" : "SFX: ON";
      btnSound.classList.toggle("muted", m);
    });
  }

  function buildEnergySlots(count) {
    const n = Math.max(1, Math.round(count));
    energySlotsEl.style.gridTemplateColumns = `repeat(${n}, 1fr)`;
    energySlotsEl.innerHTML = "";
    for (let i = 0; i < n; i++) {
      const slot = document.createElement("div");
      slot.className = "energy-slot";
      slot.innerHTML = `<div class="energy-slot-fill"></div>`;
      energySlotsEl.appendChild(slot);
    }
  }
  buildEnergySlots(energyMax);

  function showTaunt(text) {
    tauntPop.textContent = text;
    tauntPop.classList.remove("hidden");
    clearTimeout(tauntTimer);
    tauntTimer = setTimeout(() => tauntPop.classList.add("hidden"), 1500);
  }

  function triggerShake() {
    arenaBox.classList.remove("shake");
    void arenaBox.offsetWidth;
    arenaBox.classList.add("shake");
  }

  function spawnHitFX(cx, cy, isCrit) {
    const colors = isCrit ? ["#f5b935", "#ffffff", "#ff5e7e"] : ["#ff5e7e", "#f5b935", "#3de0f0"];
    const count = isCrit ? 12 : 7;
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 1.8 + Math.random() * (isCrit ? 5.2 : 3.4);
      sparks.push({
        x: cx,
        y: cy,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 1.2,
        size: isCrit ? 8 : 6,
        col: colors[i % colors.length],
        life: 1.0,
      });
    }
    floaters.push({
      x: cx + (Math.random() - 0.5) * 18,
      y: cy - 10,
      text: isCrit ? "CRIT!" : "-1",
      col: isCrit ? "#f5b935" : "#ffffff",
      life: 1.0,
    });
  }

  function updateXLink() {
    const day = night + 1;
    const text = `I hit The Inevitable ${myHits} times. It's at ${hpPct.toFixed(0)}%. Day ${day}.`;
    const url = location.href.split("?")[0];
    btnXShare.href = `https://x.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(url)}`;
  }

  function httpBaseFromWs(wsUrl) {
    return wsUrl.replace(/^wss:/, "https:").replace(/^ws:/, "http:").replace(/\/ws\/?$/, "");
  }

  async function loadHallOfKills(wsUrl) {
    try {
      const r = await fetch(`${httpBaseFromWs(wsUrl)}/api/hall-of-kills`);
      if (!r.ok) return;
      const items = await r.json();
      if (!items.length) {
        hallList.textContent = "No bosses slain yet. Gather a squad!";
        return;
      }
      hallList.innerHTML = items
        .slice(0, 10)
        .map((k) => {
          const rCount = Math.max(1, k.players_ever || 1);
          const rLabel = rCount === 1 ? "1 raider" : `${rCount} raiders`;
          return (
            `<div class="hall-item"><strong>BOSS #${k.boss_id}</strong> (Night ${k.night}) &mdash; ` +
            `${k.total_hits.toLocaleString()} hits by ${rLabel}. Final blow: Player #${k.final_hit_player_number}</div>`
          );
        })
        .join("");
    } catch {}
  }

  function drawScene() {
    if (lastRGBA) {
      const imgData = offCtx.createImageData(gridSize, gridSize);
      const dst = imgData.data;
      const bgR = 17, bgG = 14, bgB = 23;
      const usePixel = viewMode === "pixel" && spritePixels && spritePixels.length === gridSize * gridSize * 4;

      for (let i = 0; i < gridSize * gridSize; i++) {
        const o = i * 4;
        const ncaA = lastRGBA[o + 3] / 255;

        if (usePixel) {
          const spA = spritePixels[o + 3] / 255;
          if (ncaA <= 0.1) {
            dst[o] = bgR; dst[o + 1] = bgG; dst[o + 2] = bgB; dst[o + 3] = 255;
          } else if (spA > 0.08) {
            // Un-premultiply target sprite color and mask by live NCA health
            const sr = Math.min(255, spritePixels[o] / Math.max(spA, 0.05));
            const sg = Math.min(255, spritePixels[o + 1] / Math.max(spA, 0.05));
            const sb = Math.min(255, spritePixels[o + 2] / Math.max(spA, 0.05));
            // Freshly regrowing frontier (0.1 < ncaA < 0.78) glows luminous cyan-gold!
            const healGlow = ncaA < 0.78 ? (1.0 - (ncaA - 0.1) / 0.68) * 0.65 : 0;
            const vis = Math.min(1, ncaA * spA * 1.25);
            const r = sr * (1 - healGlow) + 61 * healGlow;
            const g = sg * (1 - healGlow) + 224 * healGlow;
            const b = sb * (1 - healGlow) + 240 * healGlow;
            dst[o] = Math.min(255, r * vis + bgR * (1 - vis)) | 0;
            dst[o + 1] = Math.min(255, g * vis + bgG * (1 - vis)) | 0;
            dst[o + 2] = Math.min(255, b * vis + bgB * (1 - vis)) | 0;
            dst[o + 3] = 255;
          } else {
            // Subtle aura where living NCA cells extend slightly past sprite outline
            const aura = ncaA * 0.25;
            dst[o] = (bgR + 90 * aura) | 0;
            dst[o + 1] = (bgG + 40 * aura) | 0;
            dst[o + 2] = (bgB + 140 * aura) | 0;
            dst[o + 3] = 255;
          }
        } else {
          dst[o] = Math.min(255, lastRGBA[o] + (1 - ncaA) * bgR) | 0;
          dst[o + 1] = Math.min(255, lastRGBA[o + 1] + (1 - ncaA) * bgG) | 0;
          dst[o + 2] = Math.min(255, lastRGBA[o + 2] + (1 - ncaA) * bgB) | 0;
          dst[o + 3] = 255;
        }
      }
      offCtx.putImageData(imgData, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
    }

    // Weak-spot pixel target brackets (teaches eyes -> core mechanic visually)
    if (!bossDead && bossId === 1) {
      const sc = canvas.width / gridSize;
      const pulse = 0.65 + 0.35 * Math.sin(performance.now() * 0.008);
      const drawTarget = (gx, gy, rCells, color, label) => {
        const cx = gx * sc, cy = gy * sc, rad = (rCells + 1.2) * sc;
        const arm = 7;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = pulse;
        ctx.lineWidth = 3;
        // 4 pixel corner brackets
        const corners = [
          [-1, -1], [1, -1], [1, 1], [-1, 1],
        ];
        for (const [sx, sy] of corners) {
          const x = cx + sx * rad, y = cy + sy * rad;
          ctx.beginPath();
          ctx.moveTo(x - sx * arm, y);
          ctx.lineTo(x, y);
          ctx.lineTo(x, y - sy * arm);
          ctx.stroke();
        }
        if (label) {
          ctx.font = 'bold 9px "Press Start 2P", monospace';
          ctx.textAlign = "center";
          ctx.fillStyle = color;
          ctx.fillText(label, cx, cy - rad - 5);
        }
        ctx.restore();
      };

      const near66 = hpPct <= 70 && !leftEyeDead;
      const near33 = hpPct <= 40 && leftEyeDead && !rightEyeDead;
      if (!leftEyeDead) drawTarget(28, 12, 2.2, "#f5b935", near66 ? "EYE" : "");
      if (!rightEyeDead) drawTarget(35, 12, 2.2, "#f5b935", near33 ? "EYE" : "");
      if (leftEyeDead && rightEyeDead && !coreDead) {
        drawTarget(32, 29, 3.2, "#ff5e7e", "CORE!");
      }
    }

    // Cauterize hold-to-charge ring (0 -> 600ms)
    if (holdStartGrid && holdCurrentCanvas && !bossDead) {
      const held = performance.now() - holdStartT;
      const frac = Math.min(1, held / 600);
      if (held > 110) {
        ctx.save();
        ctx.strokeStyle = frac >= 1 ? "#ff7a2e" : "#3de0f0";
        ctx.lineWidth = frac >= 1 ? 4 : 3;
        ctx.beginPath();
        ctx.arc(holdCurrentCanvas.x, holdCurrentCanvas.y, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * frac);
        ctx.stroke();
        if (frac >= 1) {
          ctx.font = 'bold 10px "Press Start 2P", monospace';
          ctx.textAlign = "center";
          ctx.fillStyle = "#ff9a3d";
          ctx.fillText("CAUTERIZE!", holdCurrentCanvas.x, holdCurrentCanvas.y - 24);
        }
        ctx.restore();
      }
    }

    // Fiery cauterize slash trails
    const nowT = performance.now();
    slashTrails = slashTrails.filter((s) => nowT - s.t < 320);
    for (const s of slashTrails) {
      const a = 1 - (nowT - s.t) / 320;
      ctx.save();
      ctx.strokeStyle = `rgba(255, 130, 42, ${a})`;
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(s.x0, s.y0);
      ctx.lineTo(s.x1, s.y1);
      ctx.stroke();
      ctx.restore();
    }

    // Draw square pixel sparks
    for (let i = sparks.length - 1; i >= 0; i--) {
      const p = sparks[i];
      p.x += p.vx;
      p.y += p.vy;
      p.vy += 0.25;
      p.life -= 0.055;
      if (p.life <= 0) {
        sparks.splice(i, 1);
        continue;
      }
      ctx.fillStyle = p.col;
      ctx.globalAlpha = Math.max(0, p.life);
      ctx.fillRect(p.x | 0, p.y | 0, p.size, p.size);
    }

    // Draw floating pixel damage numbers
    ctx.font = 'bold 16px "Press Start 2P", monospace';
    ctx.textAlign = "center";
    for (let i = floaters.length - 1; i >= 0; i--) {
      const f = floaters[i];
      f.y -= 1.6;
      f.life -= 0.035;
      if (f.life <= 0) {
        floaters.splice(i, 1);
        continue;
      }
      ctx.globalAlpha = Math.max(0, f.life);
      ctx.fillStyle = "#09080c";
      ctx.fillText(f.text, (f.x | 0) + 2, (f.y | 0) + 2);
      ctx.fillStyle = f.col;
      ctx.fillText(f.text, f.x | 0, f.y | 0);
    }
    ctx.globalAlpha = 1.0;
  }

  function connect(wsUrl) {
    if (ws) { try { ws.close(); } catch {} }
    connDot.classList.remove("online");
    connStatus.textContent = `Connecting to ${wsUrl}...`;

    try {
      ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
    } catch (e) {
      connStatus.textContent = `Invalid URL: ${e}`;
      return;
    }

    ws.onopen = () => {
      connDot.classList.add("online");
      connStatus.textContent = "LIVE RAID CONNECTED";
      loadHallOfKills(wsUrl);
    };

    ws.onclose = () => {
      connDot.classList.remove("online");
      connStatus.textContent = "Disconnected — click LINK to retry";
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const msg = JSON.parse(ev.data);
        if (msg.type === "welcome") {
          playerChip.textContent = `PLAYER #${msg.player_number}`;
          energyMax = msg.status.energy_max || 6;
          energyRefill = msg.status.energy_refill_per_sec || 1.5;
          energy = energyMax;
          buildEnergySlots(energyMax);
          gridSize = msg.status.grid_size || 64;
          off.width = gridSize;
          off.height = gridSize;
        } else if (msg.type === "ack") {
          energy = msg.energy;
          lastEnergyT = performance.now();
          if (msg.debug) updateDebugUI(msg.debug);
        } else if (msg.type === "debug" && msg.debug) {
          updateDebugUI(msg.debug);
        }
        return;
      }

      const dv = new DataView(ev.data);
      const hpBp = dv.getUint32(4, true);
      const players = dv.getUint32(8, true);
      const totalHits = dv.getUint32(12, true);
      bossId = dv.getUint32(16, true);
      loadBossSprite(bossId);
      night = dv.getUint32(20, true);
      const flags = dv.getUint32(24, true);
      learnedPlayers = dv.getUint32(28, true);
      const isDead = (flags & 1) === 1;
      const isRegrowing = ((flags >> 1) & 1) === 1;
      const isStaggered = ((flags >> 2) & 1) === 1;
      leftEyeDead = ((flags >> 3) & 1) === 1;
      rightEyeDead = ((flags >> 4) & 1) === 1;
      coreDead = ((flags >> 5) & 1) === 1;
      const phase = (flags >> 6) & 3;
      currentPhase = phase;
      bossDead = isDead;
      const isEnraged = ((flags >> 8) & 1) === 1;
      const isEnduring = ((flags >> 9) & 1) === 1;

      if (arenaBox) arenaBox.classList.toggle("enraged", isEnraged && !isDead);
      if (regenInd) {
        if (isDead) {
          regenInd.textContent = "SLAIN";
          regenInd.className = "regen-ind enraged";
        } else if (isEnduring) {
          regenInd.textContent = "ENDURES";
          regenInd.className = "regen-ind enraged";
        } else if (isEnraged) {
          regenInd.textContent = "ENRAGED 2X";
          regenInd.className = "regen-ind enraged";
        } else if (isRegrowing) {
          regenInd.textContent = "REGROWING";
          regenInd.className = "regen-ind pulsing";
        } else {
          regenInd.textContent = isStaggered ? "STAGGERED" : "WOUND OPEN";
          regenInd.className = "regen-ind off";
        }
      }
      if (isEnduring) {
        showTaunt("THE INEVITABLE ENDURES");
      }
      if (floorTick66) floorTick66.classList.toggle("broken", phase >= 1);
      if (floorTick33) floorTick33.classList.toggle("broken", phase >= 3);

      const prevHp = hpPct;
      hpPct = hpBp / 100.0;
      bossNameEl.textContent = `BOSS #${bossId} · ${BOSS_NAMES[bossId] || "ANCIENT TITAN"}`;
      hpVal.textContent = `${hpPct.toFixed(1)}% HP`;
      hpBar.style.width = `${Math.max(0, Math.min(100, hpPct))}%`;
      onlineVal.textContent = players.toLocaleString();
      hitsVal.textContent = totalHits.toLocaleString();

      nightBanner.textContent =
        night > 0
          ? `NIGHT ${night} · LEARNED FROM ${learnedPlayers.toLocaleString()} RAIDERS`
          : `BOSS #${bossId} · NIGHT 0 · CLICK TO RAID TOGETHER`;

      if (hpPct < 80) dippedBelow80 = true;
      if (dippedBelow80 && hpPct >= 90 && !isDead) {
        dippedBelow80 = false;
        showTaunt("Phir se?");
        if (sfx) sfx.regrow();
      } else if (prevHp - hpPct >= 1.2 && !isDead) {
        showTaunt("Bas itna hi?");
        if (sfx) sfx.tauntHit();
      }

      if (isDead) {
        if (!wasDead && sfx) sfx.death();
        wasDead = true;
        deathOverlay.classList.remove("hidden");
        deathSub.textContent = `Boss #${bossId} fell after ${totalHits.toLocaleString()} hits. Next boss spawns at 00:00 IST.`;
        loadHallOfKills(wsUrl);
      } else {
        wasDead = false;
        deathOverlay.classList.add("hidden");
      }

      lastRGBA = new Uint8Array(ev.data, 32);
      updateXLink();
    };
  }

  function pointerToGrid(ev) {
    const rect = canvas.getBoundingClientRect();
    const nx = (ev.clientX - rect.left) / rect.width;
    const ny = (ev.clientY - rect.top) / rect.height;
    return {
      nx,
      ny,
      gx: Math.max(0, Math.min(gridSize - 1, nx * gridSize)),
      gy: Math.max(0, Math.min(gridSize - 1, ny * gridSize)),
    };
  }

  canvas.addEventListener("pointerdown", (ev) => {
    holdStartT = performance.now();
    holdStartGrid = pointerToGrid(ev);
    holdCurrentCanvas = { x: holdStartGrid.nx * canvas.width, y: holdStartGrid.ny * canvas.height };
    canvas.setPointerCapture(ev.pointerId);
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (!holdStartGrid) return;
    const g = pointerToGrid(ev);
    holdCurrentCanvas = { x: g.nx * canvas.width, y: g.ny * canvas.height };
  });

  canvas.addEventListener("pointerup", (ev) => {
    if (!ws || ws.readyState !== WebSocket.OPEN || !holdStartGrid) return;
    const heldMs = performance.now() - holdStartT;
    const endG = pointerToGrid(ev);
    const startG = holdStartGrid;
    holdStartGrid = null;
    holdCurrentCanvas = null;

    if (energy < 1) {
      if (sfx) sfx.empty();
      return;
    }

    const isCauterize = heldMs >= 600;
    if (isCauterize) {
      ws.send(JSON.stringify({
        type: "cauterize",
        x0: Number(startG.gx.toFixed(2)),
        y0: Number(startG.gy.toFixed(2)),
        x1: Number(endG.gx.toFixed(2)),
        y1: Number(endG.gy.toFixed(2)),
      }));
      slashTrails.push({
        x0: startG.nx * canvas.width,
        y0: startG.ny * canvas.height,
        x1: endG.nx * canvas.width,
        y1: endG.ny * canvas.height,
        t: performance.now(),
      });
    } else {
      ws.send(JSON.stringify({ x: Number(endG.gx.toFixed(2)), y: Number(endG.gy.toFixed(2)) }));
    }

    energy = Math.max(0, energy - 1);
    wasEnergyFull = false;
    myHits++;
    myHitsVal.textContent = myHits.toLocaleString();

    const isCrit = isCauterize || myHits % 5 === 0;
    spawnHitFX(endG.nx * canvas.width, endG.ny * canvas.height, isCrit);
    triggerShake();
    if (sfx) sfx.hit(isCrit);
    if (myHits % 12 === 0) {
      showTaunt("Bas itna hi?");
      if (sfx) sfx.tauntHit();
    }
    updateXLink();
  });

  // Poll debug stats once per second when F1 overlay is open
  setInterval(() => {
    if (debugVisible && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "debug" }));
    }
  }, 1000);
  document.getElementById("btn-connect").addEventListener("click", () => connect(serverInput.value.trim()));
  document.getElementById("btn-hall").addEventListener("click", () => {
    hallList.scrollIntoView({ behavior: "smooth" });
    loadHallOfKills(serverInput.value.trim());
  });

  // Pixel RPG Share Card (1200x630)
  document.getElementById("btn-share-card").addEventListener("click", () => {
    const c = document.createElement("canvas");
    c.width = 1200;
    c.height = 630;
    const g = c.getContext("2d");
    g.fillStyle = "#16141a";
    g.fillRect(0, 0, 1200, 630);
    g.strokeStyle = "#f5b935";
    g.lineWidth = 8;
    g.strokeRect(20, 20, 1160, 590);

    g.imageSmoothingEnabled = false;
    g.drawImage(canvas, 680, 75, 460, 460);

    g.fillStyle = "#f5b935";
    g.font = "bold 26px monospace";
    g.fillText("THE INEVITABLE · PIXEL BOSS RAID", 64, 118);

    g.fillStyle = "#f3f0ea";
    g.font = "900 52px monospace";
    g.fillText("I hit The Inevitable", 64, 225);
    g.fillStyle = "#e03c3c";
    g.fillText(`${myHits.toLocaleString()} times.`, 64, 295);

    g.fillStyle = "#3de0f0";
    g.font = "bold 36px monospace";
    g.fillText(`HP: ${hpPct.toFixed(1)}% · Day ${night + 1}`, 64, 385);

    g.fillStyle = "#b0a9bf";
    g.font = "22px monospace";
    g.fillText(`Boss #${bossId} · Night ${night}: learned from ${learnedPlayers.toLocaleString()} raiders`, 64, 465);
    g.fillText("adityap700.github.io/pattachitra-nca/inevitable/", 64, 545);

    const a = document.createElement("a");
    a.href = c.toDataURL("image/png");
    a.download = `the-inevitable-day${night + 1}.png`;
    a.click();
    if (sfx) sfx.share();
  });

  // Main animation loop: smooth segmented energy blocks + 60fps FX rendering
  function tick(now) {
    const dt = (now - lastEnergyT) / 1000;
    lastEnergyT = now;
    energy = Math.min(energyMax, energy + dt * energyRefill);

    if (!wasEnergyFull && energy >= energyMax - 0.01) {
      wasEnergyFull = true;
      if (sfx && myHits > 0) sfx.energyFull();
    }

    energyText.textContent = `${Math.floor(energy)} / ${energyMax}`;
    const fills = energySlotsEl.querySelectorAll(".energy-slot-fill");
    fills.forEach((el, idx) => {
      const fill = Math.max(0, Math.min(1, energy - idx));
      el.style.width = `${(fill * 100).toFixed(0)}%`;
    });

    drawScene();
    requestAnimationFrame(tick);
  }

  updateXLink();
  requestAnimationFrame(tick);
  if (!defaultWs.includes("YOUR-SERVER-HOST")) connect(defaultWs);
})();
