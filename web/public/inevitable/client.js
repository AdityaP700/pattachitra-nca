/**
 * The Inevitable — Live Multiplayer NCA Boss Browser Client (M6)
 * Lightweight vanilla JS (<10 KB): binary WebSocket frames, energy bar,
 * "Bas itna hi?" / "Phir se?" taunts, Hall of Kills, and PNG Share Card + X post.
 */
(() => {
  const canvas = document.getElementById("boss-canvas");
  const ctx = canvas.getContext("2d");
  const off = document.createElement("canvas");
  off.width = 64;
  off.height = 64;
  const offCtx = off.getContext("2d");

  const connDot = document.getElementById("conn-dot");
  const nightBanner = document.getElementById("night-banner");
  const playerChip = document.getElementById("player-chip");
  const hpVal = document.getElementById("hp-val");
  const hpBar = document.getElementById("hp-bar");
  const onlineVal = document.getElementById("online-val");
  const hitsVal = document.getElementById("hits-val");
  const myHitsVal = document.getElementById("my-hits-val");
  const energyText = document.getElementById("energy-text");
  const energyBar = document.getElementById("energy-bar");
  const tauntPop = document.getElementById("taunt-pop");
  const deathOverlay = document.getElementById("death-overlay");
  const deathSub = document.getElementById("death-sub");
  const hallList = document.getElementById("hall-list");
  const serverInput = document.getElementById("server-url");
  const connStatus = document.getElementById("conn-status");
  const btnXShare = document.getElementById("btn-x-share");
  const btnSound = document.getElementById("btn-sound");
  const sfx = window.BossSFX;
  let wasDead = false;

  if (btnSound && sfx) {
    btnSound.addEventListener("click", () => {
      const m = sfx.toggleMute();
      btnSound.textContent = m ? "Sound: OFF" : "Sound: ON";
    });
  }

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
  let energyMax = 10;
  let energyRefill = 2;
  let energy = 10;
  let lastEnergyT = performance.now();
  let dippedBelow80 = false;
  let tauntTimer = null;
  let hitRipples = [];

  function showTaunt(text) {
    tauntPop.textContent = text;
    tauntPop.classList.remove("hidden");
    clearTimeout(tauntTimer);
    tauntTimer = setTimeout(() => tauntPop.classList.add("hidden"), 1500);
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
        hallList.textContent = "No bosses slain yet. Be the first crowd to wipe out every cell.";
        return;
      }
      hallList.innerHTML = items
        .slice(0, 10)
        .map(
          (k) =>
            `<div class="hall-item"><strong>Boss #${k.boss_id}</strong> (Night ${k.night}) &mdash; ` +
            `${k.total_hits.toLocaleString()} hits by ${k.players_ever} players. Final blow: Player #${k.final_hit_player_number}</div>`
        )
        .join("");
    } catch {}
  }

  function renderFrame(rgbaBytes) {
    const imgData = offCtx.createImageData(gridSize, gridSize);
    const dst = imgData.data;
    const bgR = 19, bgG = 14, bgB = 24;
    for (let i = 0; i < gridSize * gridSize; i++) {
      const o = i * 4;
      const a = rgbaBytes[o + 3] / 255;
      dst[o] = Math.min(255, rgbaBytes[o] + (1 - a) * bgR) | 0;
      dst[o + 1] = Math.min(255, rgbaBytes[o + 1] + (1 - a) * bgG) | 0;
      dst[o + 2] = Math.min(255, rgbaBytes[o + 2] + (1 - a) * bgB) | 0;
      dst[o + 3] = 255;
    }
    offCtx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);

    // Subtle local hit ripples
    const now = performance.now();
    hitRipples = hitRipples.filter((r) => now - r.t < 260);
    for (const r of hitRipples) {
      const p = (now - r.t) / 260;
      ctx.save();
      ctx.strokeStyle = `rgba(239, 68, 68, ${1 - p})`;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(r.cx, r.cy, 8 + p * 26, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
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
      connStatus.textContent = "Live connected";
      loadHallOfKills(wsUrl);
    };

    ws.onclose = () => {
      connDot.classList.remove("online");
      connStatus.textContent = "Disconnected — click Connect or wait to retry";
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const msg = JSON.parse(ev.data);
        if (msg.type === "welcome") {
          playerChip.textContent = `Player #${msg.player_number}`;
          energyMax = msg.status.energy_max || 10;
          energyRefill = msg.status.energy_refill_per_sec || 2;
          energy = energyMax;
          gridSize = msg.status.grid_size || 64;
          off.width = gridSize;
          off.height = gridSize;
        } else if (msg.type === "ack") {
          energy = msg.energy;
          lastEnergyT = performance.now();
        }
        return;
      }

      // Binary frame: 32B header (<4sIIIIIII) + 64*64*4 RGBA
      const dv = new DataView(ev.data);
      const hpBp = dv.getUint32(4, true);
      const players = dv.getUint32(8, true);
      const totalHits = dv.getUint32(12, true);
      bossId = dv.getUint32(16, true);
      night = dv.getUint32(20, true);
      const flags = dv.getUint32(24, true);
      learnedPlayers = dv.getUint32(28, true);
      const isDead = (flags & 1) === 1;

      const prevHp = hpPct;
      hpPct = hpBp / 100.0;
      hpVal.textContent = `${hpPct.toFixed(1)}%`;
      hpBar.style.width = `${Math.max(0, Math.min(100, hpPct))}%`;
      onlineVal.textContent = players.toLocaleString();
      hitsVal.textContent = totalHits.toLocaleString();

      nightBanner.textContent =
        night > 0
          ? `Night ${night}: learned from ${learnedPlayers.toLocaleString()} of you`
          : `Boss #${bossId} · Night 0 · Strike together`;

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
        deathSub.textContent = `Boss #${bossId} was wiped out after ${totalHits.toLocaleString()} hits. A new boss spawns at 00:00 IST.`;
        loadHallOfKills(wsUrl);
      } else {
        wasDead = false;
        deathOverlay.classList.add("hidden");
      }

      renderFrame(new Uint8Array(ev.data, 32));
      updateXLink();
    };
  }

  function sendHit(ev) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (energy < 1) {
      if (sfx) sfx.empty();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const nx = (ev.clientX - rect.left) / rect.width;
    const ny = (ev.clientY - rect.top) / rect.height;
    const gx = Math.max(0, Math.min(gridSize - 1, nx * gridSize));
    const gy = Math.max(0, Math.min(gridSize - 1, ny * gridSize));
    ws.send(JSON.stringify({ x: Number(gx.toFixed(2)), y: Number(gy.toFixed(2)) }));
    energy = Math.max(0, energy - 1);
    myHits++;
    myHitsVal.textContent = myHits.toLocaleString();
    hitRipples.push({ cx: nx * canvas.width, cy: ny * canvas.height, t: performance.now() });
    if (sfx) sfx.hit();
    if (myHits % 12 === 0) {
      showTaunt("Bas itna hi?");
      if (sfx) sfx.tauntHit();
    }
    updateXLink();
  }

  canvas.addEventListener("pointerdown", sendHit);
  document.getElementById("btn-connect").addEventListener("click", () => connect(serverInput.value.trim()));
  document.getElementById("btn-hall").addEventListener("click", () => {
    hallList.scrollIntoView({ behavior: "smooth" });
    loadHallOfKills(serverInput.value.trim());
  });

  // Share Card PNG generator (1200x630)
  document.getElementById("btn-share-card").addEventListener("click", () => {
    const c = document.createElement("canvas");
    c.width = 1200;
    c.height = 630;
    const g = c.getContext("2d");
    g.fillStyle = "#110d16";
    g.fillRect(0, 0, 1200, 630);
    g.strokeStyle = "#f59e0b";
    g.lineWidth = 4;
    g.strokeRect(20, 20, 1160, 590);

    // Draw current boss sprite on right
    g.imageSmoothingEnabled = false;
    g.drawImage(canvas, 680, 75, 460, 460);

    g.fillStyle = "#f59e0b";
    g.font = "bold 28px system-ui, sans-serif";
    g.fillText("THE INEVITABLE · LIVE NCA BOSS", 64, 118);

    g.fillStyle = "#f3edf7";
    g.font = "900 54px system-ui, sans-serif";
    g.fillText(`I hit The Inevitable`, 64, 225);
    g.fillStyle = "#ef4444";
    g.fillText(`${myHits.toLocaleString()} times.`, 64, 295);

    g.fillStyle = "#f3edf7";
    g.font = "bold 36px system-ui, sans-serif";
    g.fillText(`It's at ${hpPct.toFixed(1)}% HP. Day ${night + 1}.`, 64, 385);

    g.fillStyle = "#a699b0";
    g.font = "24px system-ui, sans-serif";
    g.fillText(`Boss #${bossId} · Night ${night}: learned from ${learnedPlayers.toLocaleString()} players`, 64, 465);
    g.fillText("adityap700.github.io/pattachitra-nca/inevitable/", 64, 545);

    const a = document.createElement("a");
    a.href = c.toDataURL("image/png");
    a.download = `the-inevitable-day${night + 1}.png`;
    a.click();
    if (sfx) sfx.share();
  });

  // Smooth client-side energy bar refill
  function energyTick(now) {
    const dt = (now - lastEnergyT) / 1000;
    lastEnergyT = now;
    energy = Math.min(energyMax, energy + dt * energyRefill);
    energyText.textContent = `${Math.floor(energy)} / ${energyMax}`;
    energyBar.style.width = `${(energy / energyMax) * 100}%`;
    requestAnimationFrame(energyTick);
  }

  updateXLink();
  requestAnimationFrame(energyTick);
  if (!defaultWs.includes("YOUR-SERVER-HOST")) connect(defaultWs);
})();
