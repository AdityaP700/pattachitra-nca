/**
 * Doomsday Mode — Adaptive Villain NCA Browser Game (D5 & D6)
 *
 * Reuses the exact GrowingNCA 16ch / 3x3 Sobel / 128-hidden update rule with:
 * - 10s ATTACK phase -> 300-step HEAL phase -> JUDGE (<50% kills -> IT ADAPTED)
 * - 4 weapons: Brush (0s), Slash (2s), Bomb (5s), Scramble (5s)
 * - Red hit flash + luminous glow on regrowing cells, nearest-neighbour 512x512 upscale
 * - WebM round recorder + one-tap Share link + Attack Masks JSON export (for villain/adapt.py)
 */

class DoomsdayNCA {
  constructor(model) {
    this.loadModel(model);
  }

  loadModel(model) {
    this.C = model.channel_n;
    this.H_dim = model.hidden_n;
    this.P = model.perception_n;
    this.fireRate = model.fire_rate ?? 0.5;
    this.W = model.grid_size;
    this.H = model.grid_size;
    this.seedPos = model.seed_pos || [this.H >> 1, this.W >> 1];

    this.fc0W = new Float32Array(this.H_dim * this.P);
    for (let h = 0; h < this.H_dim; h++) {
      const row = model.fc0_weight[h];
      for (let p = 0; p < this.P; p++) this.fc0W[h * this.P + p] = row[p];
    }
    this.fc0B = new Float32Array(model.fc0_bias);
    this.fc1W = new Float32Array(this.C * this.H_dim);
    for (let c = 0; c < this.C; c++) {
      const row = model.fc1_weight[c];
      for (let h = 0; h < this.H_dim; h++) this.fc1W[c * this.H_dim + h] = row[h];
    }

    const N = this.H * this.W;
    this.state = new Float32Array(N * this.C);
    this.nextState = new Float32Array(N * this.C);
    this.preAlive = new Uint8Array(N);
    this.hitFlash = new Float32Array(N);
    this.regrowGlow = new Float32Array(N);
    this.roundAttackMask = new Uint8Array(N);
    this.roundHasScramble = false;
    this.perceiveBuf = new Float32Array(this.P);
    this.hiddenBuf = new Float32Array(this.H_dim);
    this.referenceRGBA = null;
    this.seedAndGrow(140);
  }

  seed() {
    this.state.fill(0);
    this.hitFlash.fill(0);
    this.regrowGlow.fill(0);
    const [sy, sx] = this.seedPos;
    const base = (sy * this.W + sx) * this.C;
    for (let c = 3; c < this.C; c++) this.state[base + c] = 1.0;
  }

  seedAndGrow(steps = 140) {
    this.seed();
    for (let i = 0; i < steps; i++) this.step(false);
    // Capture clean reference RGBA if external target isn't loaded
    if (!this.referenceRGBA) {
      this.referenceRGBA = new Float32Array(this.H * this.W * 4);
      for (let i = 0; i < this.H * this.W; i++) {
        const b = i * this.C;
        this.referenceRGBA[i * 4] = this.state[b];
        this.referenceRGBA[i * 4 + 1] = this.state[b + 1];
        this.referenceRGBA[i * 4 + 2] = this.state[b + 2];
        this.referenceRGBA[i * 4 + 3] = this.state[b + 3];
      }
    }
    this.regrowGlow.fill(0);
  }

  setTargetReference(rgbaUint8, width, height) {
    if (width !== this.W || height !== this.H) return;
    this.referenceRGBA = new Float32Array(this.H * this.W * 4);
    for (let i = 0; i < rgbaUint8.length; i++) this.referenceRGBA[i] = rgbaUint8[i] / 255.0;
  }

  resetRoundMask() {
    this.roundAttackMask.fill(0);
    this.roundHasScramble = false;
  }

  applyCircle(cx, cy, radius, scramble = false) {
    const r2 = radius * radius;
    const y0 = Math.max(0, Math.floor(cy - radius));
    const y1 = Math.min(this.H - 1, Math.ceil(cy + radius));
    const x0 = Math.max(0, Math.floor(cx - radius));
    const x1 = Math.min(this.W - 1, Math.ceil(cx + radius));
    if (scramble) this.roundHasScramble = true;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx, dy = y - cy;
        if (dx * dx + dy * dy <= r2) {
          const idx = y * this.W + x;
          const base = idx * this.C;
          this.roundAttackMask[idx] = 1;
          this.hitFlash[idx] = 1.0;
          if (scramble) {
            for (let c = 0; c < this.C; c++) this.state[base + c] = Math.random() * 2 - 1;
            this.state[base + 3] = 0.25 + Math.random() * 0.75;
          } else {
            for (let c = 0; c < this.C; c++) this.state[base + c] = 0;
          }
        }
      }
    }
  }

  applySlash(x0, y0, x1, y1, halfWidth = 2.6) {
    const dx = x1 - x0, dy = y1 - y0;
    const len2 = dx * dx + dy * dy + 1e-6;
    const hw2 = halfWidth * halfWidth;
    for (let y = 0; y < this.H; y++) {
      for (let x = 0; x < this.W; x++) {
        const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / len2));
        const px = x0 + t * dx, py = y0 + t * dy;
        const dist2 = (x - px) * (x - px) + (y - py) * (y - py);
        if (dist2 <= hw2) {
          const idx = y * this.W + x;
          const base = idx * this.C;
          this.roundAttackMask[idx] = 1;
          this.hitFlash[idx] = 1.0;
          for (let c = 0; c < this.C; c++) this.state[base + c] = 0;
        }
      }
    }
  }

  computeRecoveryPct() {
    if (!this.referenceRGBA) return 100;
    const N = this.H * this.W;
    let fgTotal = 0, fgRecovered = 0;
    for (let i = 0; i < N; i++) {
      const refA = this.referenceRGBA[i * 4 + 3];
      if (refA <= 0.1) continue;
      fgTotal++;
      const b = i * this.C;
      const dr = this.state[b] - this.referenceRGBA[i * 4];
      const dg = this.state[b + 1] - this.referenceRGBA[i * 4 + 1];
      const db = this.state[b + 2] - this.referenceRGBA[i * 4 + 2];
      const da = this.state[b + 3] - refA;
      const rmse = Math.sqrt((dr * dr + dg * dg + db * db + da * da) * 0.25);
      if (rmse <= 0.18) fgRecovered++;
    }
    return fgTotal > 0 ? (fgRecovered / fgTotal) * 100 : 100;
  }

  exportMask2D() {
    const rows = [];
    for (let y = 0; y < this.H; y++) {
      const r = [];
      for (let x = 0; x < this.W; x++) r.push(this.roundAttackMask[y * this.W + x]);
      rows.push(r);
    }
    return rows;
  }

  step(trackVisuals = true) {
    const { H, W, C, H_dim, P, state, nextState, preAlive, perceiveBuf, hiddenBuf, fc0W, fc0B, fc1W, fireRate } = this;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let alive = 0;
        for (let dy = -1; dy <= 1 && !alive; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= W) continue;
            if (state[(ny * W + nx) * C + 3] > 0.1) { alive = 1; break; }
          }
        }
        preAlive[y * W + x] = alive;
      }
    }

    nextState.fill(0);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (!preAlive[idx]) continue;
        const base = idx * C;
        if (Math.random() > fireRate) {
          for (let c = 0; c < C; c++) nextState[base + c] = state[base + c];
          continue;
        }
        for (let c = 0; c < C; c++) {
          let sxVal = 0, syVal = 0;
          const ident = state[base + c];
          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= H) continue;
            const wy = dy === 0 ? 2 : 1;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              if (nx < 0 || nx >= W) continue;
              const v = state[(ny * W + nx) * C + c];
              if (dx !== 0) sxVal += (dx * wy) * v;
              if (dy !== 0) syVal += (dy * (dx === 0 ? 2 : 1)) * v;
            }
          }
          perceiveBuf[c * 3] = ident;
          perceiveBuf[c * 3 + 1] = sxVal * 0.125;
          perceiveBuf[c * 3 + 2] = syVal * 0.125;
        }
        for (let h = 0; h < H_dim; h++) {
          let acc = fc0B[h];
          const wOff = h * P;
          for (let p = 0; p < P; p++) acc += fc0W[wOff + p] * perceiveBuf[p];
          hiddenBuf[h] = acc > 0 ? acc : 0;
        }
        for (let c = 0; c < C; c++) {
          let acc = 0;
          const wOff = c * H_dim;
          for (let h = 0; h < H_dim; h++) acc += fc1W[wOff + h] * hiddenBuf[h];
          nextState[base + c] = state[base + c] + acc;
        }
      }
    }

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const base = idx * C;
        if (trackVisuals) {
          this.hitFlash[idx] *= 0.84;
          this.regrowGlow[idx] *= 0.88;
        }
        if (!preAlive[idx]) {
          for (let c = 0; c < C; c++) state[base + c] = 0;
          continue;
        }
        let alive = 0;
        for (let dy = -1; dy <= 1 && !alive; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= W) continue;
            if (nextState[(ny * W + nx) * C + 3] > 0.1) { alive = 1; break; }
          }
        }
        if (alive) {
          const prevA = state[base + 3];
          const newA = nextState[base + 3];
          if (trackVisuals && newA - prevA > 0.04) {
            this.regrowGlow[idx] = Math.min(1.0, this.regrowGlow[idx] + (newA - prevA) * 2.5);
          }
          for (let c = 0; c < C; c++) state[base + c] = nextState[base + c];
        } else {
          for (let c = 0; c < C; c++) state[base + c] = 0;
        }
      }
    }
  }

  render(ctx, offCanvas, offCtx, slashLine = null) {
    const { H, W, C, state, hitFlash, regrowGlow } = this;
    if (offCanvas.width !== W || offCanvas.height !== H) {
      offCanvas.width = W;
      offCanvas.height = H;
    }
    const img = offCtx.createImageData(W, H);
    const d = img.data;
    const bgR = 20 / 255, bgG = 15 / 255, bgB = 23 / 255;
    for (let i = 0; i < H * W; i++) {
      const b = i * C;
      const a = Math.max(0, Math.min(1, state[b + 3]));
      let r = state[b] + (1 - a) * bgR;
      let g = state[b + 1] + (1 - a) * bgG;
      let bl = state[b + 2] + (1 - a) * bgB;

      // Luminous cyan-gold glow on regrowing cells
      const glow = regrowGlow[i] * 0.45;
      if (glow > 0.01) {
        r += glow * 0.25;
        g += glow * 0.85;
        bl += glow * 0.95;
      }
      // Red flash on hit cells
      const hit = hitFlash[i];
      if (hit > 0.02) {
        r = r * (1 - hit) + 1.0 * hit;
        g = g * (1 - hit) + 0.14 * hit;
        bl = bl * (1 - hit) + 0.14 * hit;
      }

      d[i * 4] = Math.max(0, Math.min(255, (r * 255) | 0));
      d[i * 4 + 1] = Math.max(0, Math.min(255, (g * 255) | 0));
      d[i * 4 + 2] = Math.max(0, Math.min(255, (bl * 255) | 0));
      d[i * 4 + 3] = 255;
    }
    offCtx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offCanvas, 0, 0, ctx.canvas.width, ctx.canvas.height);

    // Draw live slash preview line while dragging
    if (slashLine) {
      ctx.save();
      ctx.strokeStyle = "rgba(255, 82, 82, 0.9)";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(slashLine.x0 * (ctx.canvas.width / W), slashLine.y0 * (ctx.canvas.height / H));
      ctx.lineTo(slashLine.x1 * (ctx.canvas.width / W), slashLine.y1 * (ctx.canvas.height / H));
      ctx.stroke();
      ctx.restore();
    }
  }
}

// --- Game Controller ---
const canvas = document.getElementById("doomsday-canvas");
const ctx = canvas.getContext("2d");
const offCanvas = document.createElement("canvas");
const offCtx = offCanvas.getContext("2d");

const hudStage = document.getElementById("hud-stage");
const hudPhase = document.getElementById("hud-phase");
const hudTimer = document.getElementById("hud-timer");
const hudRecovery = document.getElementById("hud-recovery");
const hudLives = document.getElementById("hud-lives");
const fpsBadge = document.getElementById("fps-badge");
const stageDesc = document.getElementById("stage-desc");
const recoveryBar = document.getElementById("recovery-bar");
const overlayBanner = document.getElementById("overlay-banner");
const overlayTitle = document.getElementById("overlay-title");
const overlaySub = document.getElementById("overlay-sub");
const previewBanner = document.getElementById("preview-banner");
const evalWrap = document.getElementById("eval-table-wrap");

const COOLDOWNS = { brush: 0, slash: 2000, bomb: 5000, scramble: 5000 };
let cooldownUntil = { brush: 0, slash: 0, bomb: 0, scramble: 0 };
let activeWeapon = "brush";

let stagesList = [];
let targetRef = null;
let modelCache = new Map();
let nca = null;

let currentStageIdx = 0;
let lives = 3;
let stage5Survivals = 0;
let phase = "IDLE"; // IDLE | ATTACK | HEAL | TRANSITION | GAMEOVER
let attackEndTime = 0;
let healStepsDone = 0;
const HEAL_TARGET_STEPS = 300;
let bestLowRecovery = 100;
let recordedAttacks = [];

// Pointer state
let isDown = false;
let slashStart = null;
let slashCurrent = null;

// MediaRecorder state
let mediaRecorder = null;
let recordedChunks = [];

function showOverlay(title, sub, durationMs = 0) {
  overlayTitle.textContent = title;
  overlaySub.textContent = sub;
  overlayBanner.classList.remove("hidden");
  if (durationMs > 0) {
    setTimeout(() => overlayBanner.classList.add("hidden"), durationMs);
  }
}

function updateHUD(now) {
  hudStage.textContent = `${currentStageIdx + 1} / ${Math.max(1, stagesList.length)}`;
  hudLives.innerHTML = "&#9829;".repeat(Math.max(0, lives)) + "&#9825;".repeat(Math.max(0, 3 - lives));

  if (phase === "ATTACK") {
    const rem = Math.max(0, (attackEndTime - now) / 1000);
    hudPhase.textContent = "ATTACK!";
    hudPhase.className = "hud-value phase-attack";
    hudTimer.textContent = `${rem.toFixed(1)}s`;
  } else if (phase === "HEAL") {
    hudPhase.textContent = "HEALING";
    hudPhase.className = "hud-value phase-heal";
    hudTimer.textContent = `${healStepsDone}/${HEAL_TARGET_STEPS}`;
  } else {
    hudPhase.textContent = phase;
    hudPhase.className = "hud-value";
    hudTimer.textContent = "10.0s";
  }

  if (nca) {
    const rec = nca.computeRecoveryPct();
    hudRecovery.textContent = `${rec.toFixed(0)}%`;
    recoveryBar.style.width = `${Math.max(0, Math.min(100, rec))}%`;
  }

  // Weapon cooldown badges
  for (const w of ["brush", "slash", "bomb", "scramble"]) {
    const el = document.getElementById(`cd-${w}`);
    const btn = document.querySelector(`.weapon-btn[data-weapon="${w}"]`);
    const rem = Math.max(0, cooldownUntil[w] - now);
    if (rem > 0) {
      el.textContent = `${(rem / 1000).toFixed(1)}s`;
      btn.classList.add("cooling");
    } else {
      el.textContent = w === "brush" ? "Ready" : "Ready";
      btn.classList.remove("cooling");
    }
  }
}

async function loadStage(idx) {
  currentStageIdx = Math.min(idx, stagesList.length - 1);
  const entry = stagesList[currentStageIdx];
  let model = modelCache.get(entry.file);
  if (!model) {
    const r = await fetch(entry.file);
    model = await r.json();
    modelCache.set(entry.file, model);
  }
  if (!nca) nca = new DoomsdayNCA(model);
  else nca.loadModel(model);

  if (targetRef) nca.setTargetReference(targetRef.rgba, targetRef.width, targetRef.height);
  stageDesc.innerHTML = `<strong>${entry.title || entry.label || entry.name}</strong><br/>Grid: ${model.grid_size}&times;${model.grid_size} &middot; ${model.channel_n}ch NCA`;
}

function startRound() {
  if (!nca || phase === "ATTACK" || phase === "HEAL") return;
  if (phase === "GAMEOVER") {
    lives = 3;
    stage5Survivals = 0;
    loadStage(0);
  }
  overlayBanner.classList.add("hidden");
  nca.resetRoundMask();
  cooldownUntil = { brush: 0, slash: 0, bomb: 0, scramble: 0 };
  phase = "ATTACK";
  attackEndTime = performance.now() + 10000;
  healStepsDone = 0;
}

async function judgeRound() {
  const rec = nca.computeRecoveryPct();
  bestLowRecovery = Math.min(bestLowRecovery, rec);
  recordedAttacks.push({
    stage: currentStageIdx + 1,
    recovery_pct: Number(rec.toFixed(2)),
    killed: rec < 50,
    has_scramble: nca.roundHasScramble,
    mask: nca.exportMask2D(),
  });

  if (rec < 50) {
    // Player killed it -> IT ADAPTED!
    stage5Survivals = 0;
    if (currentStageIdx < stagesList.length - 1) {
      phase = "TRANSITION";
      showOverlay("IT ADAPTED", `Recovery dropped to ${rec.toFixed(1)}%. Evolving to Stage ${currentStageIdx + 2}...`, 2200);
      await loadStage(currentStageIdx + 1);
      setTimeout(() => { phase = "IDLE"; }, 2200);
    } else {
      phase = "IDLE";
      showOverlay("STAGE 5 DEFEATED!", `You dropped Stage 5 to ${rec.toFixed(1)}%! Export your Attack JSON so villain/adapt.py can learn your move!`, 3500);
    }
  } else {
    // Villain survived
    lives--;
    if (currentStageIdx === stagesList.length - 1) {
      stage5Survivals++;
      if (stage5Survivals >= 3) {
        phase = "GAMEOVER";
        showOverlay("UNKILLABLE", `Stage 5 survived 3 attacks in a row (${rec.toFixed(1)}% recovery). Humanity loses.`, 0);
        return;
      }
    }
    if (lives <= 0) {
      phase = "GAMEOVER";
      showOverlay("DOOMSDAY PREVAILS", `It survived with ${rec.toFixed(1)}% recovery. Click Reset Game to try again.`, 0);
    } else {
      phase = "IDLE";
      showOverlay("IT SURVIVED", `Recovered ${rec.toFixed(1)}% (&ge; 50%). You lost a life!`, 1800);
    }
  }
}

// Weapon controls
document.querySelectorAll(".weapon-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeWeapon = btn.dataset.weapon;
    document.querySelectorAll(".weapon-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });
});

window.addEventListener("keydown", (e) => {
  const map = { "1": "brush", "2": "slash", "3": "bomb", "4": "scramble" };
  if (map[e.key]) {
    activeWeapon = map[e.key];
    document.querySelectorAll(".weapon-btn").forEach((b) => b.classList.toggle("active", b.dataset.weapon === activeWeapon));
  }
});

function toGrid(e) {
  const rect = canvas.getBoundingClientRect();
  return [
    ((e.clientX - rect.left) / rect.width) * nca.W,
    ((e.clientY - rect.top) / rect.height) * nca.H,
  ];
}

canvas.addEventListener("pointerdown", (e) => {
  if (!nca || phase !== "ATTACK") return;
  const now = performance.now();
  if (now < cooldownUntil[activeWeapon]) return;
  isDown = true;
  canvas.setPointerCapture(e.pointerId);
  const [gx, gy] = toGrid(e);

  if (activeWeapon === "brush") {
    nca.applyCircle(gx, gy, Math.max(2.5, nca.W * 0.06), false);
  } else if (activeWeapon === "bomb") {
    nca.applyCircle(gx, gy, nca.W * 0.25, false);
    cooldownUntil.bomb = now + COOLDOWNS.bomb;
  } else if (activeWeapon === "scramble") {
    nca.applyCircle(gx, gy, nca.W * 0.24, true);
    cooldownUntil.scramble = now + COOLDOWNS.scramble;
  } else if (activeWeapon === "slash") {
    slashStart = { x: gx, y: gy };
    slashCurrent = { x: gx, y: gy };
  }
});

canvas.addEventListener("pointermove", (e) => {
  if (!isDown || !nca || phase !== "ATTACK") return;
  const [gx, gy] = toGrid(e);
  if (activeWeapon === "brush") {
    nca.applyCircle(gx, gy, Math.max(2.5, nca.W * 0.06), false);
  } else if (activeWeapon === "slash" && slashStart) {
    slashCurrent = { x: gx, y: gy };
  }
});

canvas.addEventListener("pointerup", () => {
  if (activeWeapon === "slash" && slashStart && slashCurrent && phase === "ATTACK") {
    nca.applySlash(slashStart.x, slashStart.y, slashCurrent.x, slashCurrent.y, Math.max(2.2, nca.W * 0.055));
    cooldownUntil.slash = performance.now() + COOLDOWNS.slash;
  }
  isDown = false;
  slashStart = null;
  slashCurrent = null;
});

document.getElementById("btn-start").addEventListener("click", startRound);
document.getElementById("btn-reset").addEventListener("click", async () => {
  lives = 3;
  stage5Survivals = 0;
  phase = "IDLE";
  overlayBanner.classList.add("hidden");
  await loadStage(0);
});

// WebM Round Recorder
const btnRecord = document.getElementById("btn-record");
btnRecord.addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    btnRecord.textContent = "Record WebM";
    btnRecord.classList.remove("recording");
    return;
  }
  const stream = canvas.captureStream(30);
  recordedChunks = [];
  mediaRecorder = new MediaRecorder(stream, { mimeType: "video/webm" });
  mediaRecorder.ondataavailable = (ev) => { if (ev.data.size > 0) recordedChunks.push(ev.data); };
  mediaRecorder.onstop = () => {
    const blob = new Blob(recordedChunks, { type: "video/webm" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `doomsday-stage${currentStageIdx + 1}-round.webm`;
    a.click();
    URL.revokeObjectURL(url);
  };
  mediaRecorder.start();
  btnRecord.textContent = "Stop & Save WebM";
  btnRecord.classList.add("recording");
});

// One-tap Share Link
document.getElementById("btn-share").addEventListener("click", async () => {
  const url = new URL(window.location.href);
  url.searchParams.set("stage", String(currentStageIdx + 1));
  url.searchParams.set("best_low", bestLowRecovery.toFixed(0));
  const shareText = `I fought Doomsday Mode NCA up to Stage ${currentStageIdx + 1} (lowest recovery: ${bestLowRecovery.toFixed(0)}%)! Try to kill it: ${url.toString()}`;
  try {
    await navigator.clipboard.writeText(shareText);
    showOverlay("LINK COPIED!", "Paste your round summary anywhere to challenge friends.", 1400);
  } catch {
    prompt("Copy your share link:", shareText);
  }
});

// D6: Export Player Attack Masks JSON
document.getElementById("btn-export-attacks").addEventListener("click", () => {
  const payload = { exported_at: new Date().toISOString(), rounds: recordedAttacks };
  const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "doomsday_player_attacks.json";
  a.click();
  URL.revokeObjectURL(url);
});

// Render D3 Evaluation Table if present locally
async function loadEvalTable() {
  try {
    const r = await fetch("private_models/doomsday_eval.json");
    if (!r.ok) return;
    const data = await r.json();
    if (!data.stages || !data.stages.length) return;
    let html = "<table><thead><tr><th>Stage</th><th>50% Mean</th><th>70% Mean</th><th>Loss@200</th></tr></thead><tbody>";
    for (const s of data.stages) {
      html += `<tr><td>Stage ${s.stage}</td><td>${s.mean_recovery_50.toFixed(1)}%</td><td>${s.mean_recovery_70.toFixed(1)}%</td><td>${s.clean_loss_200.toFixed(4)}</td></tr>`;
    }
    html += "</tbody></table>";
    evalWrap.innerHTML = html;
  } catch {}
}

let frames = 0, lastFpsT = performance.now();
function loop(now) {
  if (nca) {
    if (phase === "ATTACK") {
      nca.step(true); // Alive & slightly fighting back during attack
      if (now >= attackEndTime) {
        phase = "HEAL";
        healStepsDone = 0;
      }
    } else if (phase === "HEAL") {
      // 3 steps per frame -> 300 heal steps in ~1.7s at 60fps
      for (let i = 0; i < 3 && healStepsDone < HEAL_TARGET_STEPS; i++) {
        nca.step(true);
        healStepsDone++;
      }
      if (healStepsDone >= HEAL_TARGET_STEPS) {
        phase = "TRANSITION";
        judgeRound();
      }
    } else if (phase === "IDLE") {
      nca.step(true);
    }

    const slashPreview = (isDown && activeWeapon === "slash" && slashStart && slashCurrent)
      ? { x0: slashStart.x, y0: slashStart.y, x1: slashCurrent.x, y1: slashCurrent.y }
      : null;
    nca.render(ctx, offCanvas, offCtx, slashPreview);
  }

  updateHUD(now);
  frames++;
  if (now - lastFpsT >= 500) {
    fpsBadge.textContent = `${((frames * 1000) / (now - lastFpsT)).toFixed(0)} fps`;
    frames = 0;
    lastFpsT = now;
  }
  requestAnimationFrame(loop);
}

async function init() {
  // Local-only mode: loads strictly from gitignored web/private_models/
  try {
    const r = await fetch("private_models/doomsday_manifest.json");
    if (r.ok) {
      const m = await r.json();
      if (m.stages && m.stages.length > 0) {
        stagesList = m.stages.map((s) => ({
          ...s,
          file: s.file.replace(/^models\//, "private_models/"),
        }));
        if (m.target && m.target.file) {
          const tf = m.target.file.replace(/^models\//, "private_models/");
          const tr = await fetch(tf);
          if (tr.ok) targetRef = await tr.json();
        }
      }
    }
  } catch {}

  if (!stagesList.length) {
    previewBanner.classList.remove("hidden");
    const r = await fetch("models/manifest.json");
    stagesList = await r.json();
  }

  await loadStage(0);
  loadEvalTable();
  requestAnimationFrame(loop);
}

init();
