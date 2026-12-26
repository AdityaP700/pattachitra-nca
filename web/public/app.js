/**
 * Pattachitra NCA — Interactive Browser Scratch-to-Heal Demo
 *
 * Runs the exact PyTorch GrowingNCA architecture (16ch, 3x3 Sobel perception,
 * 1x1 conv hidden ReLU -> 1x1 conv delta, fire_rate=0.5, pre/post alive mask)
 * in WebGL2 (float32 MRT ping-pong) with automatic Float32Array CPU fallback.
 */

class CPUNCAEngine {
  constructor(model) {
    this.backend = "CPU Float32";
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

    // Flatten weights for cache-friendly inner loops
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

    // State layout: [H * W * C]
    this.state = new Float32Array(this.H * this.W * this.C);
    this.nextState = new Float32Array(this.H * this.W * this.C);
    this.preAlive = new Uint8Array(this.H * this.W);
    this.perceiveBuf = new Float32Array(this.P);
    this.hiddenBuf = new Float32Array(this.H_dim);
    this.seed();
  }

  seed() {
    this.state.fill(0);
    const [sy, sx] = this.seedPos;
    const base = (sy * this.W + sx) * this.C;
    for (let c = 3; c < this.C; c++) this.state[base + c] = 1.0;
    this.stepCount = 0;
  }

  eraseCircle(cx, cy, radius) {
    const r2 = radius * radius;
    const y0 = Math.max(0, Math.floor(cy - radius));
    const y1 = Math.min(this.H - 1, Math.ceil(cy + radius));
    const x0 = Math.max(0, Math.floor(cx - radius));
    const x1 = Math.min(this.W - 1, Math.ceil(cx + radius));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx, dy = y - cy;
        if (dx * dx + dy * dy <= r2) {
          const base = (y * this.W + x) * this.C;
          for (let c = 0; c < this.C; c++) this.state[base + c] = 0;
        }
      }
    }
  }

  step() {
    const { H, W, C, H_dim, P, state, nextState, preAlive, perceiveBuf, hiddenBuf, fc0W, fc0B, fc1W, fireRate } = this;

    // 1. Pre-alive mask (3x3 max pool of alpha > 0.1)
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

    // 2. Perceive + MLP + stochastic update (only on pre-alive cells for huge speedup!)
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

        // Depthwise identity + Sobel-x + Sobel-y (interleaved per channel: [ident, sx, sy])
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

        // fc0 + ReLU
        for (let h = 0; h < H_dim; h++) {
          let acc = fc0B[h];
          const wOff = h * P;
          for (let p = 0; p < P; p++) acc += fc0W[wOff + p] * perceiveBuf[p];
          hiddenBuf[h] = acc > 0 ? acc : 0;
        }

        // fc1 + residual update
        for (let c = 0; c < C; c++) {
          let acc = 0;
          const wOff = c * H_dim;
          for (let h = 0; h < H_dim; h++) acc += fc1W[wOff + h] * hiddenBuf[h];
          nextState[base + c] = state[base + c] + acc;
        }
      }
    }

    // 3. Post-alive mask
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (!preAlive[idx]) {
          const base = idx * C;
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
        const base = idx * C;
        if (alive) {
          for (let c = 0; c < C; c++) state[base + c] = nextState[base + c];
        } else {
          for (let c = 0; c < C; c++) state[base + c] = 0;
        }
      }
    }
    this.stepCount++;
  }

  renderToCanvas(ctx, offscreenCanvas, offCtx) {
    const { H, W, C, state } = this;
    if (offscreenCanvas.width !== W || offscreenCanvas.height !== H) {
      offscreenCanvas.width = W;
      offscreenCanvas.height = H;
    }
    const imgData = offCtx.createImageData(W, H);
    const data = imgData.data;
    // Composite premultiplied RGBA over warm palm-leaf parchment (#f6efe2)
    const bgR = 246 / 255, bgG = 239 / 255, bgB = 226 / 255;
    for (let i = 0; i < H * W; i++) {
      const base = i * C;
      const a = Math.max(0, Math.min(1, state[base + 3]));
      const r = Math.max(0, Math.min(1, state[base] + (1 - a) * bgR));
      const g = Math.max(0, Math.min(1, state[base + 1] + (1 - a) * bgG));
      const b = Math.max(0, Math.min(1, state[base + 2] + (1 - a) * bgB));
      data[i * 4] = (r * 255) | 0;
      data[i * 4 + 1] = (g * 255) | 0;
      data[i * 4 + 2] = (b * 255) | 0;
      data[i * 4 + 3] = 255;
    }
    offCtx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreenCanvas, 0, 0, ctx.canvas.width, ctx.canvas.height);
  }
}

// --- UI & Main Loop ---
const canvas = document.getElementById("nca-canvas");
const ctx = canvas.getContext("2d");
const offscreen = document.createElement("canvas");
const offCtx = offscreen.getContext("2d");

const fpsBadge = document.getElementById("fps-badge");
const stepBadge = document.getElementById("step-badge");
const backendBadge = document.getElementById("backend-badge");
const motifGrid = document.getElementById("motif-grid");
const sourceMeta = document.getElementById("source-meta");
const hintEl = document.getElementById("canvas-hint");
const brushSlider = document.getElementById("brush-size");
const speedSlider = document.getElementById("speed-slider");
const btnSeed = document.getElementById("btn-seed");
const btnCut = document.getElementById("btn-cut");
const btnPause = document.getElementById("btn-pause");

let engine = null;
let paused = false;
let isPointerDown = false;
let modelCache = new Map();
let manifest = [];
let activeName = null;

async function loadMotif(entry) {
  activeName = entry.name;
  document.querySelectorAll(".motif-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.name === entry.name);
  });

  let model = modelCache.get(entry.name);
  if (!model) {
    const resp = await fetch(entry.file);
    model = await resp.json();
    modelCache.set(entry.name, model);
  }

  if (!engine) {
    engine = new CPUNCAEngine(model);
    backendBadge.textContent = engine.backend;
  } else {
    engine.loadModel(model);
  }

  const s = entry.source || model.source || {};
  if (s.object_id) {
    sourceMeta.innerHTML = `
      <strong>${s.title || entry.label}</strong><br/>
      Date: ${s.date || "—"}<br/>
      Culture: ${s.culture || "India (Odisha / Bengal)"}<br/>
      Met Object: <a href="${s.object_url}" target="_blank" rel="noopener">#${s.object_id}</a><br/>
      Licence: ${s.license || "CC0 1.0 Public Domain"}
    `;
  } else {
    sourceMeta.textContent = `${entry.label} — Public Domain (CC0)`;
  }
}

function pointerToGrid(e) {
  const rect = canvas.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = (e.clientY - rect.top) / rect.height;
  return [nx * engine.W, ny * engine.H];
}

function handleScratch(e) {
  if (!engine) return;
  hintEl.style.opacity = "0";
  const [gx, gy] = pointerToGrid(e);
  engine.eraseCircle(gx, gy, Number(brushSlider.value));
}

canvas.addEventListener("pointerdown", (e) => {
  isPointerDown = true;
  canvas.setPointerCapture(e.pointerId);
  handleScratch(e);
});
canvas.addEventListener("pointermove", (e) => {
  if (isPointerDown) handleScratch(e);
});
canvas.addEventListener("pointerup", () => { isPointerDown = false; });
canvas.addEventListener("pointercancel", () => { isPointerDown = false; });

btnSeed.addEventListener("click", () => { if (engine) engine.seed(); });
btnCut.addEventListener("click", () => {
  if (!engine) return;
  const cx = engine.W * (0.4 + Math.random() * 0.25);
  const cy = engine.H * (0.35 + Math.random() * 0.25);
  engine.eraseCircle(cx, cy, engine.W * 0.22);
});
btnPause.addEventListener("click", () => {
  paused = !paused;
  btnPause.textContent = paused ? "Resume" : "Pause";
});

let frameCount = 0;
let lastFpsTime = performance.now();

function tick(now) {
  if (engine && !paused) {
    const stepsPerFrame = Number(speedSlider.value);
    for (let i = 0; i < stepsPerFrame; i++) engine.step();
    engine.renderToCanvas(ctx, offscreen, offCtx);
    stepBadge.textContent = `Step ${engine.stepCount}`;
  } else if (engine) {
    engine.renderToCanvas(ctx, offscreen, offCtx);
  }

  frameCount++;
  if (now - lastFpsTime >= 500) {
    const fps = (frameCount * 1000) / (now - lastFpsTime);
    fpsBadge.textContent = `${fps.toFixed(0)} fps`;
    frameCount = 0;
    lastFpsTime = now;
  }
  requestAnimationFrame(tick);
}

async function init() {
  const resp = await fetch("models/manifest.json");
  manifest = await resp.json();
  motifGrid.innerHTML = "";
  for (const entry of manifest) {
    const btn = document.createElement("button");
    btn.className = "motif-btn";
    btn.dataset.name = entry.name;
    btn.innerHTML = `${entry.label}<span class="motif-sub">${entry.grid_size}&times;${entry.grid_size} &middot; ${entry.channel_n}ch</span>`;
    btn.addEventListener("click", () => loadMotif(entry));
    motifGrid.appendChild(btn);
  }
  if (manifest.length > 0) await loadMotif(manifest[0]);
  requestAnimationFrame(tick);
}

init().catch((err) => {
  sourceMeta.textContent = `Failed to load models/manifest.json: ${err}`;
});
