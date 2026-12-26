# Pattachitra NCA — Experiment Log

All training runs, benchmarks, ablations, and failures are recorded here with exact measured numbers.

## Hardware & Environment
- Local dev GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), PyTorch 2.6.0+cu124, Python 3.13.5
- Target Colab GPU: NVIDIA L4 (24 GB) / A100 / G4 (checkpoints saved every 1,000 steps to Drive)

---

## Experiments

### M2 — Baseline Growing NCA Verification (Distill 2020)

| Run | Target | Grid | Steps | Config | Time (s) | Steps/s | Loss@200 | Loss@1000 | Stability (1000/200) | Recovery % (30% cut) | GPU |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `verify_emoji` (initial bug) | Twemoji gecko (`1f98e`) | 56×56 | 2,500 | C=16, H=128, B=8, fp32 | 557.9 | 4.48 | 0.061811 | 0.061811 | 1.0000 | 3.94% | RTX 4050 Laptop |
| `verify_emoji` (seed fix) | Twemoji gecko (`1f98e`) | 56×56 | 1,000 | C=16, H=128, B=8, fp32, `find_seed_pos` | ~210 | ~4.7 | 0.010288 | 0.024837 | 2.4143 | 56.65% | RTX 4050 Laptop |
| `jagannath_m2` (0→1000) | `jagannath` (Met #786762) | 40×40 | 1,000 | C=16, H=128, B=8, fp32 | 167.3 | 5.98 | 0.001813 | 0.007738 | 4.2689 | 83.20% | RTX 4050 Laptop |
| `jagannath_m2` (resume 1000→2000) | `jagannath` (Met #786762) | 40×40 | 2,000 | C=16, H=128, B=8, fp32, `--resume` | 275.7 | 3.63 | **0.000673** | **0.000665** | **0.9879** | **85.60%** | RTX 4050 Laptop |

**Finding (dead-seed fix):** Placing the single seed unconditionally at `(H//2, W//2)` caused immediate cell death on hollow/curved targets (like the gecko emoji where center alpha = 0.004): step-0 gradients pushed alpha below `0.1`, zeroing the alive mask permanently. Adding `find_seed_pos(target)` (center if foreground, else nearest foreground pixel with `alpha > 0.5`) and persisting `seed_pos` in checkpoints/JSON eliminated dead-seed collapse completely.

---

### M4 — Optimization & Architecture Ablations (250 steps on `jagannath` 40×40, RTX 4050 Laptop)

| Variant | Config | Steps/s | Δ Speed | Final Train Loss | Loss@200 | Stability (1000/200) | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| **Baseline** | C=16, H=128, B=8, fp32 | **5.07** | — | 0.013646 | 0.006470 | 7.1608 | **Keep (local default)** |
| `bf16` | + `autocast(bfloat16)` | 4.53 | -10.7% | 0.013083 | **0.005977** | 10.1650 | Skip locally (Python autocast overhead on tiny 40×40 grids) |
| `channels_last` | + NHWC memory format | 2.69 | -46.9% | 0.013672 | 0.009208 | 10.7478 | Skip (layout conversion overhead on small grids) |
| `batch16` | B=16 | 1.11 | -78.1% | **0.011341** | 0.006441 | 3.8111 | Use on Colab L4/A100 (>16 GB VRAM), skip on 6 GB laptop GPU |
| `c12_h96` | C=12, H=96 | 0.64 | -87.4% | 0.014444 | 0.016570 | 10.4138 | Skip (worse loss & laptop thermal throttle under sustained load) |
| `isotropic` | Identity + grad-mag + Laplacian | 1.05 | -79.3% | 0.017474 | 0.014583 | **1.7628** | Skip for directional motifs (higher loss; lowest drift) |
| `torch.compile` | Inductor backend | N/A | N/A | — | — | — | Failed on Windows (`RuntimeError: Cannot find a working triton installation`); supported on Linux Colab |

---

### M3 / M5 — Trained Motifs (Local RTX 4050 40×40 Baseline, Pre-Colab Handoff)

| Motif | Met Object | Grid | Steps | Time (s) | Steps/s | Loss@200 | Loss@1000 | Stability (1000/200) | Recovery % (30% cut) | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `jagannath` | [#786762](https://www.metmuseum.org/art/collection/search/786762) | 40×40 | 2,500 | 510.3 | 4.90 | **0.000154** | **0.000146** | **0.9476** | **98.40%** | RTX 4050 Laptop |
| `ganesha` | [#38516](https://www.metmuseum.org/art/collection/search/38516) | 40×40 | 2,500 | 1004.3 | 2.49 | **0.000832** | **0.000616** | **0.7403** | **69.86%** | RTX 4050 Laptop |

*(Paused local training during `shiva_nandin` due to sustained laptop GPU thermal throttling down to ~2.0 steps/s; handing off full 8,000-step 56×56 training of all 7 motifs to Google Colab L4/A100 via `notebooks/train_colab.ipynb`.)*

---

### Doomsday Mode — 5-Stage Curriculum (Local RTX 4050 48×48 Fast Pass)

Evaluated over **50 randomized trials** per stage × 5 damage types (`holes`, `slash`, `half_cut`, `bomb`, `scramble`) × 3 severities (30%, 50%, 70%), 200 heal steps. Full breakdown in [experiments/doomsday_eval.md](doomsday_eval.md).

| Stage | Damage Config | Steps | Time (s) | Steps/s | Clean Loss@200 | Mean Recovery @ 50% | Mean Recovery @ 70% | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Stage 1 | `holes` (8–14%) | 1,200 | 339.6 | 3.53 | 0.01979 | 65.10% | 64.04% | RTX 4050 Laptop |
| Stage 2 | `holes`, `slash` (16–25%) | +600 | 148.6 | 4.04 | 0.01442 | 67.35% | 67.13% | RTX 4050 Laptop |
| Stage 3 | `+ half_cut` (30–42%) | +600 | 161.8 | 3.71 | 0.01557 | 68.19% | 64.20% | RTX 4050 Laptop |
| Stage 4 | `+ bomb` (45–56%) | +600 | 231.5 | 2.59 | 0.01401 | **70.77%** | **69.35%** | RTX 4050 Laptop |
| Stage 5 | `+ scramble` (50–70%) | +600 | 305.2 | 1.97 | **0.01335** | 69.51% | 66.56% | RTX 4050 Laptop |

**Acceptance note (D3):** With the fast local 3,600-step budget, clean loss improved from `0.01979 → 0.01335` and mean 50% recovery rose from `65.10% → 70.77%`, but Stage 5 is below the `≥ 90%` acceptance target. Run the full 27,000-step (`8k+4k+4k+5k+6k`) `64×64` curriculum in `notebooks/train_doomsday_colab.ipynb` on Colab L4/A100 to push Stage 5 past 90% recovery.

---

### The Inevitable — Boss #1 (`boss_1_v0`, 64×64 Crowd-Tough NCA)

| Run | Steps | Time (s) | Clean Loss@200 | Healthy Cells | 30% Rec | 50% Rec | 70% Rec | Perm. Death | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `boss_1_v0` (local baseline) | 800 | 506.3 | 0.023798 | 2,580 | 72.34% | 74.65% | 74.51% | `true` | RTX 4050 Laptop |
| `boss_1_v0` (Colab A100) | **8,000** | **663.5** | **0.009615** | 2,355 | **82.48%** | **83.60%** | **82.63%** | `true` | **NVIDIA A100-SXM4-80GB** |





