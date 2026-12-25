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

