# Doomsday Mode — Adaptive Villain NCA

**Doomsday Mode** is a public, browser-playable Neural Cellular Automaton (NCA) boss fight.
You have 10 seconds to destroy a living 16-channel NCA using Brush, Slash, Bomb, and Scramble weapons — then it gets 300 steps to heal.
If you drop its recovery below **50%**, you kill it: it flashes **`IT ADAPTED`** and loads the next stage fine-tuned to survive heavier damage, until Stage 5 becomes **UNKILLABLE**.

- **Play live (GitHub Pages):** https://adityap700.github.io/pattachitra-nca/doomsday.html
- **Train on Google Colab (L4 / A100):** https://colab.research.google.com/github/AdityaP700/pattachitra-nca/blob/main/notebooks/train_doomsday_colab.ipynb

---

## 5-Stage Adaptation Curriculum

Every stage uses the same 16-channel, 128-hidden `GrowingNCA` architecture (`nca/model.py`, ~8,300 parameters). Stage 1 trains from scratch; Stages 2–5 fine-tune directly from the previous stage's final checkpoint so the villain genuinely adapts to progressively harsher weapons.

| Stage | Damage Types | Body Removed / Corrupted | Steps | Learning Rate |
|---|---|---:|---:|---:|
| **Stage 1** | `holes` | ~10% (8–14%) | 8,000 | `2e-3 → 2e-4` |
| **Stage 2** | `holes`, `slash` | ~20% (16–25%) | +4,000 | `8e-4 → 8e-5` |
| **Stage 3** | `holes`, `slash`, `half_cut` | ~35% (30–42%) | +4,000 | `5e-4 → 5e-5` |
| **Stage 4** | `holes`, `slash`, `half_cut`, `bomb` | ~50% (45–56%) | +5,000 | `4e-4 → 4e-5` |
| **Stage 5** | All + `scramble` (adversarial state corruption) | 50–70% | +6,000 | `3e-4 → 3e-5` |

---

## How to Play

1. Open [doomsday.html](https://adityap700.github.io/pattachitra-nca/doomsday.html) and click **Start Round**.
2. **ATTACK phase (10 s):** Pick weapons with buttons or keys `1`–`4`:
   - `1` **Brush** — small eraser, `0 s` cooldown
   - `2` **Slash** — drag a line across the body, `2 s` cooldown
   - `3` **Bomb** — large circular blast, `5 s` cooldown
   - `4` **Scramble** — corrupts cell states with noise instead of erasing, `5 s` cooldown
3. **HEAL phase (300 steps):** Watch the NCA regenerate with glowing regrowing cells.
4. **JUDGE:**
   - Recovery `< 50%` → You killed it! It displays **`IT ADAPTED`** and advances to the next stage.
   - Recovery `≥ 50%` → It survived! You lose 1 of your 3 lives.
   - If **Stage 5** survives 3 attacks in a row, it becomes **`UNKILLABLE`**.
5. Click **Record WebM** to save a video of your round, or **Share Round** to copy a challenge link.

---

## How to Train & Reproduce

1. Place your character art at `data/doomsday.png`.
2. Prepare 64×64 & 48×48 premultiplied RGBA targets + contact sheet (`docs/doomsday/contact_sheet.png`):
   ```bash
   python -m villain.prepare --input data/doomsday.png
   ```
3. Train all 5 curriculum stages (or run [notebooks/train_doomsday_colab.ipynb](../notebooks/train_doomsday_colab.ipynb) on Colab L4/A100 with Drive checkpointing every 1,000 steps):
   ```bash
   python -m villain.train_stages --target data/targets/doomsday_64.png --size 64
   ```
4. Run the 50-trial evaluation matrix (`experiments/doomsday_eval.md` + `web/models/doomsday_eval.json`):
   ```bash
   python -m villain.eval --target data/targets/doomsday_64.png --size 64 --trials 50
   ```
5. Export all 5 stages to `web/models/`:
   ```bash
   python -m villain.export_stages --target data/targets/doomsday_64.png
   ```

### "Learns What Killed It" (D6)

If you manage to defeat a stage in the browser, click **Export Attacks JSON** to download `doomsday_player_attacks.json`, then fine-tune the villain directly on your exact attack masks:

```bash
python -m villain.adapt \
  --checkpoint checkpoints/doomsday/doomsday_stage5_final.pt \
  --attacks doomsday_player_attacks.json \
  --steps 1500 \
  --out-name doomsday_stage6_adapted
```

---

## Credits & References

- **Art:** Original character art by AdityaP700 (`data/doomsday.png`).
- **NCA Architecture:** Mordvintsev et al., [*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/) (Distill, 2020).
- **Scramble / Perturbation Inspiration:** Randazzo et al., [*Adversarial Reprogramming of Neural Cellular Automata*](https://distill.pub/selforg/2021/adversarial/) (Distill, 2021).
