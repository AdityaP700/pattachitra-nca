# Pattachitra NCA & The Inevitable

Two interactive **Neural Cellular Automata (NCA)** projects built on a shared 16-channel PyTorch Growing NCA engine (~8,300 parameters per model):

1. **The Inevitable (Live Multiplayer NCA Boss):** One regenerating 64×64 monster running live on a WebSocket server that everyone on the internet attacks together. It heals between hits (*"Bas itna hi?"* / *"Phir se?"*). Every night it retrains on the day's anonymous attack logs. If a coordinated crowd ever wipes out every living cell, it stays dead forever and enters the public **Hall of Kills**.
2. **Pattachitra NCA (Gentle Heal Sandbox):** Public-domain (CC0) Odisha Pattachitra & Kalighat motifs from The Metropolitan Museum of Art that grow from a single pixel and gently heal in your browser when scratched. *(Religious/deity motifs stay strictly in the gentle heal sandbox — never used as attackable bosses.)*

### Live Links & Colab Notebooks
- **Play The Inevitable (GitHub Pages):** https://adityap700.github.io/pattachitra-nca/inevitable/
- **Pattachitra Scratch-to-Heal Sandbox:** https://adityap700.github.io/pattachitra-nca/
- **Colab — Train The Inevitable Boss (L4 / A100):** https://colab.research.google.com/github/AdityaP700/pattachitra-nca/blob/main/notebooks/inevitable_train.ipynb
- **Colab — Nightly Retrain on Live Attack Logs:** https://colab.research.google.com/github/AdityaP700/pattachitra-nca/blob/main/notebooks/inevitable_nightly.ipynb
- **Colab — Train All 7 Pattachitra Motifs:** https://colab.research.google.com/github/AdityaP700/pattachitra-nca/blob/main/notebooks/train_colab.ipynb

---

## 1. The Inevitable — Live Multiplayer NCA Boss

### Boss #1 (`boss_seed_1`, 64×64 Procedural CC0)
| 512×512 Promo Render | Growth (0 → 300 steps) | Regrowth After Damage |
|---|---|---|
| <img src="assets/bosses/boss_seed_1_512.png" width="220" alt="Boss #1 Promo"/> | <img src="media/boss_1_growth.gif" width="220" alt="Boss #1 Growth"/> | <img src="media/boss_1_regrowth.gif" width="220" alt="Boss #1 Regrowth"/> |

### 8 Original Procedural Boss Candidates (`tools/make_boss.py`, CC0)
![Procedural Boss Contact Sheet](assets/bosses/contact_sheet.png)

### Server & Bot-Swarm Calibration (`server/bots.py`)
One global CPU PyTorch NCA ticks at `20 Hz` and broadcasts compact binary RGBA frames (`32 B header + 64×64×4 RGBA`) at `10 fps`. Measured on CPU against `server/models/boss_1_v0.json` (`2,580` healthy living cells, `permanent_death_verified = true`):

| Bots | Strategy | Outcome (45 s) | Min HP | CPU Tick Speed | Frame Encode |
|---:|---|---|---:|---:|---:|
| 1 | random / focused | **SURVIVED** | 81.9% / 90.4% | 141–196 Hz | 0.25–0.30 ms |
| 10 | random / focused | **SURVIVED** | 80.3% / 89.4% | 130–149 Hz | 0.30 ms |
| 50 | random / focused | **WOUNDED** | 28.8% / 32.0% | 119 Hz | 0.26–0.27 ms |
| 200 | random / focused | **KILLED** | 0.0% | — | 0.27 ms |
| 1,000 | random / focused | **KILLED** | 0.0% | — | 0.53 ms |

- **Privacy by design:** No accounts, no nicknames, no chat. Players are anonymous (`Player #4821`). Client IPs are salted & SHA-256 hashed in memory only for rate limiting, never written to disk. Attack logs store only `(boss_id, t, x, y, r)`.
- **Deploy:** `Dockerfile` + `fly.toml` included for always-on Fly.io hosting. See [NOTES.md](NOTES.md) for deploy & nightly hot-reload commands.

---

## 2. Pattachitra NCA — Gentle Heal Sandbox

![Prepared CC0 Odisha and Kalighat Targets](media/targets.png)

| Motif (CC0, The Met) | Growth (0 → 300 steps) | Regrowth After Cut |
|---|---|---|
| **Jagannath** ([Met #786762](https://www.metmuseum.org/art/collection/search/786762)) | <img src="media/jagannath_growth.gif" width="180" alt="Jagannath Growth"/> | <img src="media/jagannath_regrowth.gif" width="180" alt="Jagannath Regrowth"/> |
| **Seated Ganesha** ([Met #38516](https://www.metmuseum.org/art/collection/search/38516)) | <img src="media/ganesha_growth.gif" width="180" alt="Ganesha Growth"/> | <img src="media/ganesha_regrowth.gif" width="180" alt="Ganesha Regrowth"/> |

### Measured Pattachitra Metrics (Local RTX 4050 Baseline — 40×40, 2,500 steps)
Full experiment logs and M4 optimization ablations are recorded in [experiments/LOG.md](experiments/LOG.md).

| Motif | Met Object (CC0) | Steps | Loss@200 | Loss@1000 | Stability (1000/200) | Recovery % (30% cut, 100 steps) |
|---|---|---:|---:|---:|---:|---:|
| `jagannath` | [#786762](https://www.metmuseum.org/art/collection/search/786762) | 2,500 | **0.000154** | **0.000146** | **0.9476** | **98.40%** |
| `ganesha` | [#38516](https://www.metmuseum.org/art/collection/search/38516) | 2,500 | **0.000832** | **0.000616** | **0.7403** | **69.86%** |

---

## Quickstart (Local)

```bash
pip install -r requirements.txt
pip install -r server/requirements.txt

# Run The Inevitable live WebSocket server locally
uvicorn server.app:app --host 0.0.0.0 --port 8000

# Serve the public browser apps (Pattachitra Sandbox + The Inevitable)
python -m http.server 8080 -d web/public
# Open http://localhost:8080/inevitable/ and http://localhost:8080/
```

---

## Sources, Attribution & Licences

- **NCA Foundation:** Alexander Mordvintsev, Ettore Randazzo, Eyvind Niklasson, Michael Levin — [*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/), Distill 2020.
- **Pattachitra & Kalighat Artworks:** All 28 fetched artworks are strictly **CC0 1.0 Public Domain** (`isPublicDomain == true`) via [The Metropolitan Museum of Art Open Access Collection](https://www.metmuseum.org/hubs/open-access). Complete object IDs, titles, dates, URLs, and licences are listed in [data/SOURCES.csv](data/SOURCES.csv).
- **Original Boss Sprites:** Procedurally generated by [tools/make_boss.py](tools/make_boss.py) (no reference images), released **CC0 1.0 Public Domain** and tracked in [data/SOURCES.csv](data/SOURCES.csv).
- **Source Code:** [MIT License](LICENSE).
