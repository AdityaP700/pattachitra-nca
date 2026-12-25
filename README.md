# Pattachitra NCA & Doomsday Mode

Neural Cellular Automata (NCAs) that grow traditional **Odisha Pattachitra & Kalighat** motifs from a single pixel and heal live in your browser when scratched — plus **Doomsday Mode**, a 5-stage adaptive villain boss fight where every round you kill the NCA, it comes back trained to survive heavier attacks.

- **Live Pattachitra Scratch-to-Heal Demo:** https://adityap700.github.io/pattachitra-nca/
- **Live Doomsday Mode Game:** https://adityap700.github.io/pattachitra-nca/doomsday.html ([full guide](docs/DOOMSDAY_MODE.md))
- **Colab — Train Pattachitra Motifs (L4 / A100):** https://colab.research.google.com/github/AdityaP700/pattachitra-nca/blob/main/notebooks/train_colab.ipynb
- **Colab — Train Doomsday Mode 5 Stages (L4 / A100):** https://colab.research.google.com/github/AdityaP700/pattachitra-nca/blob/main/notebooks/train_doomsday_colab.ipynb

---

## Targets & Growth / Regrowth Previews

![Prepared CC0 Odisha and Kalighat Targets](media/targets.png)

| Motif | Growth (0 → 300 steps) | Regrowth After Cut |
|---|---|---|
| **Jagannath** (Met #786762) | ![Jagannath Growth](media/jagannath_growth.gif) | ![Jagannath Regrowth](media/jagannath_regrowth.gif) |
| **Seated Ganesha** (Met #38516) | ![Ganesha Growth](media/ganesha_growth.gif) | ![Ganesha Regrowth](media/ganesha_regrowth.gif) |

---

## Measured Metrics (Local RTX 4050 Baseline — 40×40, 2,500 steps)

Full experiment logs, M4 optimization benchmarks, and hardware details are recorded in [experiments/LOG.md](experiments/LOG.md).

| Motif | Met Object (CC0) | Steps | Loss@200 | Loss@1000 | Stability (1000/200) | Recovery % (30% cut, 100 steps) |
|---|---|---:|---:|---:|---:|---:|
| `jagannath` | [#786762](https://www.metmuseum.org/art/collection/search/786762) | 2,500 | **0.000154** | **0.000146** | **0.9476** | **98.40%** |
| `ganesha` | [#38516](https://www.metmuseum.org/art/collection/search/38516) | 2,500 | **0.000832** | **0.000616** | **0.7403** | **69.86%** |

*(Run [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) on Colab L4/A100 to train all 7 motifs at 56×56 for 8,000 steps and update this table.)*

---

## Quickstart (Local)

```bash
pip install -r requirements.txt

# 1. Fetch CC0 artworks from The Met API v1.1 & prepare 40/56/72 px RGBA targets
python data/fetch_met.py --max-specific 15 --max-per-query 12
python data/prepare.py --primary-size 56

# 2. Train a motif (checkpoints every 1,000 steps, supports --resume)
python -m nca.train --target jagannath --size 56 --steps 8000 --resume --render-gifs

# 3. Export compact JSON weights (~168 KB/model) and serve the browser demo
python -m nca.export --checkpoints checkpoints/jagannath_final.pt --out-dir web/models
python -m http.server 8000 -d web
```

---

## Artwork Credits & Licensing

- **Source code:** [MIT License](LICENSE).
- **Pattachitra & Kalighat targets:** All 28 fetched artworks are strictly **CC0 1.0 Public Domain** (`isPublicDomain == true`) from [The Metropolitan Museum of Art Open Access Collection](https://www.metmuseum.org/hubs/open-access). Complete provenance (object ID, title, date, source URL, licence) is tracked in [data/SOURCES.csv](data/SOURCES.csv):
  - `jagannath`: *Krishna as the Lord of the World (Shri Shri Jagannatha)*, Odisha — [Met #786762](https://www.metmuseum.org/art/collection/search/786762) (CC0)
  - `ganesha`: *Seated Ganesha*, Odisha — [Met #38516](https://www.metmuseum.org/art/collection/search/38516) (CC0)
  - `shiva_nandin`: *Shiva seated on the bull Nandin*, Kalighat — [Met #898963](https://www.metmuseum.org/art/collection/search/898963) (CC0)
  - `narasimha`: *The avatar Narasimha*, Kalighat — [Met #857030](https://www.metmuseum.org/art/collection/search/857030) (CC0)
  - `hari_hara`: *Hari Hara*, Kalighat — [Met #856622](https://www.metmuseum.org/art/collection/search/856622) (CC0)
  - `krishna_radha`: *Krishna and Radha*, Kalighat — [Met #849486](https://www.metmuseum.org/art/collection/search/849486) (CC0)
  - `odisha_lion`: *Mythical lion incense burner*, Odisha — [Met #949008](https://www.metmuseum.org/art/collection/search/949008) (CC0)
- **Doomsday Mode art:** Original art by AdityaP700 (`data/doomsday.png`).
- **Research foundation:** Mordvintsev et al., [*Growing Neural Cellular Automata*](https://distill.pub/2020/growing-ca/) (Distill, 2020).
