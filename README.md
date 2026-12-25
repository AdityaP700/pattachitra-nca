# Pattachitra NCA

A Neural Cellular Automaton (NCA) that grows traditional Odisha Pattachitra & Indian classical painting motifs from a single pixel and regenerates them live when damaged.

> **Status:** In development (M0 setup complete).

## Planned Structure

- `data/` — Met Museum Open Access CC0 fetcher (`fetch_met.py`), motif preparation (`prepare.py`), provenance (`SOURCES.csv`), and RGBA targets (`targets/`).
- `nca/` — PyTorch Growing NCA implementation (`model.py`), training loop with sample pool & damage (`train.py`), evaluation & GIF rendering, and WebGL/JSON weight exporter (`export.py`).
- `notebooks/train_colab.ipynb` — Reproducible end-to-end Google Colab notebook (L4 / A100 / G4) with Google Drive checkpointing.
- `web/` — Interactive browser "scratch-to-heal" WebGL demo.
- `experiments/LOG.md` — Chronological log of all training runs, benchmarks, and ablations.
- `media/` — Target contact sheet and growth/regrowth GIFs.

## License

Code is released under the [MIT License](LICENSE). Artwork data is CC0 Public Domain from The Metropolitan Museum of Art Open Access Collection; see `data/SOURCES.csv` for full attribution.
