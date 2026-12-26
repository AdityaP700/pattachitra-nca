# The Inevitable — Engineering Notes & Session Handoff

## M0 — Privacy Cleanup (Completed)
- Moved all non-original character assets and derived artifacts out of public tracking into gitignored folders:
  - `data/private/` (`doomsday.png`, `targets/doomsday_{48,64}.png`, `villains/*`, `contact_sheet.png`, `media/doomsday_stage*.gif`)
  - `checkpoints/private/` (`checkpoints/doomsday/*`)
  - `web/private_models/` (`doomsday_stage1..5.json`, `doomsday_target.json`, `doomsday_manifest.json`, `doomsday_eval.json`)
- Removed public links from `README.md` and `web/index.html`. Local-only page (`web/doomsday.html`) now reads strictly from `web/private_models/` and is never deployed.
- Created `web/public/` containing only public CC0 Pattachitra sandbox files and (in M6) `web/public/inevitable/`.
- Updated `.github/workflows/pages.yml` to deploy strictly `web/public/`.
- **Pending Owner Action (before M7 deploy):** Git history still contains the old paths until the owner either makes the repo private or runs `git filter-repo` + force push.

## Next Milestones
- M1: `tools/make_boss.py` + 8 original procedural monsters (`assets/bosses/`) + contact sheet + pick top 3.
- M2: `notebooks/inevitable_train.ipynb` with crowd damage + real permanent death.
- M3: `server/` FastAPI + WebSocket CPU NCA server + `config.yaml` + Hall of Kills.
- M4: `server/bots.py` calibration (1 vs 10 vs 50 vs 200 vs 1,000 bots).
- M5: `notebooks/inevitable_nightly.ipynb` nightly retrain from `logs/attacks_*.jsonl`.
- M6: `web/public/inevitable/` mobile-ready live client + share card + Hall of Kills.
- M7: Deploy prep (`Dockerfile` + host comparison in `NOTES.md`) — wait for owner M0 history confirmation before live deploy.
- M8: Launch kit (`launch/clip_script.md`, `launch/show_hn.md`, `launch/x_thread.md`).
