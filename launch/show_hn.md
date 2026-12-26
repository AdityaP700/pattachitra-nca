# Show HN: The Inevitable – One live Neural Cellular Automaton boss that everyone attacks together

Hi HN,

I built **The Inevitable** (`https://adityap700.github.io/pattachitra-nca/inevitable/`), a live multiplayer experiment where one 64×64 Neural Cellular Automaton (NCA) monster runs on a server and everyone on the internet attacks the exact same grid together over WebSockets.

**How it works:**
- The boss is a ~8,300-parameter 16-channel `GrowingNCA` (4 RGBA + 12 hidden communication channels, 3×3 Sobel perception, stochastic `fire_rate = 0.5`) ticking at 20 steps/s on CPU and broadcasting compact binary RGBA frames at 10 fps.
- Every click erases a circle from all 16 channels, limited by a server-enforced energy bar (10 hits max, refills 2/s). Between hits, surviving cells locally coordinate and regrow the missing parts.
- **Death is permanent:** the standard NCA alive mask (`3×3 max-pool alpha > 0.1`) has no hidden respawn. If a coordinated crowd ever wipes out every living cell, the boss freezes dead forever, enters the public **Hall of Kills**, and a new procedurally generated boss spawns at 00:00 IST.
- **Nightly retraining:** the server logs only anonymous `(boss_id, t, x, y, r)` hits (no accounts, no nicknames, IPs hashed in memory only for rate limiting). Every night a Colab notebook replays the day's real attack bursts as damage and fine-tunes the surviving boss so it comes back tougher the next day.

**What's not new:**
- The NCA architecture and damage-pool training loop come directly from Mordvintsev et al.'s classic 2020 Distill paper, *Growing Neural Cellular Automata* (`https://distill.pub/2020/growing-ca/`).
- What I added is the live shared-state multiplayer server, bot-swarm calibration (`server/bots.py`) so 1 player can't solo it while ~50 coordinated players can kill it in ~5–15 minutes, permanent death, and the nightly retrain loop on real crowd attack logs.

Code, procedural boss generator (`tools/make_boss.py`, CC0), Colab notebooks, and calibration numbers are all open-source (MIT): `https://github.com/AdityaP700/pattachitra-nca`.

Would love feedback on the balance, WebSocket frame efficiency, and whether the crowd can actually kill Boss #1 tonight.
