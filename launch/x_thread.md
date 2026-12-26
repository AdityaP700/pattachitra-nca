# X Thread Draft (4 Posts — Do Not Auto-Post)

**Post 1/4**
I put one tiny neural network (~8,300 params) on a live server and gave the entire internet a button to destroy it.

It's a Neural Cellular Automaton — every pixel heals itself using only its 3×3 neighbors.

Click it. It heals. If you wipe out every single living cell, it dies forever.

Play live: https://adityap700.github.io/pattachitra-nca/inevitable/

[attach 15s clip]

---

**Post 2/4**
No boss HP script. No respawn timer.

HP is literally just `(living pixels / healthy pixels)`.

1 player can't out-damage its healing ("Bas itna hi?").
~50 coordinated players *can* wipe it out — and if you do, your anonymous Player # goes into the permanent Hall of Kills.

---

**Post 3/4**
Here's the twist: if it survives the night, a notebook replays all of today's real crowd attack coordinates as training damage and fine-tunes the weights.

Tomorrow it comes back harder to kill in the exact spots you attacked.

("Phir se?")

---

**Post 4/4**
Built on Mordvintsev et al.'s *Growing Neural Cellular Automata* (Distill 2020), running at 20 NCA steps/s on CPU + 10 fps binary WebSocket frames.

No accounts, no tracking, 100% open source (MIT) + procedural CC0 bosses:
https://github.com/AdityaP700/pattachitra-nca
