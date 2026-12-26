/**
 * 8-Bit Chiptune Arcade Sound Effects for 'The Inevitable' (Web Audio API, 0 external files, CC0).
 * Classic square/triangle/noise synthesis: hit bop, crit sparkle, coin energy-full chime,
 * boss growl ("Bas itna hi?"), power-up arpeggio ("Phir se?"), and victory fanfare on death.
 */
window.BossSFX = (() => {
  let ctx = null;
  let muted = false;

  function ensureCtx() {
    if (muted) return null;
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ctx = new AC();
    }
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    return ctx;
  }

  function note(freq, freqEnd, dur, type = "square", vol = 0.11, delay = 0) {
    const c = ensureCtx();
    if (!c) return;
    const t0 = c.currentTime + delay;
    const osc = c.createOscillator();
    const g = c.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t0);
    if (freqEnd && freqEnd !== freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(24, freqEnd), t0 + dur);
    }
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(vol, t0 + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    osc.connect(g).connect(c.destination);
    osc.start(t0);
    osc.stop(t0 + dur + 0.02);
  }

  function noise(dur = 0.055, vol = 0.09, hz = 1600, delay = 0) {
    const c = ensureCtx();
    if (!c) return;
    const t0 = c.currentTime + delay;
    const len = Math.max(1, (c.sampleRate * dur) | 0);
    const buf = c.createBuffer(1, len, c.sampleRate);
    const data = buf.getChannelData(0);
    // Stepped 8-bit LFSR-like grit
    let hold = 0;
    for (let i = 0; i < len; i++) {
      if (i % 4 === 0) hold = Math.random() * 2 - 1;
      data[i] = hold * (1 - i / len);
    }
    const src = c.createBufferSource();
    src.buffer = buf;
    const flt = c.createBiquadFilter();
    flt.type = "bandpass";
    flt.frequency.value = hz;
    const g = c.createGain();
    g.gain.setValueAtTime(vol, t0);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    src.connect(flt).connect(g).connect(c.destination);
    src.start(t0);
  }

  return {
    isMuted: () => muted,
    toggleMute: () => {
      muted = !muted;
      if (!muted) {
        ensureCtx();
        note(523.25, 659.25, 0.08, "square", 0.08);
      }
      return muted;
    },
    hit: (isCrit = false) => {
      const j = 0.90 + Math.random() * 0.22;
      if (isCrit) {
        // Punchy 8-bit crit double-bop
        note(340 * j, 110 * j, 0.08, "square", 0.13, 0);
        note(680 * j, 880 * j, 0.07, "square", 0.09, 0.03);
        noise(0.06, 0.11, 2200 * j, 0);
      } else {
        // Classic retro block-break / hit pop
        note(240 * j, 78 * j, 0.075, "square", 0.11, 0);
        note(130 * j, 55 * j, 0.08, "triangle", 0.14, 0);
        noise(0.045, 0.08, 1500 * j, 0);
      }
    },
    empty: () => {
      // Classic 8-bit "denied" buzz
      note(135, 95, 0.07, "square", 0.07, 0);
      note(105, 80, 0.07, "square", 0.06, 0.05);
    },
    energyFull: () => {
      // Classic 2-note 8-bit coin-style ping (B5 -> E6)
      note(987.77, 987.77, 0.07, "square", 0.075, 0);
      note(1318.51, 1318.51, 0.18, "square", 0.075, 0.065);
    },
    tauntHit: () => {
      // "Bas itna hi?" — retro boss descending square growl
      note(196, 130, 0.11, "square", 0.09, 0);
      note(155, 98, 0.15, "sawtooth", 0.09, 0.09);
      note(110, 73, 0.20, "square", 0.09, 0.19);
    },
    regrow: () => {
      // "Phir se?" — 8-bit ascending power-up arpeggio
      const notes = [392.0, 493.88, 587.33, 783.99, 987.77];
      notes.forEach((f, idx) => note(f, f, 0.08, "square", 0.08, idx * 0.055));
    },
    death: () => {
      // Boss explosion + 8-bit victory fanfare!
      noise(0.38, 0.18, 420, 0);
      note(140, 32, 0.45, "sawtooth", 0.16, 0);
      const fanfare = [
        [523.25, 0.10, 0.28],
        [659.25, 0.10, 0.39],
        [783.99, 0.10, 0.50],
        [1046.50, 0.34, 0.61],
        [783.99, 0.11, 0.96],
        [1046.50, 0.50, 1.08],
      ];
      fanfare.forEach(([f, d, t]) => note(f, f, d, "square", 0.11, t));
    },
    share: () => {
      // Crisp 1-UP style chime
      const seq = [659.25, 783.99, 1318.51, 1046.5, 1174.66, 1567.98];
      seq.forEach((f, i) => note(f, f, 0.075, "square", 0.075, i * 0.055));
    },
  };
})();
