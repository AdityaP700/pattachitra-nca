/**
 * Procedural Web Audio API sound effects for 'The Inevitable' (0 external files, CC0).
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

  function tone(freq, freqEnd, dur, type = "sine", gainVal = 0.14, delay = 0) {
    const c = ensureCtx();
    if (!c) return;
    const t0 = c.currentTime + delay;
    const osc = c.createOscillator();
    const g = c.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t0);
    if (freqEnd && freqEnd !== freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), t0 + dur);
    }
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(gainVal, t0 + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    osc.connect(g).connect(c.destination);
    osc.start(t0);
    osc.stop(t0 + dur + 0.02);
  }

  function noiseBurst(dur = 0.06, gainVal = 0.09, filterHz = 1200) {
    const c = ensureCtx();
    if (!c) return;
    const len = Math.max(1, (c.sampleRate * dur) | 0);
    const buf = c.createBuffer(1, len, c.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / len);
    const src = c.createBufferSource();
    src.buffer = buf;
    const flt = c.createBiquadFilter();
    flt.type = "bandpass";
    flt.frequency.value = filterHz;
    const g = c.createGain();
    g.gain.setValueAtTime(gainVal, c.currentTime);
    g.gain.exponentialRampToValueAtTime(0.0001, c.currentTime + dur);
    src.connect(flt).connect(g).connect(c.destination);
    src.start();
  }

  return {
    isMuted: () => muted,
    toggleMute: () => {
      muted = !muted;
      if (!muted) ensureCtx();
      return muted;
    },
    hit: () => {
      const jitter = 0.88 + Math.random() * 0.24;
      tone(165 * jitter, 52 * jitter, 0.09, "triangle", 0.18);
      noiseBurst(0.045, 0.08, 1500 * jitter);
    },
    empty: () => {
      tone(120, 90, 0.05, "sine", 0.06);
    },
    tauntHit: () => {
      // "Bas itna hi?" — dark 2-note growl
      tone(130, 82, 0.18, "sawtooth", 0.10, 0);
      tone(98, 65, 0.24, "sawtooth", 0.10, 0.12);
    },
    regrow: () => {
      // "Phir se?" — eerie ascending crystalline swell
      tone(330, 440, 0.16, "sine", 0.09, 0);
      tone(440, 587, 0.18, "triangle", 0.09, 0.09);
      tone(587, 880, 0.28, "sine", 0.10, 0.18);
    },
    death: () => {
      // Boss wiped out — sub-bass boom + triumphant chord
      tone(110, 28, 0.65, "sawtooth", 0.22, 0);
      noiseBurst(0.35, 0.16, 480);
      tone(261.6, 261.6, 0.55, "triangle", 0.12, 0.22);
      tone(329.6, 329.6, 0.55, "triangle", 0.12, 0.26);
      tone(392.0, 392.0, 0.65, "triangle", 0.14, 0.30);
      tone(523.3, 523.3, 0.75, "sine", 0.14, 0.35);
    },
    share: () => {
      tone(523.3, 659.3, 0.10, "sine", 0.10, 0);
      tone(659.3, 1046.5, 0.16, "sine", 0.11, 0.08);
    },
  };
})();
