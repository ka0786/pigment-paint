"""
pigment.score (v6.2): a procedural score from a scene's (or film's) audio.score block: tanpura drone, wind, rain,
temple bells, water drops, veena phrases, birdsong, a conch swell. All synthesised (numpy/scipy, no samples),
on the film clock, 48 kHz stereo. `render` writes it beside the output and mixes it as the music bus (ducked
under narration); `python -m pigment score scene.json out.wav` writes it alone.

    "score": {"tonic": "C#3", "seed": 11, "gain": 1.0,
              "drone": [[0, 0], [2, 0.35], [60, 0.4], [70, 0]],       # tanpura level keyframes [t, gain]
              "wind":  [[t, g], ...], "rain": [[t, g], ...], "birds": [[t, density 0..1], ...],
              "bells": [12.5, {"t": 30, "degree": 7, "octave": 1, "gain": 0.3, "decay": 0.5}],
              "drops": [1.0, 4.2],
              "veena": [{"t": 22, "notes": [0, 4, 7, 12, 7], "gap": 0.32, "gain": 0.4}],   # semitones above Sa
              "conch": [{"t": 50, "dur": 4.0, "gain": 0.3}],
              "reverb": 0.22, "fade_out": 3.0}
"""
import math, re
import numpy as np
from scipy import signal

SR = 48000
NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
DOC = {"tonic": "Sa: Hz or a note ('C#3')", "seed": "randomness of plucks, drops, birds", "gain": "output level (peak 0.84 x gain)",
       "drone": "tanpura level keyframes [[t, gain], ...]", "wind": "wind level keyframes", "rain": "rain level keyframes (hiss + patter)",
       "birds": "birdsong density keyframes 0..1", "bells": "[t | {t, degree (semitones), octave, gain, decay, dur, bright, pan}]",
       "drops": "[t | {t, gain, pan}] water drops", "veena": "[{t, notes [semitones above Sa], gap, gain, pan}] plucked phrases",
       "conch": "[t | {t, dur, octave, gain}] shankha swells", "reverb": "room mix 0..1 (0.22)", "fade_out": "seconds of fade at the end",
       "duration": "seconds (default: the film / scene length)"}
FIELDS = tuple(DOC)


def hz(t):
    if isinstance(t, (int, float)): return float(t)
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", str(t).strip())
    if not m: raise ValueError(f"tonic {t!r}: use Hz or a note like 'C#3'")
    n = NOTE[m[1]] + (1 if m[2] == "#" else -1 if m[2] == "b" else 0) + 12 * (int(m[3]) + 1)
    return 440.0 * 2 ** ((n - 69) / 12)


class _Mix:
    def __init__(self, total, seed):
        self.N = int(total * SR); self.total = total
        self.L = np.zeros(self.N); self.R = np.zeros(self.N); self.rng = np.random.default_rng(seed)

    def curve(self, pts):
        if not pts: return np.zeros(self.N)
        ts, gs = zip(*sorted((float(a), float(b)) for a, b in pts))
        return np.interp(np.arange(self.N) / SR, ts, gs, left=gs[0], right=gs[-1])

    def add(self, sig, t0, pan=0.0, gain=1.0):
        i0 = int(t0 * SR)
        if i0 >= self.N or i0 < 0: return
        sig = sig[: self.N - i0] * gain
        l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        self.L[i0:i0 + len(sig)] += sig * l * 1.414; self.R[i0:i0 + len(sig)] += sig * r * 1.414


def pluck(rng, f0, dur=4.6, bright=1.0, decay=0.55, jawari=1.8):
    n = int(dur * SR); t = np.arange(n) / SR; out = np.zeros(n)
    for h in range(1, 34):
        fh = f0 * h * (1 + 0.0004 * h)
        if fh > 9000: break
        swell = 1 + jawari * bright * (h / 34) * np.exp(-((t - 0.35 - 0.02 * h) / 0.5) ** 2)
        out += (1 / h ** 0.85) * np.exp(-t * (decay + 0.05 * h)) * swell * np.sin(2 * math.pi * fh * t + rng.uniform(0, 6.28))
    return out * np.minimum(1, t / 0.012) / 6.0


def noise_band(rng, n, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], "band")
    w = signal.lfilter(b, a, rng.normal(0, 1, n)); return w / (np.std(w) + 1e-9)


def bell(rng, f, dur=7.0, decay=0.6, bright=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR; out = np.zeros(n)
    for r, a, dk in [(0.5, 0.35, 0.5), (1.0, 1.0, 1.0), (2.76, 0.55, 1.6), (5.40, 0.30, 2.6), (8.93, 0.16, 3.8), (13.34, 0.08, 5.0)]:
        beat = 1 + 0.15 * np.sin(2 * math.pi * (0.7 + r * 0.3) * tt)
        out += a * (bright if r > 2 else 1) * np.exp(-tt * decay * dk) * beat * np.sin(2 * math.pi * f * r * tt + rng.uniform(0, 6.28))
    return out * np.minimum(1, tt / 0.003) / 2.2


def drop(dur=0.5):
    tt = np.arange(int(dur * SR)) / SR; f = 1400 * np.exp(-tt * 9) + 380
    return np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-tt * 11) * 0.5


def chirp(rng):
    """a small bird call: two or three quick falling/rising whistles"""
    out = []
    f0 = rng.uniform(2600, 4200)
    for k in range(int(rng.integers(2, 4))):
        d = rng.uniform(0.05, 0.11); tt = np.arange(int(d * SR)) / SR
        f = f0 * (1 + rng.uniform(-0.25, 0.25) * tt / d) * (1 + 0.04 * np.sin(2 * math.pi * 38 * tt))
        out.append(np.sin(2 * math.pi * np.cumsum(f) / SR) * np.sin(math.pi * tt / d) ** 2)
        out.append(np.zeros(int(rng.uniform(0.03, 0.08) * SR)))
    return np.concatenate(out) * 0.35


def conch(rng, f, dur=4.0):
    """a shankha: a breathy horn swell with a slow vibrato and a rising, then falling bend"""
    n = int(dur * SR); tt = np.arange(n) / SR
    bend = 1 + 0.02 * np.sin(math.pi * tt / dur) - 0.015 * np.exp(-tt * 3)
    ph = 2 * math.pi * np.cumsum(f * bend * (1 + 0.004 * np.sin(2 * math.pi * 5.2 * tt))) / SR
    tone = sum((1 / h ** 1.3) * np.sin(h * ph) for h in range(1, 12))
    env = np.minimum(1, tt / (dur * 0.35)) * np.minimum(1, (dur - tt) / (dur * 0.3)) ** 1.5
    breath = noise_band(rng, n, 400, 2400) * 0.06
    return (tone * 0.22 + breath) * env


def build(sc, total):
    """audio.score dict -> (2, N) float array in -1..1"""
    m = _Mix(total, int(sc.get("seed", 11))); rng = m.rng
    SA = hz(sc.get("tonic", "C#3"))
    if sc.get("drone"):
        dl, dr = np.zeros(m.N), np.zeros(m.N)
        strings = [(SA * 0.75, -0.35), (SA, 0.15), (SA, 0.3), (SA * 0.5, -0.1)]
        t = max(0.0, min(float(a) for a, b in sc["drone"] if b > 0) - 0.5) if any(b > 0 for a, b in sc["drone"]) else total; k = 0
        while t < total:
            f0, pan = strings[k % 4]; s = pluck(rng, f0 * (1 + rng.normal(0, 0.0007)), bright=0.8 + 0.4 * rng.random())
            i0 = int(t * SR); s = s[: m.N - i0]
            l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
            dl[i0:i0 + len(s)] += s * l * 1.414; dr[i0:i0 + len(s)] += s * r * 1.414
            t += 1.05 if k % 4 != 3 else 1.6; k += 1
        g = m.curve(sc["drone"]); m.L += dl * g; m.R += dr * g
    if sc.get("wind"):
        g = m.curve(sc["wind"]); tt = np.arange(m.N) / SR
        lfo = 0.55 + 0.45 * np.sin(2 * math.pi * tt / 9.0) * np.sin(2 * math.pi * tt / 3.7 + 1.0)
        m.L += noise_band(rng, m.N, 120, 900) * lfo * g * 0.9; m.R += noise_band(rng, m.N, 120, 900) * lfo * g * 0.9
    if sc.get("rain"):
        g = m.curve(sc["rain"])
        for ch in (m.L, m.R):
            hiss = noise_band(rng, m.N, 1800, 9000) * 0.45 + noise_band(rng, m.N, 300, 1500) * 0.35
            pat = np.zeros(m.N); idx = rng.integers(0, m.N, int(total * 90))          # individual drops patter
            pat[idx] = rng.uniform(0.3, 1.0, len(idx)); kern = np.exp(-np.arange(int(0.004 * SR)) / (0.0008 * SR))
            pat = signal.fftconvolve(pat, kern)[: m.N] * noise_band(rng, m.N, 2000, 7000)
            ch += (hiss + pat * 0.6) * g * 0.5
    if sc.get("birds"):
        g = m.curve(sc["birds"]); t = 0.0
        while t < total:
            dens = float(np.interp(t, *zip(*sorted((float(a), float(b)) for a, b in sc["birds"]))))
            if dens > 0.02 and rng.random() < dens: m.add(chirp(rng), t, rng.uniform(-0.8, 0.8), 0.25 * dens)
            t += rng.uniform(0.25, 0.9)
    for b in sc.get("bells", []):
        b = {"t": b} if isinstance(b, (int, float)) else b
        f = SA * 2 ** (b.get("degree", 0) / 12) * 2 ** b.get("octave", 1)
        m.add(bell(rng, f, dur=b.get("dur", 7.0), decay=b.get("decay", 0.6), bright=b.get("bright", 1.0)), b["t"], b.get("pan", 0.0), b.get("gain", 0.25))
    for d in sc.get("drops", []):
        d = {"t": d} if isinstance(d, (int, float)) else d
        m.add(drop(), d["t"], d.get("pan", 0.0), d.get("gain", 0.4))
    for v in sc.get("veena", []):
        t = float(v["t"])
        for j, n in enumerate(v.get("notes", [0, 7, 12])):
            f = SA * 2 * 2 ** (n / 12)
            m.add(pluck(rng, f, dur=2.6, bright=1.4, decay=1.1, jawari=2.6), t + j * v.get("gap", 0.34), v.get("pan", -0.2), v.get("gain", 0.35))
    for c in sc.get("conch", []):
        c = {"t": c} if isinstance(c, (int, float)) else c
        m.add(conch(rng, SA * 2 ** c.get("octave", 0), c.get("dur", 4.0)), c["t"], c.get("pan", 0.0), c.get("gain", 0.3))
    mix = float(sc.get("reverb", 0.22))
    if mix > 0:
        secs = 2.4; n = int(secs * SR); tt = np.arange(n) / SR
        ir = rng.normal(0, 1, n) * np.exp(-tt * 6.9 / secs)
        b, a = signal.butter(1, 5000 / (SR / 2)); ir = signal.lfilter(b, a, ir); ir /= np.sqrt(np.sum(ir ** 2))
        m.L = m.L * (1 - mix) + signal.fftconvolve(m.L, ir)[: m.N] * mix; m.R = m.R * (1 - mix) + signal.fftconvolve(m.R, ir)[: m.N] * mix
    fo = float(sc.get("fade_out", 3.0))
    if fo > 0:
        f = np.minimum(1, (total - np.arange(m.N) / SR) / fo); m.L *= f; m.R *= f
    st = np.stack([m.L, m.R])
    pk = np.abs(st).max()
    return st / pk * 0.84 * float(sc.get("gain", 1.0)) if pk > 0 else st


def write(sc, total, path):
    from scipy.io import wavfile
    st = build(sc, total)
    wavfile.write(path, SR, (np.clip(st.T, -1, 1) * 32767).astype(np.int16))
    return path
