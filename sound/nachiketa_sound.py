"""
Procedural score for Nachiketa v4: tanpura drone, wind, temple bells and a water drop, all synthesised
(numpy/scipy, no samples). Times are on the final film's clock: the intro is 0-12 s, the main film starts
at 11.0 s (1 s crossfade). Writes a 48 kHz stereo WAV.

    python3 sound/nachiketa_sound.py v4/score.wav [total_seconds]
"""
import sys, math
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
TOTAL = float(sys.argv[2]) if len(sys.argv) > 2 else 83.0
M = float(sys.argv[3]) if len(sys.argv) > 3 else 11.0   # where main-film t=0 falls on the final clock
N = int(TOTAL * SR)
rng = np.random.default_rng(11)
L = np.zeros(N); R = np.zeros(N)


def env_curve(points):
    """piecewise-linear gain over the film: [(t, g), ...]"""
    t = np.arange(N) / SR
    ts, gs = zip(*points)
    return np.interp(t, ts, gs)


def add(sig, t0, pan=0.0, gain=1.0):
    i0 = int(t0 * SR)
    if i0 >= N: return
    sig = sig[: N - i0] * gain
    l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
    L[i0:i0 + len(sig)] += sig * l * 1.414; R[i0:i0 + len(sig)] += sig * r * 1.414


# ---------------------------------------------------------------- tanpura: Pa Sa Sa Sa(low), plucked in turn
SA = 138.59                                # C#3
def pluck(f0, dur=4.6, bright=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    out = np.zeros(n)
    for h in range(1, 34):
        fh = f0 * h * (1 + 0.0004 * h)                          # a little inharmonic stretch
        if fh > 9000: break
        # jawari: the upper partials swell a moment after the pluck, then fall away: the tanpura's buzz
        swell = 1 + 1.8 * bright * (h / 34) * np.exp(-((t - 0.35 - 0.02 * h) / 0.5) ** 2)
        a = (1 / h ** 0.85) * np.exp(-t * (0.55 + 0.05 * h)) * swell
        out += a * np.sin(2 * math.pi * fh * t + rng.uniform(0, 6.28))
    att = np.minimum(1, t / 0.012)
    return out * att / 6.0


strings = [(SA * 0.75, -0.35), (SA, 0.15), (SA, 0.3), (SA * 0.5, -0.1)]   # Pa, Sa, Sa, low Sa
t = 1.8; k = 0
while t < TOTAL:
    f0, pan = strings[k % 4]
    add(pluck(f0 * (1 + rng.normal(0, 0.0007)), bright=0.8 + 0.4 * rng.random()), t, pan)
    t += 1.05 if k % 4 != 3 else 1.6                            # the low Sa rests longer: the drone's breath
    k += 1
drone = env_curve([(0, 0), (1.8, 0), (6, 0.32), (11.5, 0.38), (M + 30, 0.42), (M + 37.5, 0.30), (M + 47.5, 0.42),
                   (M + 58.5, 0.62), (M + 66, 0.55), (TOTAL - 4, 0.45), (TOTAL, 0)])
L *= drone; R *= drone

# ---------------------------------------------------------------- wind: filtered noise, breathing slowly
def wind(dur):
    n = int(dur * SR)
    w = rng.normal(0, 1, n)
    b, a = signal.butter(2, [120 / (SR / 2), 900 / (SR / 2)], "band")
    w = signal.lfilter(b, a, w)
    tt = np.arange(n) / SR
    lfo = 0.55 + 0.45 * np.sin(2 * math.pi * tt / 9.0) * np.sin(2 * math.pi * tt / 3.7 + 1.0)
    return w * lfo / np.std(w)
wg = env_curve([(0, 0), (M, 0), (M + 3, 0.05), (M + 30, 0.06), (M + 37, 0.025), (M + 60, 0.05), (TOTAL - 3, 0.07), (TOTAL, 0)])
wl, wr = wind(TOTAL), wind(TOTAL)
L += wl * wg; R += wr * wg

# ---------------------------------------------------------------- bells, chimes, the drop
def bell(f, dur=7.0, decay=0.6, bright=1.0):
    n = int(dur * SR); tt = np.arange(n) / SR
    ratios = [(0.5, 0.35, 0.5), (1.0, 1.0, 1.0), (2.76, 0.55, 1.6), (5.40, 0.30, 2.6), (8.93, 0.16, 3.8), (13.34, 0.08, 5.0)]
    out = np.zeros(n)
    for r, a, dk in ratios:
        beat = 1 + 0.15 * np.sin(2 * math.pi * (0.7 + r * 0.3) * tt)     # the slow beating of a cast bell
        out += a * (bright if r > 2 else 1) * np.exp(-tt * decay * dk) * beat * np.sin(2 * math.pi * f * r * tt + rng.uniform(0, 6.28))
    return out * np.minimum(1, tt / 0.003) / 2.2


def drop(dur=0.5):
    n = int(dur * SR); tt = np.arange(n) / SR
    f = 1400 * np.exp(-tt * 9) + 380                             # a falling chirp: the plip of a drop
    return np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-tt * 11) * 0.5


add(drop(), 1.06, 0.0, 0.5)
add(bell(SA * 4, decay=0.45), 1.12, 0.0, 0.32)                  # the drop rings
add(bell(SA * 6, decay=0.9, bright=0.6), 8.1, 0.05, 0.16)        # the diya is lit
add(bell(SA * 8, decay=1.4, bright=0.5), 10.9, 0.3, 0.10)        # the spark becomes a star
add(bell(SA * 2, decay=0.35), M + 5.0, 0.4, 0.30)                # Death's door is drawn
add(bell(SA * 1.0, dur=9, decay=0.22), M + 31.0, 0.45, 0.42)     # Yama
for j in range(3):                                               # three boons, three chimes
    add(bell(SA * (4, 5, 6)[j], decay=0.9, bright=0.7), M + 33.0 + j * 1.3, 0.25 + 0.15 * j, 0.15)
add(bell(SA * 1.5, dur=8, decay=0.3), M + 44.2, 0.1, 0.30)       # "Keep them"
add(bell(SA * 3, dur=8, decay=0.35), M + 47.6, -0.2, 0.30)       # the flame in the heart
add(bell(SA * 0.5, dur=10, decay=0.16), M + 58.5, 0.0, 0.50)     # Arise, awake
add(bell(SA * 6, decay=0.6, bright=0.8), M + 64.0, -0.6, 0.18)   # the sun

# ---------------------------------------------------------------- room, master
def reverb(x, secs=2.4, mix=0.22):
    n = int(secs * SR); tt = np.arange(n) / SR
    ir = rng.normal(0, 1, n) * np.exp(-tt * 6.9 / secs)
    b, a = signal.butter(1, 5000 / (SR / 2)); ir = signal.lfilter(b, a, ir); ir /= np.sqrt(np.sum(ir ** 2))
    return x * (1 - mix) + signal.fftconvolve(x, ir)[: len(x)] * mix
L, R = reverb(L), reverb(R)
fade = np.minimum(1, (TOTAL - np.arange(N) / SR) / 3.0)
L *= fade; R *= fade
pk = max(np.abs(L).max(), np.abs(R).max())
st = np.stack([L, R], 1) / pk * 0.84                             # about -1.5 dBFS peak
wavfile.write(sys.argv[1], SR, (st * 32767).astype(np.int16))
print("wrote", sys.argv[1], round(TOTAL, 1), "s")
