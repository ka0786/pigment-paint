"""
Sound for Twinkle, Twinkle, Little Star: a music box plays the tune (traditional, public domain), one 8-beat phrase
under each narrated line, over a soft night pad, with glass chimes while the title is written. Narration lines
(mono WAVs l1.wav ... l6.wav, any sample rate) are laid at their beats and the music ducks under the voice.
All synthesised with numpy; writes a 48 kHz stereo WAV.

    python3 sound/twinkle_sound.py out.wav TOTAL_SECONDS NARRATION_DIR
"""
import os, sys, math
import numpy as np
from scipy.io import wavfile
from scipy import signal
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SR = 48000
OUT, TOTAL, NARR = sys.argv[1], float(sys.argv[2]), sys.argv[3]
LINE_T = [8.0 + 4.5 * k for k in range(6)]                    # the score's clock (scores/twinkle_star.py)
N = int(TOTAL * SR); L = np.zeros(N); Rr = np.zeros(N)
rng = np.random.default_rng(3)


def add(buf, x, t, gain=1.0):
    i = int(t * SR); j = min(N, i + len(x))
    if i < N and j > i: buf[i:j] += x[: j - i] * gain


def music_box(freq, dur=1.6):
    """plucked comb: a bright attack, inharmonic partials, a long ring"""
    t = np.arange(int(dur * SR)) / SR
    env = (1 - np.exp(-t / 0.004)) * np.exp(-t / 0.55)
    x = np.sin(2 * math.pi * freq * t) + 0.35 * np.sin(2 * math.pi * freq * 2.0 * t) * np.exp(-t / 0.25) \
        + 0.18 * np.sin(2 * math.pi * freq * 3.98 * t) * np.exp(-t / 0.12)
    return x * env


def chime(freq, dur=3.0):
    t = np.arange(int(dur * SR)) / SR
    return sum(a * np.sin(2 * math.pi * freq * m * t) * np.exp(-t / d) for m, a, d in ((1, 1, 1.4), (2.76, 0.45, 0.6), (5.4, 0.2, 0.3)))


midi = lambda m: 440.0 * 2 ** ((m - 69) / 12)
C, D, E, F, G, A = 72, 74, 76, 77, 79, 81                     # an octave above middle C: music-box register
PHRASES = [[C, C, G, G, A, A, G], [F, F, E, E, D, D, C], [G, G, F, F, E, E, D],
           [G, G, F, F, E, E, D], [C, C, G, G, A, A, G], [F, F, E, E, D, D, C]]
BEAT = 4.5 / 8                                                 # 8 beats per line; the last note of a phrase is held 2 beats
for t0, ph in zip(LINE_T, PHRASES):
    for i, m in enumerate(ph):
        pan = 0.5 + 0.18 * math.sin(i)
        x = music_box(midi(m), 2.2 if i == 6 else 1.4)
        add(L, x, t0 - 0.15 + i * BEAT, 0.22 * (1 - pan) * 2); add(Rr, x, t0 - 0.15 + i * BEAT, 0.22 * pan * 2)

# glass chimes as the title is written, and one as the star appears
for k, t in enumerate((1.8, 2.9, 4.0, 5.1)):
    x = chime(midi([84, 88, 91, 96][k])); add(L, x, t, 0.07); add(Rr, x, t + 0.012, 0.07)
x = chime(midi(96)); add(L, x, LINE_T[0] + 0.6, 0.09); add(Rr, x, LINE_T[0] + 0.62, 0.09)

# night pad: a quiet open fifth that breathes, plus a little air
t = np.arange(N) / SR
pad = sum(a * np.sin(2 * math.pi * midi(m) * t + rng.uniform(0, 6.28)) for m, a in ((48, 1.0), (55, 0.7), (60, 0.45), (67, 0.25)))
pad *= (0.6 + 0.4 * np.sin(2 * math.pi * t / 9.0)) * np.clip(t / 4.0, 0, 1) * np.clip((TOTAL - t) / 3.0, 0, 1)
b, a = signal.butter(2, 900 / (SR / 2))
air = signal.lfilter(b, a, rng.normal(0, 1, N)) * (0.6 + 0.4 * np.sin(2 * math.pi * t / 13.0 + 1.0))
L += pad * 0.018 + air * 0.010; Rr += pad * 0.018 + air * 0.012

# narration on its beats; the music ducks under the voice
voice = np.zeros(N)
for k, t0 in enumerate(LINE_T):
    sr, x = wavfile.read(os.path.join(NARR, f"l{k + 1}.wav"))
    x = x.astype(np.float64); x = x.mean(1) if x.ndim == 2 else x; x /= max(1e-9, np.abs(x).max())
    if sr != SR: x = signal.resample_poly(x, SR, sr)
    add(voice, x, t0 + 0.3, 0.8)
duck = 1 - 0.55 * np.clip(signal.lfilter([1], [1, -0.9995], np.abs(voice)) * 0.003, 0, 1)
L = L * duck + voice; Rr = Rr * duck + voice
st = np.c_[L, Rr]; st /= max(1.0, np.abs(st).max() / 0.92)
st *= np.clip((TOTAL - np.arange(N) / SR) / 2.0, 0, 1)[:, None]          # fade out over the last 2 s
wavfile.write(OUT, SR, (st * 32767).astype(np.int16))
print("wrote", OUT, round(TOTAL, 1), "s")
