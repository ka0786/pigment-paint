"""
v4 introduction for Nachiketa (12 s): a gold drop falls on black paper and blooms into the dusk, the title
कठोपनिषद् is written by brush in stroke order (headline last), a diya is lit, its spark rises to become
the first star, and the page clears to the night where the film begins.

  python3 scores/nachiketa_intro.py out.mp4 | prefix 2,6,9
"""
import sys, os, math, time
import numpy as np
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from pigment import *
from pigment import rules as R
from pigment.calligraphy import glyph_strokes

W, H = 1280, 720
SCALE = int(os.environ.get("SCALE", "2"))
NIGHT = (13, 15, 34)
GOLD, EMBER = (242, 198, 112), (255, 168, 72)
C = lambda pts, n=8, closed=False: R.catmull(np.array(pts, float), n, closed=closed)
circle = lambda cx, cy, r, a0=0.0, a1=2 * math.pi, n=48: np.c_[cx + r * np.cos(np.linspace(a0, a1, n)), cy + r * np.sin(np.linspace(a0, a1, n))]
cv = Canvas(W, H, paper=NIGHT, seed=17, scale=SCALE)
p = Painter(cv, seed=17)
p.layer("fx")          # the drop and its splash: faded on their own sheet so the bloom beneath is untouched
g = np.random.default_rng(5)
CX, CY = 640, 300

# 1. a drop of gold falls (0.5-1.1 s) and strikes the paper
with p.passage("drop", start=0.5, layer="fx"):
    p.stroke([(CX, -20), (CX, CY)], Rigger(1.3), Luminous(GOLD, glow=0.3), dur=0.55, taper=(0.9, 0.0), end_p=1)
p.fade(1.15, 0.45, passage="drop", layer="fx")
with p.passage("strike", start=1.08, hands=6, layer="fx"):
    p.stroke(circle(CX, CY, 3, n=12), Round(4), Luminous((255, 236, 200), glow=0.6), dur=0.15)
    for k, r in enumerate((10, 18, 28, 40, 54)):           # the ring of the splash opens
        p.stroke(circle(CX, CY, r, n=72), Rigger(0.8), Luminous(GOLD, glow=0.05, opacity=0.8 - k * 0.12), at=1.12 + k * 0.07, dur=0.35, taper=(0, 0))
p.fade(2.2, 1.2, passage="strike", keep=0.0, layer="fx")

# 2. it blooms into the dusk: paint radiates out from where it fell (1.4-4.6 s)
with p.passage("bloom", start=1.35, hands=30, travel=14000):
    # v4.2: no rings. Each stroke starts at its own radius (a continuous spread, not 22 px steps), sweeps a short
    # outward spiral, and a second pass of radial strokes and crossing glazes breaks up any circular rhythm
    rs = np.sort(np.sqrt(g.uniform(0, 1, 1250)) * 990 + 10)
    for r in rs:
        k = min(1.0, r / 720)
        col = tuple(int(a + (b - a) * k ** 0.7 + g.uniform(-4, 4)) for a, b in zip((104, 66, 92), (16, 18, 44)))
        a0 = g.uniform(0, 2 * math.pi); da = g.uniform(0.35, 0.8) * min(1.0, 160 / r + 0.25); grow = g.uniform(1.06, 1.22)
        u = np.linspace(0, 1, 14); ang = a0 + da * u; rad = r * (1 + (grow - 1) * u)
        path = np.c_[CX + rad * np.cos(ang), CY + rad * np.sin(ang)] + g.normal(0, 4, 2)
        p.stroke(path, Mop(g.uniform(30, 48) + r * 0.04), Gouache(col, opacity=0.18, body=0.0), speed=2400 + r * 3,
                 taper=(0.35, 0.35), wobble=1.4)
    for j in range(140):                                         # radial sweeps, out from the drop
        a0 = g.uniform(0, 2 * math.pi); r0 = g.uniform(40, 700); r1 = r0 + g.uniform(120, 300)
        k = min(1.0, (r0 + r1) / 2 / 720)
        col = tuple(int(a + (b - a) * k ** 0.7 + g.uniform(-3, 3)) for a, b in zip((104, 66, 92), (16, 18, 44)))
        bend = g.uniform(-0.12, 0.12)
        u = np.linspace(0, 1, 10); ang = a0 + bend * u; rad = r0 + (r1 - r0) * u
        p.stroke(np.c_[CX + rad * np.cos(ang), CY + rad * np.sin(ang)], Mop(g.uniform(22, 36)),
                 Gouache(col, opacity=0.14, body=0.0), at=1.6 + r0 / 330, speed=2600, taper=(0.3, 0.4), wobble=2.0)
with p.passage("warm", start=1.3):
    p.stroke(circle(CX, CY, 30), Mop(80), Light((255, 190, 120), intensity=0.03), at=1.3, dur=2.0)

# 3. the title is written by brush, in stroke order, headline last (4.0-8.3 s)
strokes = glyph_strokes("कठोपनिषद्", "NotoSerifDevanagari.ttf", 104, CX, CY, min_len=3)
# v4.2: chain fragments the skeleton tracer broke apart (the cause of the beads): join a stroke onto the
# previous one when it starts (or ends) within 5 px of where that one ended
chained = []
for path, r in strokes:
    pa = np.asarray(path, float)
    if chained:
        q, rq = chained[-1]
        if np.hypot(*(pa[0] - q[-1])) < 5: chained[-1] = (np.vstack([q, pa]), max(r, rq)); continue
        if np.hypot(*(pa[-1] - q[-1])) < 5: chained[-1] = (np.vstack([q, pa[::-1]]), max(r, rq)); continue
    chained.append((pa, r))
strokes = [(pa, r) for pa, r in chained if len(pa) >= 4 or np.ptp(pa, 0).max() > 4]
print("title fragments chained into", len(strokes))
with p.passage("title", start=4.0, hands=4, travel=2400, pause=0.03):
    for path, r in strokes:
        if len(path) >= 7:                                       # v4.2: smooth the traced skeleton: no beading
            pp = np.asarray(path, float); kk = np.ones(5) / 5
            sm = np.c_[np.convolve(np.pad(pp[:, 0], 2, mode="edge"), kk, "valid"), np.convolve(np.pad(pp[:, 1], 2, mode="edge"), kk, "valid")]
            sm[0], sm[-1] = pp[0], pp[-1]
            path = sm
        # v4.2: no taper at the joins: tapered ends between fragments were the beads
        p.stroke(path, Rigger(max(1.0, r * 1.3)), Luminous(GOLD, glow=0.14), speed=300, taper=(0.0, 0.0), end_p=1.0, wobble=0.0)
print("title strokes", len(strokes), "ends", round(max(s.t0 + s.dur for s in p.groups["title"]), 2))
p.text("KATHA UPANISHAD", CX, CY + 92, 7.4, 9.9, size=22, font="Cormorant.ttf", color=(240, 232, 214), tracking=9, glow=0.2, fade=1.0, fade_out=0.8)
p.text("the boy who questioned Death", CX, CY + 124, 8.0, 9.9, size=17, font="EBGaramond-Italic.ttf", color=(206, 200, 222), fade=1.0, fade_out=0.8)

# 4. a diya is lit (8.0-9.2 s); its spark rises and becomes the first star
LX, LY = CX, 540
with p.passage("diya", start=8.0, hands=4):
    p.stroke(C([(LX - 22, LY - 10), (LX - 14, LY + 4), (LX + 14, LY + 4), (LX + 22, LY - 10)]), Rigger(1.1), Luminous(GOLD, glow=0.08), speed=90)
    p.stroke([(LX - 23, LY - 10), (LX + 23, LY - 10)], Rigger(0.9), Luminous(GOLD, glow=0.05), speed=90)
    p.stroke(C([(LX, LY - 12), (LX - 6, LY - 22), (LX, LY - 38), (LX + 6, LY - 22), (LX, LY - 12)], 8), Rigger(1.0), Luminous(EMBER, glow=0.6), speed=50)
    p.stroke(circle(LX, LY - 22, 26), Mop(26), Light(EMBER, intensity=0.06), dur=0.9)
p.twinkle(LX, LY - 24, EMBER, 6, 8.9, period=0.8, amp=0.5, strength=0.7, t1=10.0, fade=1.0)
SX, SY = 780, 132
p.flock([(LX, LY - 40), (LX + 40, 380), (SX - 30, 220), (SX, SY)], 9.2, 2.0, n=1, size=1.4, strength=1.6, seed=2, fade=0.2)

# 5. the page clears to night, the star stays (9.9-11.2 s)
p.fade(9.9, 1.25, rect=(0, 0, W, H), soft=30)
with p.passage("star", start=11.15):
    p.stroke([(SX, SY), (SX + 0.3, SY)], Round(1.6), Luminous((240, 244, 255), glow=0.3), at=11.15, dur=0.05)
p.twinkle(SX, SY, (210, 220, 255), 5, 11.15, period=2.5, amp=0.6, strength=0.6)

spec = dict(duration=12.0, fps=24, light=(-2.3, -2.2), elev=0.55, glow_cap=6.0, encode=os.environ.get("ENC", "delivery"))
print("strokes", len(p.strokes))
prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
t = time.time(); p.render(sys.argv[1], spec, previews=prev); print("render", round(time.time() - t, 1), "s")
