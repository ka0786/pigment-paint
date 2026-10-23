"""
Twinkle, Twinkle, Little Star (Jane Taylor, 1806) — a painted nursery rhyme, the words on screen, a music box under them.

A blue night is painted, the title is written by brush and dissolves, and each line of the rhyme has its own beat:
the star is drawn and twinkles; a child is painted on the hill, lit from the star's side; the star rises higher
while birds cross below and mist drifts behind the child; it is cut like a diamond; fireflies rise; its light warms
the world. The music is added by scripts/twinkle_film.sh (LINE_T below is its clock).

  python3 scores/twinkle_star.py out.mp4              video only
  python3 scores/twinkle_star.py out/tw 9,20,33       preview stills
  SCALE=1 ... for a quick 720p draft
"""
import sys, os, math, time
import numpy as np
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from pigment import *
from pigment import rules as R
from pigment.figures import standing

LINES = ["Twinkle, twinkle, little star,", "How I wonder what you are!", "Up above the world so high,",
         "Like a diamond in the sky.", "Twinkle, twinkle, little star,", "How I wonder what you are!"]
LINE_T = [8.0 + 4.5 * k for k in range(len(LINES))]          # each line owns 4.5 s: one 8-beat phrase of the tune
DURATION = LINE_T[-1] + 6.5

W, H, GY = 1280, 720, 540
SCALE = int(os.environ.get("SCALE", "2"))
STAR, WARM, GOLD = (255, 244, 205), (255, 214, 150), (246, 210, 140)
C = lambda pts, n=8, closed=False: R.catmull(np.array(pts, float), n, closed=closed)
circle = lambda cx, cy, r, a0=0.0, a1=2 * math.pi, n=48: np.c_[cx + r * np.cos(np.linspace(a0, a1, n)), cy + r * np.sin(np.linspace(a0, a1, n))]

cv = Canvas(W, H, paper=(10, 14, 40), seed=12, scale=SCALE)
p = Painter(cv, seed=12)
p.layer("mist")           # moving: drifts behind the child (v4.2 depth order)
p.layer("star")           # moving: the star rises and twinkles
p.layer("lines")          # the child
p.layer("title")          # the brush-written title, dissolved before the rhyme
g = np.random.default_rng(4)

# ------------------------------------------------------------------ 1. the night is painted (0-5 s)
SKY0, SKY1 = (10, 14, 40), (52, 48, 108)
with p.passage("sky", start=0.0, hands=18, travel=9000):
    for y in np.arange(-30, GY + 10, 34):
        k = min(1.0, max(0.0, y / GY))
        col = tuple(int(a + (b - a) * k ** 1.6) for a, b in zip(SKY0, SKY1))
        for x0 in (-100, 560):
            p.stroke([(x0, y), (x0 + 820, y + g.uniform(-4, 4))], Mop(48), Gouache(col, opacity=0.85, body=0.0), speed=3600,
                     taper=(0.02, 0.02), end_p=1)
    for y in np.arange(-20, GY - 10, 22):
        for x0 in np.arange(-200, W, 330):
            yy = y + g.uniform(-9, 9); k = min(1.0, max(0.0, yy / GY))
            col = tuple(int(a + (b - a) * k ** 1.6 + g.uniform(-3, 3)) for a, b in zip(SKY0, SKY1))
            x = x0 + g.uniform(-80, 80); L = g.uniform(300, 480)
            p.stroke(R.bezier((x, yy), (x + L / 2, yy + g.uniform(-10, 10)), (x + L, yy + g.uniform(-8, 8)), 18),
                     Mop(g.uniform(20, 30)), Gouache(col, opacity=0.4, body=0.0), speed=2600, taper=(0.15, 0.25), wobble=1.5)

def ridge(base, amp, seed, n=6):
    rg = np.random.default_rng(seed); xs = np.linspace(-40, W + 40, 400); y = np.zeros_like(xs)
    for k in range(1, n + 1):
        y += amp / k ** 1.2 * np.sin(xs / W * math.pi * (k + rg.uniform(0, 1.5)) + rg.uniform(0, 6.28))
    return xs, base - amp * 0.6 - y

with p.passage("hills", after="sky", gap=-1.0, hands=12, travel=9000):
    for base, amp, col, sd in ((GY + 2, 64, (40, 36, 86), 31), (GY + 2, 34, (26, 30, 58), 32)):
        xs, ys = ridge(base, amp, sd)
        for row in np.arange(ys.min() + 1.5, base + 4, 3.0):
            inside = ys < row - 2.6                                   # bands stay under the crest: no steps
            edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                x0, x1 = xs[a], xs[min(b, len(xs) - 1)]
                if x1 - x0 < 3: continue
                c = tuple(int(v + g.uniform(-1.5, 1.5)) for v in col)
                p.stroke([(x0 + 1, row), (x1 - 1, row + g.uniform(-0.6, 0.6))], Flat(2.6), Gouache(c, opacity=0.9, body=0.0),
                         speed=2400, taper=(0.0, 0.0))
        for i0 in range(0, len(xs) - 1, 40):                          # the crest drawn once, smooth
            p.stroke(np.c_[xs[i0:i0 + 42], ys[i0:i0 + 42] + 2.4], Round(3.0), Gouache(col, opacity=0.95, body=0.0),
                     speed=2400, taper=(0.0, 0.0))

with p.passage("ground", after="hills", gap=-0.8, hands=14, travel=9000):
    for y in np.arange(GY - 2, H + 16, 8):
        for x0 in np.arange(-200, W, 300):
            yy = y + g.uniform(-3, 3); k = min(1.0, max(0.0, (yy - GY) / (H - GY)))
            col = tuple(int(a + (b - a) * k ** 0.8 + g.uniform(-3, 3)) for a, b in zip((30, 42, 58), (12, 16, 24)))
            x = x0 + g.uniform(-90, 90); L = g.uniform(260, 460)
            p.stroke(R.bezier((x, yy), (x + L / 2, yy + g.uniform(-2, 2)), (x + L, yy + g.uniform(-2, 2)), 16),
                     Flat(g.uniform(9, 14)), Oil(col, body=0.4, pickup=0.5), speed=1500, drybrush=0.1, taper=(0.1, 0.3))
    for _ in range(80):                                               # tufts of grass
        x = g.uniform(10, W - 10); y = GY + g.uniform(4, 60)
        for k in range(3):
            a = -math.pi / 2 + (k - 1) * 0.35 + g.normal(0, 0.1); L = g.uniform(8, 15)
            p.stroke([(x, y), (x + math.cos(a) * L * 0.5 + 2, y + math.sin(a) * L * 0.6), (x + math.cos(a) * L, y + math.sin(a) * L)],
                     Rigger(0.8), Oil((52, 78, 84), body=0.3), speed=200, taper=(0.05, 0.6))

with p.passage("stars", start=3.0, hands=4, travel=6000):              # small stars, touched in
    for i in range(140):
        x, y = g.uniform(8, W - 8), g.uniform(8, GY - 150)
        r = g.uniform(0.5, 0.9) if i % 6 else g.uniform(1.0, 1.4)
        p.stroke([(x, y), (x + 0.3, y)], Round(r), Luminous((232, 238, 255), glow=0.1 if r > 1 else 0.03), dur=0.02)
        if i % 5 == 0: p.twinkle(x, y, (200, 215, 255), 2 + r, 5.0, period=g.uniform(2, 5), amp=0.8, strength=0.28)

p.pool(880, GY + 74, 170, 24, axis=GY + 36, strength=0.7, tint=(150, 160, 220), ripple=1.2, t0=4.0, fade=2.5)

# mist low over the ground, on a moving sheet: it drifts behind the child
with p.passage("mist", start=4.0, hands=6, layer="mist"):
    for k in range(14):
        y = GY - 60 + g.uniform(0, 70); L = g.uniform(260, 480); x = g.uniform(60, W - 40 - L)
        p.stroke(R.bezier((x, y), (x + L / 2, y + g.uniform(-5, 5)), (x + L, y + g.uniform(-4, 4)), 16),
                 Mop(g.uniform(14, 24)), Gouache((96, 104, 170), opacity=0.16, body=0.0), speed=900, taper=(0.3, 0.3), wobble=1.0)
p.move("mist", 4.0, DURATION - 4.0, dx=-60)
p.sway("mist", amp=(5, 1.5), period=11.0, t0=4.0)

# ------------------------------------------------------------------ 2. the title, written by brush (1.8-7.5 s)
TITLE, TH = "Twinkle, Twinkle, Little Star", 54                       # Hershey script: real pen strokes, in writing order, i-dots included
tx = W / 2 - R.text_width(TITLE, TH, font="scripts") / 2
with p.passage("title", start=1.6, hands=1, travel=3000, pause=0.0, layer="title"):
    for st in R.handwriting(TITLE, tx, 270, TH, font="scripts", rng=g, jitter=0.15, slant=0.12):
        p.stroke(st, Rigger(1.5), Luminous(GOLD, glow=0.16), speed=520, taper=(0.06, 0.2), end_p=0.4, wobble=0.1)
p.opacity("title", max(s.t0 + s.dur for s in p.groups["title"]) + 0.6, 1.0, 0.0)   # holds a moment once written

# ------------------------------------------------------------------ 3. "Twinkle, twinkle, little star"
SX, SY = 900, 190
def star_pts(cx, cy, ro, ri, rot=-math.pi / 2):
    return [(cx + (ro if i % 2 == 0 else ri) * math.cos(rot + i * math.pi / 5),
             cy + (ro if i % 2 == 0 else ri) * math.sin(rot + i * math.pi / 5)) for i in range(11)]
with p.passage("star", start=LINE_T[0], layer="star"):
    p.stroke(star_pts(SX, SY, 26, 11), Rigger(1.5), Luminous(STAR, glow=0.35), dur=1.4, taper=(0, 0), end_p=1)
    p.stroke(circle(SX, SY, 5), Mop(20), Light(STAR, intensity=0.12), at=LINE_T[0] + 1.0, dur=1.0)
    p.stroke(circle(SX, SY, 14), Mop(44), Light((200, 210, 255), intensity=0.02), at=LINE_T[0] + 1.3, dur=1.2)
for k, t in enumerate(np.arange(LINE_T[0] + 1.6, DURATION, 0.55)):    # it twinkles: the whole star sheet breathes
    p.opacity("star", float(t), 0.27, 0.72 if k % 2 == 0 else 1.0)

# ------------------------------------------------------------------ 4. "How I wonder what you are!" — a child, lit by the star
CX = 360
kid = standing(CX, GY + 2, s=1.45, facing=1, step=0.15, arm=-0.25)
KID_END = kid.paint(p, LINE_T[1], light=(1.0, -0.7), layer="lines", speed=900, hands=18, seed=6,
                    palette=dict(shadow=(14, 12, 26), body=(58, 44, 60), lit=(214, 176, 150), rim=(240, 236, 255)))

# ------------------------------------------------------------------ 5. "Up above the world so high" — the star rises, birds below
p.move("star", LINE_T[2] + 0.2, 3.2, dy=-70, scale=1.12, pivot=(SX, SY))
p.flock([(-40, 360), (420, 300), (900, 330), (1360, 280)], LINE_T[2] + 0.4, 9.0, n=5, size=8, strength=0.6, spread=24, seed=9)

# ------------------------------------------------------------------ 6. "Like a diamond in the sky" — facets and sparkle
with p.passage("diamond", start=LINE_T[3] + 0.2, layer="star"):
    d = [(SX, SY - 52), (SX + 34, SY), (SX, SY + 52), (SX - 34, SY), (SX, SY - 52)]
    p.stroke(d, Rigger(1.0), Luminous((220, 232, 255), glow=0.2), dur=1.3, taper=(0, 0), end_p=1)
    for a, b in ((d[0], d[2]), (d[1], d[3])):
        p.stroke([a, b], Rigger(0.6), Luminous((210, 224, 255), glow=0.08, opacity=0.7), dur=0.5, taper=(0.2, 0.2))
    for i in range(8):                                                 # rays
        a = i / 8 * 2 * math.pi + math.pi / 8; r0, r1 = 40, 62 + (14 if i % 2 else 0)
        p.stroke([(SX + r0 * math.cos(a), SY + r0 * math.sin(a)), (SX + r1 * math.cos(a), SY + r1 * math.sin(a))], Rigger(0.7),
                 Luminous(STAR, glow=0.1), at=LINE_T[3] + 1.4 + i * 0.06, dur=0.25, taper=(0, 0.6), end_p=0.2)

# ------------------------------------------------------------------ 7. "Twinkle, twinkle..." again — fireflies; then its light on the world
p.air(70, (255, 226, 140), t0=LINE_T[4], t1=DURATION + 1, region=(0, 380, W, GY + 40), vel=(0, -3.5), spread=4, size=1.1,
      strength=0.75, seed=5)
p.light(SX, SY - 70, (220, 226, 255), intensity=0.45, radius=330, t0=LINE_T[5], fade=2.0, casters=["lines"], ground=GY + 2, pool=0.05)
p.light(CX + 20, GY - 60, WARM, intensity=0.25, radius=60, t0=LINE_T[4] + 0.5, fade=1.5, flicker=0.2)   # a firefly at the child's hand

# ------------------------------------------------------------------ type: each line under its beat
for t, txt in zip(LINE_T, LINES):
    p.text(txt, W / 2, 662, t + 0.2, t + 4.0, size=30, font="EBGaramond-Italic.ttf", color=(246, 240, 226),
           per_word=0.2, fade=0.45, fade_out=0.5, shade=0.4)

spec = dict(duration=DURATION, fps=24, light=(-2.4, -1.4), elev=0.55, glow_cap=6.0, encode=os.environ.get("ENC", "delivery"),
            camera=((1.0, 0.5, 0.5), (1.06, 0.6, 0.42)))
if __name__ == "__main__":
    for r in p.log: print(r)
    print("strokes", len(p.strokes), "scale", SCALE, "duration", DURATION)
    out = sys.argv[1]
    prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    t = time.time()
    p.render(out, spec, previews=prev)
    print("render", round(time.time() - t, 1), "s")
