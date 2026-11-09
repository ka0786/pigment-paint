"""Line mode — the udbhava look: luminous single lines on a living night ground.
The tree grows causally (each branch starts when the growth front reaches it), text is handwritten."""
import sys, math, numpy as np
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment import rules as R

W, H = 1280, 720
cv = Canvas(W, H, paper=(14, 20, 44), seed=3)
p = Painter(cv, seed=3); rng = p.rng
GOLD, WHITE, TEAL, BLUE = (240, 196, 110), (245, 245, 240), (90, 210, 190), (150, 185, 255)
GY, TX = 610, 400

# stars touched in, then they breathe
with p.passage("stars", start=0.2, hands=6, travel=4000, pause=0.02):
    for i in range(160):
        x, y = rng.uniform(20, W - 20), rng.uniform(20, GY - 40)
        r = rng.uniform(0.5, 1.1) if i % 8 else rng.uniform(1.3, 1.9)
        p.stroke([(x, y), (x + .3, y)], Round(r), Gouache((235, 238, 255)), dur=0.03)
        if i % 4 == 0: p.twinkle(x, y, (200, 215, 255), 2 + r, 1.0, period=rng.uniform(2, 5), amp=0.8, strength=0.3)

with p.passage("horizon", after="stars", gap=-1.5, hands=1):
    p.stroke(R.bezier((TX, GY), (TX - 300, GY + 1), (60, GY + 2)), Rigger(1.0), Luminous(GOLD, glow=0.12), speed=500, taper=(0, .6), end_p=0.05)
with p.passage("horizon2", after="stars", gap=-1.5, hands=1):
    p.stroke(R.bezier((TX, GY), (TX + 400, GY + 1), (W - 60, GY + 2)), Rigger(1.0), Luminous(GOLD, glow=0.12), speed=500, taper=(0, .6), end_p=0.05)
with p.passage("seed", after="horizon", gap=0.2, hands=1):
    p.stroke([(TX, GY - 1), (TX + .4, GY - 1)], Mop(8), Light(GOLD, intensity=0.5), dur=0.6)
    p.stroke([(TX, GY - 1), (TX + .4, GY - 1)], Round(2.2), Gouache((255, 240, 200)), dur=0.3)

# causal growth: arrival time of each node = path distance from the seed / growth speed
att = R.scatter(TX, 300, 270, 150, 420, rng); att = att[att[:, 1] < 360]
N, P, rad = R.space_colonization((TX, GY), att, step=7, influence=110, kill=12, trunk_len=200, iters=220, sway=0.1, flare=0.6)
dist = np.zeros(len(N))
for i in range(1, len(N)): dist[i] = dist[P[i]] + np.linalg.norm(N[i] - N[P[i]])
T0 = p.ends["seed"] + 0.1; SPEED = 55.0
arrive = lambda i: T0 + dist[i] / SPEED * (1 - 0.35 * min(1, dist[i] / 500))   # growth slows, then twigs flicker out
k = 3.4 / rad.max()
idx = {tuple(np.round(n, 3)): i for i, n in enumerate(N)}
with p.passage("tree", start=T0, hands=1):
    for pts, rr, d in R.limbs(N, P, rad):
        i0, i1 = idx[tuple(np.round(pts[0], 3))], idx[tuple(np.round(pts[-1], 3))]
        a, b = arrive(i0), arrive(i1)
        p.stroke(pts, Rigger(1), Luminous(GOLD, glow=0.05), radii=np.maximum(rr * k, 0.6), at=a, dur=max(0.05, b - a),
                 taper=(0.0, 0.2), end_p=0.4, wobble=0.15)
tree_end = p.ends["tree"]

# canopy: teal leaf strokes bloom from the tips outward
tipsN = R.tips(N, P)
with p.passage("leaves", start=tree_end - 2.0, hands=1):
    for i in tipsN:
        for _ in range(4):
            x, y = N[i] + rng.normal(0, 7, 2); a = rng.uniform(-3.0, -0.2); ln = rng.uniform(8, 15)
            path = R.bezier((x, y), (x + math.cos(a - .5) * ln * .6, y + math.sin(a - .5) * ln * .6), (x + math.cos(a) * ln, y + math.sin(a) * ln), 10)
            p.stroke(path, Rigger(0.9), Luminous(TEAL, glow=0.08), at=arrive(i) + rng.uniform(0, 1.6), dur=0.25, taper=(.2, .5), end_p=.1)
leaves_end = p.ends["leaves"]

PY = 470
BODY = [(0.98, -0.93), (0.78, -1.03), (0.62, -1.18), (0.42, -1.17), (0.28, -1.02), (0.08, -0.88), (-0.35, -0.74),
        (-0.75, -0.57), (-1.05, -0.40), (-1.62, -0.14), (-1.72, -0.03), (-1.02, -0.19), (-0.55, -0.15),
        (-0.05, -0.08), (0.35, -0.24), (0.62, -0.54), (0.78, -0.83)]
WING = [(0.32, -0.84), (-0.2, -0.72), (-0.8, -0.47), (-1.18, -0.30), (-0.72, -0.30), (-0.12, -0.38), (0.26, -0.56)]
def line_bird(name, bx, by, s, facing, col, after, gap):
    T_ = lambda pts: np.array([(bx + facing * x * s, by + y * s) for x, y in pts])
    with p.passage(name, after=after, gap=gap, hands=1, travel=800, pause=0.08):
        p.stroke(R.catmull(T_(BODY), 8, closed=True), Rigger(1.1), Luminous(col, glow=0.14), speed=170, taper=(.02, .06), end_p=.6)
        p.stroke(R.catmull(T_(WING[:5]), 8), Rigger(0.9), Luminous(col, glow=0.1), speed=200, taper=(.1, .4))
        e = T_([(0.62, -0.98)])[0]; p.stroke([e, e + .3], Round(1.4), Luminous(col), dur=0.1)
        for lx in (0.08, -0.14): p.stroke(T_([(lx, -0.09), (lx + 0.03, 0.06)]), Rigger(0.7), Luminous(GOLD, glow=.05), speed=50)
    return T_(BODY)
# perches grow off the trunk
with p.passage("perch", start=leaves_end - 1.5, hands=2):
    for far in (TX - 250, TX + 230):
        p.stroke(R.catmull([(TX, PY + 6), (TX + (far - TX) * .5, PY + 3), (far, PY + 7)], 10), Rigger(1.2), Luminous(GOLD, glow=0.1), speed=260, taper=(0, .7), end_p=.05)
jiva = line_bird("jiva", TX - 175, PY + 4, 30, 1, WHITE, "perch", 0.2)
sakshi = line_bird("sakshi", TX + 165, PY + 4, 30, -1, WHITE, "jiva", 0.3)

with p.passage("fruit", after="sakshi", gap=0.2, hands=3, travel=2000, pause=0.1):
    for i in rng.choice(tipsN, 9, replace=False):
        x, y = N[i] + (0, 9); u = np.linspace(0, 2 * math.pi * 1.1, 20)
        p.stroke(np.c_[x + 3.2 * np.cos(u), y + 3.2 * np.sin(u)], Rigger(0.9), Luminous(GOLD, glow=.25), dur=0.25)

def halo(pts, col, dur, inten):
    c = pts.mean(0)
    p.stroke([(c[0] + 28 * math.cos(a), c[1] + 15 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)], Mop(26), Light(col, intensity=inten), dur=dur, taper=(.1, .1), end_p=1)
with p.passage("witness", after="fruit", gap=0.3, hands=1):
    halo(sakshi, BLUE, 2.0, 0.04)

def write(text, x, y, size, col, name, after, gap, brush=1.2, speed=240):
    with p.passage(name, after=after, gap=gap, hands=1, travel=900, pause=0.03):
        for path in R.handwriting(text, x, y, size, font="scripts", rng=rng, jitter=0.1, slant=0.1):
            p.stroke(path, Rigger(brush), Luminous(col, glow=0.12), speed=speed, taper=(.08, .25), end_p=.35, wobble=.1)
write("Two birds. One tree.", 790, 470, 44, WHITE, "t1", "witness", 0.2, brush=1.4)
write("There was only ever one bird.", 800, 530, 26, GOLD, "t2", "t1", 0.5, brush=1.0)
with p.passage("oneness", after="t2", gap=-0.5, hands=1):
    halo(jiva, BLUE, 2.0, 0.04)

spec = {"duration": p.ends["oneness"] + 2.5, "fps": 24, "light": (-2.4, -1.0), "camera": ((1.0, .5, .5), (1.06, .5, .52))}
for r in p.log: print(r)
print("strokes", len(p.strokes), "duration", round(spec["duration"], 1))
if __name__ == "__main__":
    prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    p.render(sys.argv[1], spec, previews=prev)
