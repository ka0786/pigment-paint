"""Two Birds, One Tree — painted in passages, the way a painter works:
sketch -> sky wash -> glaze -> block-in -> form -> foliage dark/mid/light -> birds -> highlights -> light -> lettering."""
import sys, math, numpy as np
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment import rules as R

W, H = 1280, 720
cv = Canvas(W, H, paper=(238, 230, 212), seed=11)
p = Painter(cv, seed=11); rng = p.rng
X = lambda f: f * W; Y = lambda f: f * H

GROUND_Y = Y(0.86); TX = X(0.33)
CROWN = dict(cx=TX, cy=Y(0.36), rx=310, ry=175)
PERCH_Y = Y(0.70)

# ---------------------------------------------------------------- 1. sketch (graphite on bare paper)
with p.passage("sketch", start=0.5, hands=1, travel=2500, pause=0.08):
    g = Charcoal((70, 70, 80), strength=0.35)
    p.stroke(R.bezier((X(.07), GROUND_Y), (X(.5), GROUND_Y + 4), (X(.93), GROUND_Y - 2)), Round(1.6), g, speed=1400, drybrush=0.4)
    p.stroke(R.bezier((TX, GROUND_Y), (TX - 6, Y(.7)), (TX + 4, Y(.55))), Round(1.6), g, speed=500)
    arc = [(CROWN["cx"] + CROWN["rx"] * math.cos(a), CROWN["cy"] + CROWN["ry"] * 0.9 * math.sin(a)) for a in np.linspace(math.pi * 0.95, math.pi * 2.05, 9)]
    p.stroke(R.catmull(arc, 10), Round(1.4), g, speed=1500)
    p.stroke(R.bezier((X(.1), PERCH_Y + 3), (X(.33), PERCH_Y - 4), (X(.58), PERCH_Y + 2)), Round(1.4), g, speed=1500)
    for bx in (X(.2), X(.47)):
        p.stroke([(bx + 30 * math.cos(a), PERCH_Y - 14 + 12 * math.sin(a)) for a in np.linspace(0, 6.4, 20)], Round(1.2), g, speed=700)

# ---------------------------------------------------------------- 2. the sky wash (wet into wet)
SKY = [(18, 30, 70), (24, 32, 80), (34, 34, 90), (48, 40, 96), (60, 50, 100), (90, 70, 110), (130, 90, 125)]
with p.passage("wash", after="sketch", gap=0.4, hands=1, travel=1600, pause=0.08):
    rows = R.bands(X(.03), X(.97), Y(.05), GROUND_Y + 6, 13, rng, sway=0.03)
    for i, path in enumerate(rows):
        c = SKY[min(len(SKY) - 1, int(i / len(rows) * len(SKY)))]
        p.stroke(path, Mop(48), Watercolor(c, strength=0.36 if i < 9 else 0.28, water=1.0), dur=0.4, taper=(0.04, 0.12), end_p=0.5)
    for path in R.bands(X(.03), X(.97), GROUND_Y + 2, Y(.95), 3, rng, sway=0.01):
        p.stroke(path, Flat(34), Watercolor((40, 30, 30), strength=0.6), dur=0.38, taper=(0.03, 0.1), end_p=0.6)

with p.passage("glaze", after="wash", gap=0.9, hands=1, travel=1600, pause=0.1):
    for path in R.bands(X(.04), X(.96), Y(.05), Y(.55), 6, rng, sway=0.04):
        p.stroke(path, Mop(42), Watercolor((26, 36, 88), strength=0.25), dur=0.42, taper=(0.05, 0.15), end_p=0.4)

# ---------------------------------------------------------------- 3. the tree: block-in (dark), then form (lit side)
att = R.scatter(CROWN["cx"], CROWN["cy"], CROWN["rx"], CROWN["ry"], 520, rng)
att = att[att[:, 1] < CROWN["cy"] + CROWN["ry"] * 0.45]
N, P, rad = R.space_colonization((TX, GROUND_Y), att, step=7, influence=110, kill=13, trunk_len=215, iters=220, sway=0.12, flare=0.9)
print("tree nodes", len(N), "tips", len(R.tips(N, P)))
L = R.limbs(N, P, rad)
k = 14.0 / rad.max()
L.sort(key=lambda l: (l[2], -l[1].max()))
with p.passage("block-in", after="glaze", gap=0.4, hands=5, travel=1100, pause=0.06):
    for pts, rr, d in L:
        p.stroke(pts, Round(4), Oil((88, 58, 34), body=0.9), radii=np.maximum(rr * k, 0.9),
                 speed=380 + 120 * d, taper=(0.0, 0.15), end_p=0.45, dry=0.25, wobble=0.3)
with p.passage("form", after="block-in", gap=-3.0, hands=4, travel=1100, pause=0.05):
    for pts, rr, d in L:
        if rr.max() * k < 2.2: continue
        tan = np.gradient(pts, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        nor = np.c_[-tan[:, 1], tan[:, 0]]
        side = np.sign((nor * np.array([0.8, -0.6])).sum(1))[:, None]     # light from upper right
        off = pts + nor * side * (rr * k * 0.45)[:, None]
        p.stroke(off, Round(3), Oil((214, 162, 84), body=1.2, pickup=0.25), radii=np.maximum(rr * k * 0.4, 0.8),
                 speed=480, taper=(0.1, 0.4), end_p=0.2, dry=0.5, drybrush=0.5, wobble=0.2)

# ---------------------------------------------------------------- 4. foliage: dark masses, mid, light
T = N[(rad * k < 1.8) & (N[:, 1] < CROWN['cy'] + CROWN['ry'] * 0.5)]
print('leaf sites', len(T))
def leaf_dabs(n, brush, med, bias, size, spread=10):
    out = []
    idx = rng.choice(len(T), n)
    for x, y in T[idx]:
        x += rng.normal(bias[0], spread); y += rng.normal(bias[1], spread * 0.8)
        a = rng.uniform(-2.6, -0.5); ln = rng.uniform(5, 11)
        ln *= 1.6
        path = R.bezier((x, y), (x + math.cos(a) * ln * 0.5 + rng.normal(0, 3), y + math.sin(a) * ln * 0.5), (x + math.cos(a) * ln, y + math.sin(a) * ln), 8)
        out.append(p.stroke(path, brush, med, dur=rng.uniform(0.06, 0.12), size=size * rng.uniform(0.75, 1.2), taper=(0.3, 0.5), end_p=0.1, dry=0.2))
    return out
with p.passage("foliage-dark", after="form", gap=-1.5, hands=14, travel=1600, pause=0.02):
    for x, y in T[rng.choice(len(T), 90)]:      # sponge the dark masses first
        x += rng.normal(-6, 12); y += rng.normal(8, 9)
        p.stroke(R.bezier((x, y), (x + rng.normal(0, 8), y - 6), (x + rng.normal(0, 14), y + rng.normal(0, 6)), 10),
                 Sponge(12), Oil((14, 42, 46), body=0.6), dur=0.12, taper=(0.2, 0.3))
    leaf_dabs(220, Filbert(7), Oil((20, 62, 66), body=1.0), (-4, 6), 7, 14)
    for x, y in T[rng.choice(len(T), 60)]:      # fan texture
        p.stroke(R.bezier((x - 8, y + 4), (x, y - 4), (x + 8, y + 2), 8), Fan(9), Oil((30, 90, 86)), dur=0.1)
with p.passage("foliage-mid", after="foliage-dark", gap=-1.2, hands=14, travel=1600, pause=0.02):
    leaf_dabs(300, Filbert(5), Gouache((58, 146, 128)), (2, -2), 5, 11)
with p.passage("foliage-light", after="foliage-mid", gap=-0.8, hands=10, travel=1600, pause=0.02):
    leaf_dabs(170, Filbert(4), Gouache((165, 226, 202)), (8, -9), 3.8, 9)

# ---------------------------------------------------------------- 5. perch
with p.passage("perch", after="foliage-light", gap=-0.5, hands=2):
    for far in (X(.08), X(.61)):
        perch = R.catmull([(TX, PERCH_Y - 6), (TX + (far - TX) * 0.35, PERCH_Y - 1), (TX + (far - TX) * 0.75, PERCH_Y + 1), (far, PERCH_Y + 6)], 14)
        p.stroke(perch, Round(4.2), Oil((88, 58, 34)), speed=380, taper=(0.0, 0.5), end_p=0.15)
        p.stroke(perch + [0, -1.6], Round(1.5), Oil((214, 162, 84), pickup=0.2), speed=480, taper=(0.0, 0.5), end_p=0.1, dry=0.6, drybrush=0.6)
    for dx in (-1, 1):                      # roots
        for k_ in range(2):
            ex = TX + dx * rng.uniform(25, 55)
            p.stroke(R.bezier((TX + dx * 4, GROUND_Y - 14), (TX + dx * 12, GROUND_Y - 2), (ex, GROUND_Y + rng.uniform(1, 6))), Round(3.5), Oil((88, 58, 34)), speed=200, taper=(0.0, 0.6), end_p=0.1)

# ---------------------------------------------------------------- 6. the two birds
BODY = [(0.98, -0.93), (0.78, -1.03), (0.62, -1.18), (0.42, -1.17), (0.28, -1.02), (0.08, -0.88), (-0.35, -0.74),
        (-0.75, -0.57), (-1.05, -0.40), (-1.62, -0.14), (-1.72, -0.03), (-1.02, -0.19), (-0.55, -0.15),
        (-0.05, -0.08), (0.35, -0.24), (0.62, -0.54), (0.78, -0.83)]
WING = [(0.32, -0.84), (-0.2, -0.72), (-0.8, -0.47), (-1.18, -0.30), (-0.72, -0.30), (-0.12, -0.38), (0.26, -0.56)]
def bird(name, bx, s, facing, body_col, wing_col, line_col):
    T_ = lambda pts: np.array([(bx + facing * x * s, PERCH_Y - 2 + y * s) for x, y in pts])
    body = R.catmull(T_(BODY), 6, closed=True); wing = R.catmull(T_(WING), 6, closed=True)
    with p.passage(name, after=prev[0], gap=0.2, hands=4, travel=900, pause=0.01):
        for path in R.fill_region(R.poly_mask(W, H, body), 2.0, -0.25 * facing, rng, min_len=2, jitter=0.3):
            p.stroke(path, Filbert(2.4), Gouache(body_col, opacity=0.95), dur=0.05, taper=(0.1, 0.3), end_p=0.4)
        for path in R.fill_region(R.poly_mask(W, H, wing), 1.8, -0.35 * facing, rng, min_len=2, jitter=0.3):
            p.stroke(path, Filbert(2.0), Gouache(wing_col), dur=0.05, taper=(0.1, 0.4))
    with p.passage(name + "-line", after=name, gap=0.1, hands=1, travel=600, pause=0.1):
        p.stroke(body, Rigger(1.0), Gouache(line_col), speed=260, taper=(0.03, 0.08), end_p=0.5, dry=0.1)
        p.stroke(R.catmull(T_(WING[:5]), 8), Rigger(0.8), Gouache(line_col), speed=200, taper=(0.1, 0.4))
        p.stroke(T_([(0.98, -0.93), (0.80, -0.97), (0.78, -0.88)]), Rigger(1.1), GoldLeaf(), speed=80)
        e = T_([(0.62, -0.98)])[0]
        p.stroke([e, e + 0.4], Round(1.6), Gouache((20, 18, 24)), dur=0.15)
        p.stroke([e + [0.5, -0.6], e + [0.6, -0.6]], Round(0.6), Gouache((255, 255, 255)), dur=0.05)
        for lx in (0.08, -0.14):
            p.stroke(T_([(lx, -0.09), (lx + 0.03, 0.06)]), Rigger(0.8), Oil((120, 90, 50)), speed=60)
    prev[0] = name + "-line"
    return body
prev = ["perch"]
jiva = bird("jiva", X(.19), 31, 1, (238, 216, 186), (196, 160, 122), (255, 246, 232))
sakshi = bird("sakshi", X(.475), 31, -1, (205, 218, 242), (140, 160, 205), (245, 248, 255))

# ---------------------------------------------------------------- 7. highlights: stars, blossoms, fruit
with p.passage("stars", after="sakshi-line", gap=0.0, hands=8, travel=3000, pause=0.03):
    sky = []
    while len(sky) < 220:
        x, y = rng.uniform(X(.05), X(.95)), rng.uniform(Y(.06), Y(.8))
        if ((x - CROWN["cx"]) / (CROWN["rx"] + 30)) ** 2 + ((y - CROWN["cy"]) / (CROWN["ry"] + 30)) ** 2 < 1: continue
        if y > Y(.5) and abs(x - TX) < 20: continue
        sky.append((x, y))
    for i, (x, y) in enumerate(sky):
        r = rng.uniform(0.7, 1.3) if i % 9 else rng.uniform(1.6, 2.4)
        p.stroke([(x, y), (x + 0.3, y + 0.2)], Round(r), Gouache((248, 244, 232)), dur=0.04)
        if i % 6 == 0: p.twinkle(x, y, (210, 220, 255), 2.2 + r, 0, period=rng.uniform(2, 5), amp=0.7, strength=0.35)
with p.passage("blossoms", after="stars", gap=-3.0, hands=4, travel=2000, pause=0.03):
    for x, y in T[rng.choice(len(T), 70)]:
        x += rng.normal(5, 8); y += rng.normal(-5, 7)
        p.stroke([(x, y), (x + 0.4, y)], Round(rng.uniform(0.8, 1.6)), Gouache((250, 244, 222)), dur=0.04)
with p.passage("fruit", after="blossoms", gap=-1.0, hands=3, travel=1200, pause=0.1):
    for x, y in T[rng.choice(len(T), 9, replace=False)]:
        y += 9
        u = np.linspace(0, 2 * math.pi * 1.5, 24); rr = 3.2 * u / u[-1]
        p.stroke(np.c_[x + rr * np.cos(u), y + rr * np.sin(u)], Round(1.6), GoldLeaf(), dur=0.25)
        p.stroke([(x, y), (x + 0.2, y)], Mop(7), Light((255, 200, 120), intensity=0.06), dur=0.3)

# ---------------------------------------------------------------- 8. light: the witness
def halo(pts, col, dur, inten):
    c = pts.mean(0)
    path = [(c[0] + 26 * math.cos(a), c[1] + 14 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)]
    p.stroke(path, Mop(26), Light(col, intensity=inten), dur=dur, taper=(0.1, 0.1), end_p=1.0)
with p.passage("witness", after="fruit", gap=0.2, hands=1):
    halo(sakshi, (120, 160, 255), 2.6, 0.035)

# ---------------------------------------------------------------- 9. lettering (sign-painted)
def letter(text, xy, size, col, name, after, gap, font="scripts", brush=1.3, speed=230):
    """handwritten: single-line strokes in writing order, one hand, pen pressure in and out"""
    strokes = R.handwriting(text, xy[0], xy[1], size, font=font, rng=rng, jitter=0.15, slant=0.12)
    with p.passage(name, after=after, gap=gap, hands=1, travel=900, pause=0.03):
        for path in strokes:
            p.stroke(path, Rigger(brush), Gouache(col), speed=speed, taper=(0.08, 0.25), end_p=0.35, dry=0.15, wobble=0.15)
letter("Two birds. One tree.", (X(.63), Y(.615)), 46, (240, 228, 205), "line1", "witness", 0.2, brush=1.6)
letter("There was only ever one bird.", (X(.64), Y(.69)), 28, (222, 180, 104), "line2", "line1", 0.5, brush=1.1)
with p.passage("oneness", after="line2", gap=-0.6, hands=1):
    halo(jiva, (120, 160, 255), 2.6, 0.035)

end = p.ends["oneness"] + 3.5
spec = {"duration": end, "fps": 24, "light": (-2.5, -0.9), "elev": 0.5,
        "camera": ((1.0, 0.5, 0.5), (1.05, 0.5, 0.53))}
for row in p.log: print(row)
print("strokes", len(p.strokes), "duration", round(end, 1))
if __name__ == "__main__":
    out = sys.argv[1]
    prev_t = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    p.render(out, spec, previews=prev_t)
