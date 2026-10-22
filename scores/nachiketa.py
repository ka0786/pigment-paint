"""
Nachiketa at the door of Death (Katha Upanishad) — the v3 crisp-core test piece.

Painted sky (gouache), oil ground with impasto, luminous line drawing (gate, boy, lamp), three moons that
come and go (fade), Yama as a disc of light, the temptations on their own layer that dissolve, the flame in
the boy's heart, and type over it all. Rendered at 2x (2560x1440).

  python3 scores/nachiketa.py out.mp4              full render
  python3 scores/nachiketa.py bench/nk 10,30,60    preview stills
  SCALE=1 ... for a quick 720p draft
"""
import sys, os, math, time
import numpy as np
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from pigment import *
from pigment import rules as R
from pigment.figures import seated, standing, seated_dressed, paint_dressed

W, H, GY = 1280, 720, 470
LAMPX = 534
SCALE = int(os.environ.get("SCALE", "2"))
NIGHT = (13, 15, 34)
GOLD, WHITE, EMBER, MOON, VIOLET = (242, 198, 112), (246, 244, 236), (255, 168, 72), (214, 228, 255), (150, 120, 255)
DEV = "NotoSerifDevanagari.ttf"
C = lambda pts, n=8, closed=False: R.catmull(np.array(pts, float), n, closed=closed)
circle = lambda cx, cy, r, a0=0.0, a1=2 * math.pi, n=48: np.c_[cx + r * np.cos(np.linspace(a0, a1, n)), cy + r * np.sin(np.linspace(a0, a1, n))]

cv = Canvas(W, H, paper=NIGHT, seed=7, scale=SCALE)
p = Painter(cv, seed=7)
p.layer("mist")           # v3.2: a moving sheet of low mist that drifts the whole film
p.layer("dawn")           # v4: the dawn is painted over the night sky at the end
p.layer("dawnhills")      # the hills repainted at dawn, above the dawn sky: exact crests, the sun rises behind them
p.layer("lines")          # the drawing, above the paint
p.layer("threads")        # the threads of light from the heart, so they can dissolve without touching the drawing
p.layer("heart")          # a moving sheet: the flame the boy carries home
p.layer("maya")           # temptations: dissolve without touching anything else
p.layer("fg")             # v4: foreground grass, a moving sheet in front of everything (parallax + wind)
g = np.random.default_rng(3)

# ------------------------------------------------------------------ 1. the night is painted (0-5 s)
with p.passage("sky", start=0.0, hands=18, travel=9000):
    for y in np.arange(-30, GY + 10, 34):              # underpainting: a broad graded wash, no gaps
        k = min(1.0, max(0.0, y / GY))
        col = tuple(int(a + (b - a) * k ** 1.7) for a, b in zip((15, 17, 42), (58, 40, 84)))
        for x0 in (-100, 560):
            p.stroke([(x0, y), (x0 + 820, y + g.uniform(-4, 4))], Mop(48), Gouache(col, opacity=0.85, body=0.0), speed=3600, taper=(0.02, 0.02), end_p=1)
    for layer_ in range(2):
        for y in np.arange(-20, GY - 10, 20):
            for x0 in np.arange(-200, W, 330):
                yy = y + g.uniform(-9, 9) + layer_ * 10
                k = min(1.0, max(0.0, yy / GY))
                col = tuple(int(a + (b - a) * k ** 1.7 + g.uniform(-3, 3)) for a, b in zip((15, 17, 42), (58, 40, 84)))
                x = x0 + g.uniform(-80, 80); L = g.uniform(300, 480); a = g.normal(0, 0.03)
                p.stroke(R.bezier((x, yy), (x + L / 2, yy + g.uniform(-10, 10)), (x + L * math.cos(a), yy + L * math.sin(a)), 18),
                         Mop(g.uniform(20, 30)), Gouache(col, opacity=0.4, body=0.0), speed=2600, drybrush=0.0, taper=(0.15, 0.25), wobble=1.5)
# v4: two ridges of distant hills, in air-coloured paint (atmospheric depth), between sky and ground
def ridge(base, amp, seed, n=6):
    rg = np.random.default_rng(seed); xs = np.linspace(-40, W + 40, 400); y = np.zeros_like(xs)
    for k in range(1, n + 1):
        y += amp / k ** 1.2 * np.sin(xs / W * math.pi * (k + rg.uniform(0, 1.5)) + rg.uniform(0, 6.28))
    return xs, base - amp * 0.6 - y
RIDGES = ((GY + 2, 58, 21), (GY + 2, 30, 22))
NIGHT_HILLS, DAWN_HILLS = ((52, 40, 82), (36, 28, 56)), ((92, 62, 98), (60, 42, 70))
def paint_hills(cols, bottom=4, inset=0.0):
    for (base, amp, sd), col in zip(RIDGES, cols):
        xs, ys = ridge(base, amp, sd)
        for row in np.arange(ys.min() + 1.5, base + bottom, 3.0):     # horizontal strokes, row by row under the ridge line
            inside = ys < row - inset                                  # inset = brush radius: the band stays under the crest
            edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                x0, x1 = xs[a], xs[min(b, len(xs) - 1)]
                if x1 - x0 < 3: continue
                k = (row - ys.min()) / max(1, base - ys.min())
                c = tuple(int(v * (1.0 - 0.12 * k) + g.uniform(-1.5, 1.5)) for v in col)
                p.stroke([(x0 + 1, row), (x1 - 1, row + g.uniform(-0.6, 0.6))], Flat(2.6), Gouache(c, opacity=0.9, body=0.0),
                         speed=2400, taper=(0.0, 0.0))
        for i0 in range(0, len(xs) - 1, 40):                         # v4: one soft pass along the crest hides the row ends
            seg = np.c_[xs[i0:i0 + 42], ys[i0:i0 + 42] + 2.4]
            p.stroke(seg, Round(3.0), Gouache(col, opacity=0.95, body=0.0), speed=2400, taper=(0.0, 0.0))
with p.passage("hills", after="sky", gap=-1.2, hands=12, travel=9000):
    paint_hills(NIGHT_HILLS)
with p.passage("ground", after="hills", gap=-0.8, hands=14, travel=9000):
    for y in np.arange(GY - 2, H + 16, 8):
        for x0 in np.arange(-200, W, 300):
            yy = y + g.uniform(-3, 3); k = min(1.0, max(0.0, (yy - GY) / (H - GY)))
            col = tuple(int(a + (b - a) * k ** 0.8 + g.uniform(-3, 3)) for a, b in zip((52, 38, 46), (18, 15, 22)))
            x = x0 + g.uniform(-90, 90); L = g.uniform(260, 460)
            p.stroke(R.bezier((x, yy), (x + L / 2, yy + g.uniform(-2, 2)), (x + L, yy + g.uniform(-2, 2)), 16),
                     Flat(g.uniform(9, 14)), Oil(col, body=0.45, pickup=0.5), speed=1500, drybrush=0.1, taper=(0.1, 0.3))
    for _ in range(9):            # warm lamp-light catching a few ridges near the lamp
        x = g.normal(LAMPX, 70); y = GY + abs(g.normal(0, 14)) + 5
        p.stroke(R.bezier((x, y), (x + 25, y + g.uniform(-1, 1)), (x + g.uniform(40, 90), y + g.uniform(-1, 1)), 10),
                 Round(1.2), Oil((74, 54, 48), body=0.9), speed=500, taper=(0.3, 0.5))
with p.passage("stars", start=2.2, hands=4, travel=6000):
    for i in range(190):
        x, y = g.uniform(8, W - 8), g.uniform(8, GY - 40) ** 1.0
        r = g.uniform(0.45, 0.9) if i % 7 else g.uniform(1.1, 1.6)
        p.stroke([(x, y), (x + 0.3, y)], Round(r), Luminous((236, 240, 255), glow=0.12 if r > 1 else 0.04), dur=0.02)
        if i % 5 == 0: p.twinkle(x, y, (200, 215, 255), 2 + r, 4.0, period=g.uniform(2, 5), amp=0.8, strength=0.3)
p.air(46, (255, 214, 160), t0=3, t1=200, region=(0, 60, W, GY), vel=(0, -2.5), spread=3, size=0.7, strength=0.35, seed=4)

# ------------------------------------------------------------------ 2. the door of Death (5-12 s)
GX = 910
gate = [
    [(800, GY), (800, 232)], [(1020, GY), (1020, 232)],                          # pillars
    [(812, GY), (812, 244)], [(1008, GY), (1008, 244)],                          # inner lines of the pillars
    [(778, 232), (1042, 232)], [(784, 216), (1036, 216)], [(778, 232), (784, 216)], [(1042, 232), (1036, 216)],
    C([(838, GY), (838, 330), (870, 286), (GX, 262)]), C([(982, GY), (982, 330), (950, 286), (GX, 262)]),   # pointed arch
    C([(784, 216), (850, 196), (GX, 160), (970, 196), (1036, 216)]),              # roof
    C([(GX - 16, 168), (GX - 14, 150), (GX, 138), (GX + 14, 150), (GX + 16, 168)]), [(GX, 138), (GX, 118)],   # finial
    [(770, GY + 8), (1050, GY + 8)], [(756, GY + 18), (1064, GY + 18)],           # steps
]
with p.passage("gate", start=5.0, hands=2, layer="lines"):
    for s in gate:
        p.stroke(s, Rigger(1.1), Luminous(GOLD, glow=0.07), speed=170, taper=(0.02, 0.1), end_p=0.5, wobble=0.12)
    for y in (300, 360, 420):                                                     # carved bands on the pillars
        for x in (800, 1008):
            p.stroke([(x + 2, y), (x + 10, y)], Rigger(0.7), Luminous(GOLD, glow=0.04), speed=60)

# ------------------------------------------------------------------ 3. the boy and his lamp (11-17 s)
BX = 430
boy = [
    circle(BX + 4, 376, 13, -2.6, 3.9, 40),                                        # head
    C([(BX - 2, 366), (BX - 8, 360), (BX - 4, 356)], 6),                           # tuft of hair
    C([(BX - 4, 390), (BX - 10, 404), (BX - 16, 430), (BX - 18, 452), (BX - 12, 467)]),   # back
    C([(BX + 10, 390), (BX + 18, 408), (BX + 20, 430)]),                            # chest
    C([(BX + 2, 398), (BX + 14, 428), (BX + 30, 446), (BX + 46, 452)]),             # arm to the knee
    C([(BX - 12, 467), (BX + 14, 470), (BX + 44, 466), (BX + 58, 458), (BX + 62, 466), (BX + 50, 471)]),  # crossed legs
    C([(BX + 46, 452), (BX + 52, 450), (BX + 56, 453)], 6),                         # hand
]
# v3.4: he walks in (a painted walk cycle) and fades as his seated form is painted in place
BOY_PAL = dict(shadow=(9, 8, 14), body=(26, 20, 26), lit=(200, 128, 78), rim=(255, 190, 120))
p.walker(lambda st, ar, f, kn=(0, 0): standing(55, 194, 0.7, facing=f, step=st, arm=ar, knee=kn), [(120, GY + 2), (280, GY), (BX + 6, GY)],
         5.2, 6.5, poses=12, cycle=1.15, palette=BOY_PAL, light=(1.0, 0.15), box=(110, 200), seed=4, bob=1.4, fade=0.7)
# v3.2: the boy is modelled, not outlined: body tone, glazes turning toward the lamp, a fine rim of light
# v4: dressed: a profile face, a dhoti over the crossed legs, a shawl over the shoulder
BOY_END = paint_dressed(p, seated_dressed(BX, GY, s=1.0), 11.5, light=(1.0, 0.15), layer="lines", speed=700, hands=18, seed=4)
print("boy painted by", round(BOY_END, 2))
LX, LY = BX + 104, GY - 4
with p.passage("lamp", start=BOY_END + 0.3, layer="lines"):
    p.stroke(C([(LX - 14, LY - 7), (LX - 9, LY + 2), (LX + 9, LY + 2), (LX + 14, LY - 7)]), Rigger(1.0), Luminous(GOLD, glow=0.08), speed=60)
    p.stroke([(LX - 15, LY - 7), (LX + 15, LY - 7)], Rigger(0.8), Luminous(GOLD, glow=0.05), speed=60)
    p.stroke(C([(LX, LY - 9), (LX - 4, LY - 16), (LX, LY - 27), (LX + 4, LY - 16), (LX, LY - 9)], 8), Rigger(0.9),
             Luminous(EMBER, glow=0.5), speed=40)
    p.stroke(circle(LX, LY - 16, 22), Mop(18), Light(EMBER, intensity=0.06), dur=1.0)
p.twinkle(LX, LY - 17, EMBER, 5, 17.0, period=0.9, amp=0.5, strength=0.6)

# ------------------------------------------------------------------ 4. three nights: a moon comes, and goes (18-30 s)
for k, (mx, my) in enumerate(((240, 120), (560, 86), (1150, 110))):
    t0 = 18.0 + k * 4.0
    with p.passage(f"moon{k}", start=t0, layer="lines"):
        p.stroke(circle(mx, my, 20, -1.9, 1.9, 40), Rigger(1.2), Luminous(MOON, glow=0.25), speed=60, taper=(0.3, 0.3), end_p=0.1)
        p.stroke(C([(mx + 7, my - 18), (mx - 3, my), (mx + 7, my + 18)], 10), Rigger(0.9), Luminous(MOON, glow=0.12), speed=60, taper=(0.3, 0.3), end_p=0.1)
        p.stroke(circle(mx, my, 34), Mop(26), Light(MOON, intensity=0.02), dur=1.0)
    p.fade(t0 + 3.3, 0.7, passage=f"moon{k}", layer="lines")
with p.passage("tally", start=21.0, layer="lines"):
    for k in range(3):
        x = BX - 70 + k * 9
        p.stroke([(x, GY + 26), (x + 2, GY + 40)], Rigger(0.8), Luminous(GOLD, glow=0.04), at=21.0 + k * 4.0, dur=0.3)

# ------------------------------------------------------------------ 5. Death comes home: the door fills with light, the disc (30-37 s)
with p.passage("doorlight", start=30.0, hands=3):
    for y in np.arange(GY - 6, 268, -10):
        hw = 70 if y > 330 else 70 * max(0.05, (y - 262) / 68) ** 0.6
        p.stroke([(GX - hw, y), (GX + hw, y)], Mop(10), Light(VIOLET, intensity=0.022), dur=0.18)
DX, DY = GX, 372
with p.passage("disc", start=31.5, layer="lines"):
    p.stroke(circle(DX, DY, 34, -math.pi / 2, 1.5 * math.pi, 80), Rigger(1.2), Luminous(WHITE, glow=0.3), dur=1.4, taper=(0, 0), end_p=1)
    for i in range(60):
        a = i / 60 * 2 * math.pi; r0 = 40; r1 = 48 + (8 if i % 2 else 0) + (7 if i % 6 == 0 else 0)
        p.stroke([(DX + r0 * math.cos(a), DY + r0 * math.sin(a)), (DX + r1 * math.cos(a), DY + r1 * math.sin(a))],
                 Rigger(0.7), Luminous(GOLD, glow=0.06), at=32.8 + i * 0.03, dur=0.2, taper=(0, 0.6), end_p=0.2)
    p.stroke(circle(DX, DY, 16), Mop(30), Light((255, 236, 205), intensity=0.03), at=32.5, dur=1.2)

# ------------------------------------------------------------------ 6. the temptations, on their own sheet (37-46 s)
def icon(kind, x, y, s):
    S = lambda pts, n=6, closed=False: R.catmull(np.array(pts, float) * s + (x, y), n, closed=closed)
    L = lambda pts: np.array(pts, float) * s + (x, y)
    return {
        "coins": [circle(x, y + s * .5, s * .6, n=40), circle(x - s * .5, y - s * .1, s * .6, n=40), circle(x + s * .4, y - s * .5, s * .6, n=40)],
        "crown": [L([(-1, .5), (-1, -.5), (-.5, 0), (0, -.8), (.5, 0), (1, -.5), (1, .5), (-1, .5)]), L([(-1, .25), (1, .25)])],
        "palace": [L([(-1.3, .8), (-1.3, -.1), (1.3, -.1), (1.3, .8)]), S([(-.6, -.1), (-.55, -.6), (0, -1.0), (.55, -.6), (.6, -.1)]),
                   L([(0, -1.0), (0, -1.35)]), S([(-1.3, -.1), (-1.15, -.45), (-1.0, -.1)]), S([(1.0, -.1), (1.15, -.45), (1.3, -.1)]),
                   S([(-.25, .8), (-.25, .35), (0, .2), (.25, .35), (.25, .8)])],
        "wheel": [circle(x, y, s, n=56), circle(x, y, s * .2, n=24)] + [L([(.2 * math.cos(a), .2 * math.sin(a)), (math.cos(a), math.sin(a))]) for a in np.linspace(0, 2 * math.pi, 9)[:-1]],
        "elephant": [S([(-1, .8), (-1, -.1), (-.6, -.6), (.3, -.65), (.8, -.35), (1.0, .1), (1.05, .6), (.95, .9)]), S([(-.6, .8), (-.6, .25)]),
                     S([(.3, .8), (.3, .25)]), S([(.62, -.2), (.7, .0)])],
    }[kind]
with p.passage("maya", start=37.5, hands=5, layer="maya"):
    for kind, x, y, s in (("coins", 690, 300, 18), ("crown", 1130, 280, 22), ("palace", 680, 410, 26), ("wheel", 1140, 410, 24), ("elephant", 600, 190, 26)):
        for st in icon(kind, x, y, s):
            p.stroke(st, Rigger(1.0), Luminous(GOLD, glow=0.18), speed=200, taper=(0.05, 0.15), end_p=0.5)
        p.stroke(circle(x, y, s * 0.6), Mop(s * 1.5), Light(GOLD, intensity=0.02), dur=0.8)
p.opacity("maya", 45.5, 2.5, 0.0)
p.sway("maya", amp=(4, 7), period=6.0, rot=0.015, t0=37.5)                 # the offers float, alive
p.move("maya", 44.6, 3.6, dx=70, dy=-36, scale=0.82, pivot=(900, 320))     # refused: they drift back toward Death and shrink

# v3.2: low mist on its own moving sheet, drifting slowly left behind the figures
with p.passage("mist", start=4.0, hands=6, layer="mist"):
    for k in range(16):
        y = GY - 70 + g.uniform(0, 78); L = g.uniform(260, 520); x = g.uniform(60, W - 30 - L)   # never touches the right edge, so drifting reveals none
        p.stroke(R.bezier((x, y), (x + L / 2, y + g.uniform(-6, 6)), (x + L, y + g.uniform(-4, 4)), 16),
                 Mop(g.uniform(14, 26)), Gouache((92, 74, 124), opacity=0.10, body=0.0), speed=900, taper=(0.3, 0.3), wobble=1.0)
# v4: mist is static again: a moving sheet composites above the drawing, and it veiled the boy

# v3.3: flocks, redrawn every frame so the wings really beat
p.flock([(-40, 150), (300, 112), (700, 128), (1340, 90)], 6.0, 16.0, n=4, size=7, strength=0.45, spread=30, seed=11)   # dusk, faint and far
p.flock([(GX - 10, DY - 20), (1000, 250), (1150, 150), (1360, 60)], 49.0, 9.0, n=3, size=8, strength=0.9, seed=12)     # out of Death's door
p.flock([(BX + 10, GY - 80), (560, 230), (820, 120), (1340, -20)], 61.5, 7.5, n=7, size=9, strength=1.1, lag=0.25, seed=13)  # "arise, awake"

# ------------------------------------------------------------------ v4: the fuller frame and real light
# foreground grass + reeds, dark against the ground, on a moving sheet that sways in the wind and drifts for parallax
with p.passage("fg", start=8.5, hands=10, layer="fg", travel=4000):
    for _ in range(330):
        side = g.random()
        x = g.uniform(-30, 300) if side < 0.5 else g.uniform(1000, W + 30)
        far = x > 300 and x < 1000
        h = g.uniform(14, 40) if far else g.uniform(40, 150) * (1.0 if (x < 140 or x > 1140) else 0.7)
        y0 = H + 6; lean = g.normal(0.25, 0.25) * h
        p.stroke(R.bezier((x, y0), (x + lean * 0.3, y0 - h * 0.6), (x + lean, y0 - h), 10), Rigger(g.uniform(0.9, 1.8)),
                 Gouache((int(30 + g.uniform(0, 14)), int(25 + g.uniform(0, 10)), int(44 + g.uniform(0, 14))), opacity=0.95, body=0.05),
                 speed=900, taper=(0.0, 0.9), wobble=0.4)
    for _ in range(26):                       # a few seed heads catching the sky
        x = g.uniform(-10, 260) if g.random() < 0.5 else g.uniform(1030, W + 10); h = g.uniform(70, 125); y = H + 6 - h
        p.stroke(C([(x - 1, y + 4), (x, y - 3), (x + 1.5, y - 9)], 6), Rigger(1.8), Gouache((78, 64, 96), opacity=0.85, body=0.1), speed=200, taper=(0.3, 0.6))
p.move("fg", 0.0, 0.05, scale=1.025, pivot=(W / 2, H))
p.move("fg", 0.1, 67.0, scale=1.075, dx=-18)
p.sway("fg", amp=(2.5, 0.6), period=7.5, rot=0.003, t0=9.0)

# stones and a still pool before the door: it mirrors the gate, the disc and the threads of light
with p.passage("stones", start=9.0, hands=3):
    for sx, sy, sr in ((700, 540, 9), (735, 548, 6), (1100, 552, 11), (1135, 545, 6), (618, 512, 5)):
        p.stroke(circle(sx, sy, sr * 0.5, n=20), Round(sr * 0.75), Oil((26, 20, 26), body=0.8), speed=200)
        p.stroke(circle(sx, sy - sr * 0.3, sr * 0.5, -2.8, -0.4, 10), Round(1.0), Oil((80, 66, 92), body=0.6), speed=120)
p.pool(GX, GY + 64, 165, 30, axis=GY + 18, strength=0.62, tint=(150, 150, 205), ripple=1.4, t0=9.5, fade=3.0)

# the lamp, Death's disc and the flame are real lights: they warm the paint, rake the impasto, cast shadows
p.light(LX, LY - 16, EMBER, intensity=0.9, radius=70, t0=BOY_END + 0.6, fade=1.2, flicker=0.3, casters=["lines"], ground=GY + 2, pool=0.10)
p.light(DX, DY, (196, 180, 255), intensity=0.7, radius=120, t0=32.0, t1=64.0, fade=2.0, casters=["lines"], ground=GY + 18, pool=0.06, shadow=0.5)

# v4 story: the three boons are three lamps lit on Death's steps, one by one, as he offers them
for k, bx in enumerate((GX - 70, GX, GX + 70)):
    t0 = 32.6 + k * 1.3; by = GY + 4
    with p.passage(f"boon{k}", start=t0, layer="lines"):
        p.stroke(C([(bx - 9, by - 5), (bx - 6, by + 1), (bx + 6, by + 1), (bx + 9, by - 5)]), Rigger(0.9), Luminous(GOLD, glow=0.08), speed=50)
        p.stroke(C([(bx, by - 6), (bx - 3, by - 11), (bx, by - 19), (bx + 3, by - 11), (bx, by - 6)], 8), Rigger(0.8), Luminous(EMBER, glow=0.5), speed=30)
        p.stroke(circle(bx, by - 12, 12), Mop(14), Light(EMBER, intensity=0.05), dur=0.8)
    p.twinkle(bx, by - 13, EMBER, 4, t0 + 0.5, period=0.7 + 0.13 * k, amp=0.5, strength=0.5)
    p.light(bx, by - 12, EMBER, intensity=0.45, radius=34, t0=t0 + 0.4, fade=0.8, flicker=0.3, ground=GY + 18, pool=0.08)

# v4 story: dawn. The night sky is repainted, row by row, warm at the horizon where the sun will rise
SUNX = 170
xs_r, ys_r = ridge(GY + 2, 58, 21)
with p.passage("dawn", start=60.2, hands=22, layer="dawn", travel=12000):
    for row in np.arange(-24, GY + 2, 9.0):
        if row > GY - 12: continue                               # keep the big brush off the ground
        sky = ys_r > row - 12                                    # reach past the ridge: the dawn hills above cover the overlap
        edges = np.flatnonzero(np.diff(np.r_[0, sky.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            x0, x1 = xs_r[a], xs_r[min(b, len(xs_r) - 1)]
            for xa in np.arange(x0 - g.uniform(0, 260), x1, 260):     # staggered per row, overlapping: no seams
                xa = max(xa, x0); xb = min(x1, xa + 380)
                if xb - xa < 4: continue
                k = max(0.0, min(1.0, row / GY)); xm = (xa + xb) / 2
                near = math.exp(-((xm - SUNX) / 520) ** 2)          # warmer toward the sun
                top, mid, low = np.array((34, 36, 78)), np.array((122, 84, 124)), np.array((246, 170, 112))
                c = top + (mid - top) * min(1, k / 0.6) if k < 0.6 else mid + (low - mid) * ((k - 0.6) / 0.4) * (0.55 + 0.45 * near)
                c = tuple(int(v + g.uniform(-3, 3)) for v in c)
                p.stroke(R.bezier((xa, row), ((xa + xb) / 2, row + g.uniform(-3, 3)), (xb, row + g.uniform(-2, 2)), 14), Mop(11),
                         Gouache(c, opacity=0.78, body=0.0), speed=2600, taper=(0.04, 0.04), wobble=1.0)
    SUNY = float(np.interp(SUNX, xs_r, ys_r)) - 4                   # the sun's rim, just clearing the far hills
    p.stroke(circle(SUNX, SUNY, 7, math.pi, 2 * math.pi, 20), Round(5), Luminous((255, 214, 150), glow=0.5), at=64.0, dur=1.5)
    p.stroke(circle(SUNX, SUNY, 10), Mop(16), Light((255, 190, 120), intensity=0.03), at=64.6, dur=2.0)
with p.passage("dawnhills", start=61.0, hands=16, layer="dawnhills", travel=12000):
    paint_hills(DAWN_HILLS, bottom=-2, inset=2.6)                               # stop above the ground line: the ground stays as painted
p.light(SUNX, GY - 20, (255, 190, 130), intensity=0.6, radius=260, t0=64.0, fade=3.5, ground=GY + 2, pool=0.08)

# v4 story: he rises and walks home, toward the sunrise, carrying the flame
p.fade(62.6, 0.9, rect=(BX - 42, GY - 122, BX + 82, GY + 6), layer="lines")
HOME, HT0, HDUR, HCYC, HBOB = [(BX + 6, GY), (330, GY + 1), (190, GY + 2)], 62.9, 8.6, 1.2, 1.4
p.walker(lambda st, ar, f, kn=(0, 0): standing(55, 194, 0.7, facing=f, step=st, arm=ar, knee=kn), HOME,
         HT0, HDUR, poses=12, cycle=HCYC, palette=dict(shadow=(9, 8, 14), body=(26, 20, 26), lit=(230, 150, 90), rim=(255, 200, 140)),
         light=(-1.0, 0.15), box=(110, 200), seed=5, bob=HBOB, fade=0.8)

# ------------------------------------------------------------------ 7. what does not die: a flame in the boy (47-56 s)
HX, HY = BX + 6, 418
with p.passage("atman", start=47.5, layer="lines"):
    p.stroke(C([(HX, HY + 8), (HX - 5, HY), (HX, HY - 13), (HX + 5, HY), (HX, HY + 8)], 8), Rigger(0.9), Luminous((255, 236, 190), glow=0.6), dur=1.2)
    p.stroke(circle(HX, HY, 26), Mop(26), Light((255, 214, 150), intensity=0.06), at=48.5, dur=1.6)
with p.passage("threads", start=50.0, layer="threads"):
    for i in range(14):                 # threads of light rising from the heart to the disc
        a = -math.pi / 2 + (i - 6.5) * 0.11
        mid = (HX + (DX - HX) * 0.5 + 90 * math.sin(i * 1.7), HY - 120 - 14 * (i - 6.5) ** 1.0 * 1.6)
        end = (DX - 34 * math.cos((i - 6.5) * 0.2), DY + 34 * math.sin((i - 6.5) * 0.2))
        p.stroke(R.bezier((HX + 4, HY - 6), mid, end), Rigger(0.6),
                 Luminous((255, 230, 180), glow=0.05, opacity=0.6), at=50.0 + i * 0.12, dur=2.4, taper=(0.1, 0.4), end_p=0.2)
p.fade(62.4, 1.2, layer="threads")                                   # as he rises, the threads let go of the old place
p.twinkle(HX, HY - 2, (255, 230, 170), 6, 49.0, period=2.4, amp=0.4, strength=0.5, t1=62.4, fade=0.8)
# ... and the flame goes with him: a moving sheet that follows the walker frame by frame, at the height of his heart
HUP = 66                                                              # standing figure (s=0.7): the heart, above the feet
with p.passage("heart", start=HT0, layer="heart"):
    hx, hy = HOME[0][0], HOME[0][1] - HUP
    p.stroke(C([(hx, hy + 6), (hx - 3.5, hy), (hx, hy - 9), (hx + 3.5, hy), (hx, hy + 6)], 8), Rigger(0.8),
             Luminous((255, 236, 190), glow=0.6), at=HT0 + 0.3, dur=0.6)
    p.stroke(circle(hx, hy, 6), Mop(16), Light((255, 214, 150), intensity=0.05), at=HT0 + 0.5, dur=0.8)
Pw = R.catmull(np.array(HOME, float), 24); dw = np.r_[0, np.cumsum(np.hypot(*np.diff(Pw, axis=0).T))]
for fr in range(1, int(HDUR * 24) + 1):                               # the same arc-length walk and body bob as p.walker
    tt = HT0 + fr / 24; u = min(1.0, fr / 24 / HDUR); s_ = u * dw[-1]
    xw = np.interp(s_, dw, Pw[:, 0]); yw = np.interp(s_, dw, Pw[:, 1])
    yw -= HBOB * abs(math.sin(((tt - HT0) / HCYC % 1.0) * 2 * math.pi))
    p.move("heart", tt - 1 / 24, 1 / 24, dx=xw - HOME[0][0], dy=yw - HOME[0][1])
p.opacity("heart", HT0 + HDUR - 0.8, 0.8, 0.0)                        # fades with the walker
p.light(HX, HY, (255, 214, 150), intensity=0.5, radius=55, t0=48.5, t1=62.4, fade=1.0, flicker=0.08)

# ------------------------------------------------------------------ type
def title(dev, latin, eng, x, y, t0, t1):
    p.text(dev, x, y - 42, t0, t1, size=34, font=DEV, color=GOLD, glow=0.45, fade=1.0, shade=0.6)
    p.text(latin, x, y, t0 + 0.3, t1, size=24, font="Cormorant.ttf", color=(245, 238, 222), tracking=7, glow=0.2, fade=1.0, shade=0.6)
    if eng: p.text(eng, x, y + 30, t0 + 0.6, t1, size=16, font="Cormorant.ttf", color=(200, 210, 235), tracking=4, fade=1.0, shade=0.6)
def line(txt, t0, t1, y=650, size=27):
    p.text(txt, W / 2, y, t0, t1, size=size, font="EBGaramond-Italic.ttf", color=(238, 232, 220), per_word=0.16, fade=0.5, fade_out=0.6)

title("नचिकेता", "NACHIKETA", "KATHA UPANISHAD", 330, 150, 13.0, 19.5)
line("His father, in anger, gave him to Death.", 6.5, 11.5)
line("So the boy went, and waited at Death's door.", 12.0, 17.5)
line("One night.", 18.3, 21.6); line("Two nights.", 22.3, 25.6); line("Three nights, without food or water.", 26.3, 29.8)
title("यम", "YAMA", "DEATH HIMSELF", 330, 150, 31.0, 36.6)
line("Death, ashamed to have kept a guest waiting, offered him three wishes.", 31.2, 36.8, size=25)
line("Ask for gold, for elephants, for kingdoms. Live as long as you like.", 37.8, 43.6, size=25)
line("\u201cKeep them,\u201d said the boy. \u201cTell me what does not die.\u201d", 44.2, 49.0, size=25)
p.text("न जायते म्रियते वा विपश्चित्", 330, 118, 50.0, 57.5, size=32, font=DEV, color=GOLD, glow=0.45, fade=1.2, shade=0.6)
line("The Self is not born. It does not die.", 50.6, 57.5)
p.text("उत्तिष्ठत जाग्रत", 330, 118, 58.5, 66.0, size=34, font=DEV, color=GOLD, glow=0.5, fade=1.2, shade=0.6)
line("And the boy walked home into the dawn.", 66.4, 71.6)
p.text("ARISE. AWAKE.", 330, 160, 59.2, 66.0, size=24, font="Cormorant.ttf", color=(245, 238, 222), tracking=8, glow=0.2, fade=1.2, shade=0.6)

spec = dict(duration=72.0, fps=24, light=(-2.4, -1.5), elev=0.55, glow_cap=6.0, camera=((1.0, 0.5, 0.5), (1.075, 0.56, 0.56)), encode=os.environ.get("ENC", "delivery"))
for r in p.log: print(r)
print("strokes", len(p.strokes), "scale", SCALE)
out = sys.argv[1]
prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
t = time.time()
p.render(out, spec, previews=prev)
print("render", round(time.time() - t, 1), "s")
