"""
Tara and the Little Light — a short bedtime story for the kids universe.

A tiny firefly with the smallest light in the forest guides a lost rabbit home on a night when clouds hide
the moon. Painted sky and ground, a luminous growing tree, a moon the clouds drift over (moving sheet), the
rabbit and Tara on their own moving sheets, a glowing trail laid behind them, fireflies, and type.

  python3 scores/tara_firefly.py out.mp4            full render
  python3 scores/tara_firefly.py bench/tara 12,30   preview stills
  SCALE=1 ... for a quick 720p draft
"""
import sys, os, math, time
import numpy as np
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from pigment import *
from pigment import rules as R
from pigment.trees import LineTree

W, H, GY = 1280, 720, 560
SCALE = int(os.environ.get("SCALE", "2"))
GOLD, MOON, WARM, FIRE = (246, 204, 120), (220, 232, 255), (255, 186, 110), (255, 236, 150)
C = lambda pts, n=8, closed=False: R.catmull(np.array(pts, float), n, closed=closed)
circle = lambda cx, cy, r, a0=0.0, a1=2 * math.pi, n=48: np.c_[cx + r * np.cos(np.linspace(a0, a1, n)), cy + r * np.sin(np.linspace(a0, a1, n))]

cv = Canvas(W, H, paper=(14, 20, 46), seed=9, scale=SCALE)
p = Painter(cv, seed=9)
p.layer("lines")          # moon, burrow, trail
p.layer("clouds")         # drift over the moon, then melt away
p.layer("rabbit")         # follows Tara home
p.layer("tara")           # the firefly
g = np.random.default_rng(5)

# ------------------------------------------------------------------ 1. a blue night is painted (0-5 s)
SKY0, SKY1 = (16, 24, 58), (44, 52, 104)
with p.passage("sky", start=0.0, hands=18, travel=9000):
    for y in np.arange(-30, GY + 10, 34):
        k = min(1.0, max(0.0, y / GY))
        col = tuple(int(a + (b - a) * k ** 1.5) for a, b in zip(SKY0, SKY1))
        for x0 in (-100, 560):
            p.stroke([(x0, y), (x0 + 820, y + g.uniform(-4, 4))], Mop(48), Gouache(col, opacity=0.85, body=0.0), speed=3600, taper=(0.02, 0.02), end_p=1)
    for y in np.arange(-20, GY - 10, 22):
        for x0 in np.arange(-200, W, 330):
            yy = y + g.uniform(-9, 9); k = min(1.0, max(0.0, yy / GY))
            col = tuple(int(a + (b - a) * k ** 1.5 + g.uniform(-4, 4)) for a, b in zip(SKY0, SKY1))
            x = x0 + g.uniform(-80, 80); L = g.uniform(300, 480)
            p.stroke(R.bezier((x, yy), (x + L / 2, yy + g.uniform(-10, 10)), (x + L, yy + g.uniform(-8, 8)), 18),
                     Mop(g.uniform(20, 30)), Gouache(col, opacity=0.4, body=0.0), speed=2600, taper=(0.15, 0.25), wobble=1.5)
with p.passage("ground", after="sky", gap=-0.6, hands=14, travel=9000):
    for y in np.arange(GY - 2, H + 16, 8):
        for x0 in np.arange(-200, W, 300):
            yy = y + g.uniform(-3, 3); k = min(1.0, max(0.0, (yy - GY) / (H - GY)))
            col = tuple(int(a + (b - a) * k ** 0.8 + g.uniform(-3, 3)) for a, b in zip((30, 56, 52), (12, 22, 24)))
            x = x0 + g.uniform(-90, 90); L = g.uniform(260, 460)
            p.stroke(R.bezier((x, yy), (x + L / 2, yy + g.uniform(-2, 2)), (x + L, yy + g.uniform(-2, 2)), 16),
                     Flat(g.uniform(9, 14)), Oil(col, body=0.4, pickup=0.5), speed=1500, drybrush=0.1, taper=(0.1, 0.3))
    for _ in range(70):           # tufts of grass
        x = g.uniform(10, W - 10); y = GY + g.uniform(-2, 30)
        for k in range(3):
            a = -math.pi / 2 + (k - 1) * 0.35 + g.normal(0, 0.1); L = g.uniform(8, 16)
            p.stroke([(x, y), (x + math.cos(a) * L * 0.5 + 2, y + math.sin(a) * L * 0.6), (x + math.cos(a) * L, y + math.sin(a) * L)],
                     Rigger(0.8), Oil((60, 104, 84), body=0.3), speed=200, taper=(0.05, 0.6))
with p.passage("stars", start=2.0, hands=4, travel=6000):
    for i in range(150):
        x, y = g.uniform(8, W - 8), g.uniform(8, GY - 120)
        r = g.uniform(0.5, 0.9) if i % 6 else g.uniform(1.1, 1.6)
        p.stroke([(x, y), (x + 0.3, y)], Round(r), Luminous((236, 240, 255), glow=0.12 if r > 1 else 0.04), dur=0.02)
        if i % 5 == 0: p.twinkle(x, y, (200, 215, 255), 2 + r, 4.0, period=g.uniform(2, 5), amp=0.8, strength=0.3)

# ------------------------------------------------------------------ 2. the moon (4-6 s) and the tree (5-13 s)
MX, MY = 1060, 120
with p.passage("moon", start=4.0, layer="lines"):
    p.stroke(circle(MX, MY, 34, -math.pi / 2, 1.5 * math.pi, 80), Rigger(1.3), Luminous(MOON, glow=0.3), dur=1.4, taper=(0, 0), end_p=1)
    p.stroke(circle(MX, MY, 8), Mop(32), Light(MOON, intensity=0.05), at=5.0, dur=1.2)      # small loop, big brush: a filled glow
    p.stroke(circle(MX, MY, 22), Mop(60), Light(MOON, intensity=0.01), at=5.4, dur=1.2)

T = LineTree(base=(300, GY), crown=(300, 300, 250, 170), seed=4, perch=(392, 150, 470))
with p.passage("tree", start=5.0):
    TREE_END, LEAF_END = T.paint(LineTree.painter_put(p), 5.5, speed=110, twinkle=p.twinkle, n_leaves=420, back_leaves=160, blossoms=30)

# ------------------------------------------------------------------ 3. Tara, on a branch (13 s)
TX, TY = 420, 360
with p.passage("tara", start=13.0, layer="tara"):
    p.stroke(C([(TX - 5, TY), (TX, TY - 3), (TX + 6, TY)], 6), Rigger(1.4), Luminous((255, 246, 220), glow=0.2), dur=0.4)   # body
    for s_ in (-1, 1):                                                                                                     # wings
        p.stroke(C([(TX, TY - 2), (TX + 4 * s_, TY - 9), (TX + 9 * s_, TY - 6)], 6), Rigger(0.7), Luminous(MOON, glow=0.05, opacity=0.8), dur=0.35)
    p.stroke(circle(TX + 6, TY + 1, 3), Mop(5), Light(FIRE, intensity=0.18), dur=0.6)                                       # the little light
p.twinkle(TX + 6, TY + 1, FIRE, 3, 13.6, period=1.6, amp=0.6, strength=0.45)
p.sway("tara", amp=(3, 5), period=2.2, rot=0.05, t0=13.5)

# ------------------------------------------------------------------ 4. clouds drift over the moon (17-20 s)
with p.passage("clouds", start=15.5, hands=6, layer="clouds"):
    for k in range(14):           # kept inside the canvas: a sheet carries any clipped edge with it when it moves
        cy = MY + g.uniform(-38, 38); L = g.uniform(70, 160) * (1 - abs(cy - MY) / 70); cx = 1170 + g.uniform(-45, 45)   # puffy: longer in the middle
        p.stroke(R.bezier((cx - L / 2, cy), (cx, cy + g.uniform(-14, 6)), (cx + L / 2, cy + g.uniform(-6, 6)), 16),
                 Mop(g.uniform(20, 32)), Gouache((56, 62, 98), opacity=0.9, body=0.0), speed=700, taper=(0.45, 0.45), end_p=0.1, wobble=1.2)
p.move("clouds", 16.5, 3.5, dx=-115)
p.opacity("clouds", 42.0, 3.0, 0.0)                    # later the clouds melt and the moon comes back

# ------------------------------------------------------------------ 5. a little lost rabbit (21-24 s)
RX = 760
rabbit = [
    C([(RX - 26, GY), (RX - 32, GY - 16), (RX - 22, GY - 32), (RX - 4, GY - 36), (RX + 12, GY - 28), (RX + 16, GY - 12), (RX + 10, GY)]),  # body
    circle(RX + 18, GY - 40, 11, n=40),                                                                                  # head
    C([(RX + 14, GY - 50), (RX + 8, GY - 70), (RX + 12, GY - 82), (RX + 18, GY - 66), (RX + 18, GY - 51)]),             # ear
    C([(RX + 22, GY - 50), (RX + 24, GY - 72), (RX + 30, GY - 80), (RX + 31, GY - 64), (RX + 26, GY - 49)]),            # ear
    circle(RX - 30, GY - 14, 5, n=24),                                                                                   # tail
    [(RX + 23, GY - 42), (RX + 24, GY - 41)],                                                                            # eye
]
with p.passage("rabbit", start=21.0, hands=2, layer="rabbit"):
    for s in rabbit:
        p.stroke(s, Rigger(1.1), Luminous((240, 232, 220), glow=0.06), speed=110, taper=(0.05, 0.15), end_p=0.5, wobble=0.12)
    p.stroke([(RX + 30, GY - 32), (RX + 32, GY - 26)], Rigger(0.7), Luminous((190, 214, 255), glow=0.15), at=24.0, dur=0.4)  # a tear
p.sway("rabbit", amp=(0, 1.2), period=3.0, t0=22.0)        # breathing

# ------------------------------------------------------------------ 6. Tara flies down and shines (27-34 s)
p.move("tara", 27.0, 2.5, dx=RX + 60 - TX, dy=GY - 70 - TY)
with p.passage("shine", start=30.0, layer="tara"):            # painted on the moving sheet: the light grows
    for k, (rr, inten) in enumerate(((5, 0.12), (10, 0.05), (18, 0.02))):
        p.stroke(circle(TX + 6, TY + 1, rr), Mop(rr), Light(FIRE, intensity=inten), at=30.0 + k * 0.8, dur=1.0)

# ------------------------------------------------------------------ 7. the way home: a trail of light (34-41 s)
BX = 1150
path = R.bezier((RX + 66, GY - 70), (960, GY - 150), (BX, GY - 40), 12)
for i in range(1, len(path)):                                 # Tara flies the path in steps; the rabbit hops after her
    t0 = 34.0 + (i - 1) * 0.6
    p.move("tara", t0, 0.6, dx=path[i][0] - TX - 6, dy=path[i][1] - TY)
p.move("rabbit", 35.0, 6.5, dx=BX - 70 - RX)
with p.passage("trail", start=34.3, layer="lines"):
    for i, (x, y) in enumerate(R.bezier((RX + 30, GY + 8), (960, GY + 12), (BX - 20, GY + 8), 18)):
        p.stroke([(x, y), (x + 0.5, y)], Round(2.4), Luminous(FIRE, glow=0.5), at=34.3 + i * 0.36, dur=0.1)
        p.stroke(circle(x, y, 4), Mop(6), Light(FIRE, intensity=0.08), at=34.3 + i * 0.36, dur=0.3)
with p.passage("burrow", start=38.5, layer="lines"):
    p.stroke(C([(BX - 46, GY + 2), (BX - 40, GY - 34), (BX, GY - 52), (BX + 40, GY - 34), (BX + 46, GY + 2)]), Rigger(1.3),
             Luminous(GOLD, glow=0.1), speed=120, taper=(0.05, 0.1), end_p=0.5)
    p.stroke(circle(BX, GY - 16, 22), Mop(26), Light(WARM, intensity=0.05), at=40.5, dur=1.5)
    p.stroke(C([(BX - 30, GY - 4), (BX - 10, GY - 30), (BX - 2, GY - 34)]), Rigger(0.9), Luminous(WARM, glow=0.05), at=41.0, dur=0.6)

# ------------------------------------------------------------------ 8. friends, and the moon again (42-52 s)
p.air(60, (255, 230, 140), t0=42.0, t1=200, region=(0, 160, W, GY), vel=(0, -3), spread=5, size=1.1, strength=0.8, seed=8)

# ------------------------------------------------------------------ type
def line(txt, t0, t1, y=660, size=28):
    p.text(txt, W / 2, y, t0, t1, size=size, font="EBGaramond-Italic.ttf", color=(246, 238, 222), per_word=0.16, fade=0.5, fade_out=0.6, shade=0.4)

p.text("Tara and the Little Light", W / 2, 300, 1.5, 6.5, size=54, font="Cormorant.ttf", color=GOLD, glow=0.4, fade=1.0, shade=0.5)
line("In a sleepy forest lived a tiny firefly named Tara.", 7.0, 12.5)
line("Her light was the smallest of all.", 13.5, 17.5)
line("One night, clouds hid the moon, and the forest went dark.", 18.0, 22.5)
line("Far from home, a little rabbit was lost.", 23.0, 27.0)
line("Tara took a deep breath, and shone as bright as she could.", 28.0, 33.5)
line("“Follow me!”", 34.0, 36.5)
line("Step by step, they found the way home.", 37.0, 42.0)
line("Even the smallest light can show the way.", 43.5, 51.0)

spec = dict(duration=53.0, fps=24, light=(-2.4, -1.5), elev=0.55, glow_cap=6.0, encode=os.environ.get("ENC", "delivery"))
for r in p.log: print(r)
print("strokes", len(p.strokes), "scale", SCALE)
out = sys.argv[1]
prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
t = time.time()
p.render(out, spec, previews=prev)
print("render", round(time.time() - t, 1), "s")
