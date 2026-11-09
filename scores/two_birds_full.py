"""
The Two Birds — full 5:49 re-creation of udbhava's video on the pigment engine, timed to its narration.

The film is cut into SEGMENTS only where something has to disappear (symbols, the chain, Neti-neti,
the recomposition). Inside a segment everything is painted stroke by stroke and stays. Every element
lives on the GLOBAL clock; a segment paints elements born before it instantly on its first frame
(same seeds, so the tree is identical across cuts) and performs the rest live. stitch() crossfades them.

  python3 scores/two_birds_full.py seg <name> out.mp4      render one segment (+1 s overlap tail)
  python3 scores/two_birds_full.py preview <global_t,...>  stills at global times
  python3 scores/two_birds_full.py stitch out.mp4          crossfade all segment files into the film
"""
import sys, os, math, re, json, time, subprocess
import numpy as np
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from pigment import *
from pigment import rules as R
from pigment.trees import LineTree

W, H = 1280, 720
NIGHT = (12, 17, 40)
GOLD, WHITE, TEAL, BLUE, AMBER, ROSE = (240, 196, 110), (246, 246, 242), (90, 214, 196), (150, 190, 255), (255, 176, 80), (255, 150, 140)
TX, GY, PY = 640, 640, 486
OVER = 3.0                                       # seconds each segment renders past its end, for the crossfade

SEGMENTS = [  # name, start, end, crossfade into next
    ("a_story", 0.0, 147.0, 1.5),
    ("b_chain", 147.0, 198.0, 0.6),
    ("c_witness", 198.0, 245.0, 3.0),
    ("d_neti", 245.0, 281.0, 1.0),
    ("e_return", 281.0, 321.0, 3.0),
    ("f_one", 321.0, 349.0, 0.0),
]


# ------------------------------------------------------------------ narration -> subtitles
def subtitles():
    s = open(f"{ROOT}/../../web/downloads/w8zyQmOFH-A.en.srt").read()
    cues = []
    for b in re.split(r"\n\n+", s.strip()):
        l = b.splitlines()
        if len(l) < 3: continue
        h, m, sec = l[1].split(" --> ")[0].replace(",", ".").split(":")
        t = int(h) * 3600 + int(m) * 60 + float(sec)
        new = l[3] if len(l) >= 4 else l[2]
        if len(l) == 3 and cues: continue          # rolling-caption repeat
        txt = re.sub(r"\[[^\]]*\]|>>", "", new); txt = re.sub(r"\s+", " ", txt).strip()
        if txt: cues.append([t, txt])
    # merge into readable lines (<= ~60 chars), each held until the next begins
    lines = []
    for t, txt in cues:
        if lines and len(lines[-1][1]) + len(txt) < 58 and not re.search(r"[.?!]$", lines[-1][1]):
            lines[-1][1] += " " + txt
        else:
            lines.append([t, txt])
    out = []
    for i, (t, txt) in enumerate(lines):
        nxt = lines[i + 1][0] if i + 1 < len(lines) else t + 5
        out.append((t, min(nxt - 0.25, t + 0.32 * len(txt.split()) + 3.0), txt))
    return out


# ------------------------------------------------------------------ the world, on the global clock
class World:
    def __init__(self, A, B):
        self.A, self.B = A, B
        self.cv = Canvas(W, H, paper=NIGHT, seed=3)
        self.p = Painter(self.cv, seed=3)
        self.cam = None

    def rng(self, name):                       # per-element seed: identical geometry + wobble in every segment
        self.p.rng = np.random.default_rng(abs(hash(name)) % (2**32) if False else sum(map(ord, name)) * 7919)
        return self.p.rng

    def put(self, path, brush, med, tg, dur=None, speed=240.0, **kw):
        """a stroke that starts at GLOBAL time tg. Anything finished before this segment is laid down on frame 0."""
        if tg >= self.B + OVER: return
        if dur is None:
            L = float(np.linalg.norm(np.diff(np.asarray(path, float), axis=0), axis=1).sum()) if len(path) > 1 else 0
            dur = max(0.04, L / speed)
        at = tg - self.A
        if at + dur <= 0: at, dur = -0.02, 0.01
        self.p.stroke(path, brush, med, at=at, dur=dur, **kw)
        return tg + dur

    def text(self, txt, x, y, t0, t1, **kw):
        if t1 + kw.get("fade_out", 0.7) < self.A or t0 > self.B + OVER: return
        self.p.text(txt, x, y, t0 - self.A, t1 - self.A, **kw)

    def twinkle(self, x, y, col, r, t0, **kw):
        self.p.twinkle(x, y, col, r, max(0.0, t0 - self.A) if t0 > self.A else -10, **kw)

    def air(self, n, col, t0, t1, **kw):
        if t1 < self.A or t0 > self.B + OVER: return
        self.p.air(n, col, t0=t0 - self.A, t1=t1 - self.A, **kw)


def stars(w, t0=0.3):
    g = w.rng("stars")
    for i in range(170):
        x, y = g.uniform(10, W - 10), g.uniform(10, GY - 30)
        r = g.uniform(0.5, 1.0) if i % 9 else g.uniform(1.2, 1.8)
        w.put([(x, y), (x + .3, y)], Round(r), Gouache((232, 236, 255)), t0 + i * 0.012, dur=0.03)
        if i % 4 == 0: w.twinkle(x, y, (200, 215, 255), 2 + r, t0 + 1, period=g.uniform(2, 5), amp=0.8, strength=0.3)


def nebula(w):
    g = w.rng("nebula")
    for cx, cy, col in ((330, 220, (70, 50, 120)), (950, 260, (40, 60, 120)), (640, 380, (60, 40, 100))):
        for k in range(10):
            a = g.uniform(0, 6.28); r = g.uniform(60, 190)
            x, y = cx + math.cos(a) * r, cy + math.sin(a) * r * 0.5
            w.put(R.bezier((x - 90, y), (x, y + g.uniform(-40, 40)), (x + 90, y)), Mop(60), Light(col, intensity=0.004), -5, dur=0.1)


def ground_and_seed(w, t0):
    g = w.rng("horizon")
    w.put(R.bezier((TX, GY), (TX - 300, GY + 1), (40, GY + 2)), Rigger(1.0), Luminous(GOLD, glow=0.1), t0, speed=380, taper=(0, .6), end_p=0.05)
    w.put(R.bezier((TX, GY), (TX + 300, GY + 1), (W - 40, GY + 2)), Rigger(1.0), Luminous(GOLD, glow=0.1), t0, speed=380, taper=(0, .6), end_p=0.05)
    w.put([(TX, GY - 1), (TX + .4, GY - 1)], Mop(10), Light(GOLD, intensity=0.6), t0 + 1.6, dur=0.6)
    w.put([(TX, GY - 1), (TX + .4, GY - 1)], Round(2.4), Gouache((255, 240, 205)), t0 + 1.6, dur=0.3)


_TREE = None
def tree_geometry():
    """v2 tree: pigment.trees.LineTree — dome crown, peepal leaves, braided limbs, the perch grown from the trunk"""
    global _TREE
    if _TREE is None:
        _TREE = LineTree(base=(TX, GY), crown=(TX, 335, 440, 178), seed=11, perch=(PY + 6, TX - 300, TX + 292))
    return _TREE


def tree(w, T0, speed=70.0, leaves_at=None, leaf_keep=1.0, leaf_t=1.4):
    T = tree_geometry()
    w.rng("tree")
    return T.paint(w.put, T0, speed=speed, gold=GOLD, leaf=TEAL, leaf_keep=leaf_keep,
                   back_leaves=int(260 * leaf_keep), blossoms=int(46 * leaf_keep), twinkle=w.twinkle)


BODY = [(0.98, -0.93), (0.78, -1.03), (0.62, -1.18), (0.42, -1.17), (0.28, -1.02), (0.08, -0.88), (-0.35, -0.74),
        (-0.75, -0.57), (-1.05, -0.40), (-1.62, -0.14), (-1.72, -0.03), (-1.02, -0.19), (-0.55, -0.15),
        (-0.05, -0.08), (0.35, -0.24), (0.62, -0.54), (0.78, -0.83)]
WING = [(0.32, -0.84), (-0.2, -0.72), (-0.8, -0.47), (-1.18, -0.30), (-0.72, -0.30), (-0.12, -0.38), (0.26, -0.56)]
JIVA, SAKSHI = (TX - 178, PY + 4, 1), (TX + 172, PY + 4, -1)


def bird(w, name, b, t0, col=WHITE):
    bx, by, facing = b; s = 30
    T_ = lambda pts: np.array([(bx + facing * x * s, by + y * s) for x, y in pts])
    w.rng(name)
    t = w.put(R.catmull(T_(BODY), 8, closed=True), Rigger(1.1), Luminous(col, glow=0.14), t0, speed=170, taper=(.02, .06), end_p=.6)
    t = w.put(R.catmull(T_(WING[:5]), 8), Rigger(0.9), Luminous(col, glow=0.1), t + 0.08, speed=200, taper=(.1, .4))
    e = T_([(0.62, -0.98)])[0]; w.put([e, e + .3], Round(1.4), Luminous(col), t + 0.05, dur=0.1)
    for lx in (0.08, -0.14): t = w.put(T_([(lx, -0.09), (lx + 0.03, 0.06)]), Rigger(0.7), Luminous(GOLD, glow=.05), t + 0.05, speed=50)
    return t


def perch(w, t0):          # v2: the perch is a limb of the tree itself; kept for timing
    return t0 + 1.2


def fruit(w, t0):
    T = tree_geometry(); N, tips = T.N, [i for i in T.tips if T.N[i][1] < PY - 60]
    g = w.rng("fruit")
    pick = list(g.choice(tips, 8, replace=False)) 
    pts = [N[i] + (0, 9) for i in pick] + [np.array([JIVA[0] + 40, PY + 18])]
    for j, (x, y) in enumerate(pts):
        u = np.linspace(0, 2 * math.pi * 1.1, 20)
        w.put(np.c_[x + 3.4 * np.cos(u), y + 3.4 * np.sin(u)], Rigger(0.9), Luminous(WHITE, glow=.3), t0 + j * 0.18, dur=0.25)


def halo(w, b, col, t0, dur=2.0, inten=0.045, rx=30, ry=16):
    cx, cy = b[0] - b[2] * 6, b[1] - 18
    w.rng(f"halo{b[0]}{t0}")
    w.put([(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)], Mop(26), Light(col, intensity=inten), t0, dur=dur, taper=(.1, .1), end_p=1)


def orb(w, x, y, col, t0, r=10, inten=0.25):
    w.rng(f"orb{x}{y}")
    w.put([(x, y), (x + .4, y)], Mop(r), Light(col, intensity=inten), t0, dur=1.2)
    w.put([(x, y), (x + .3, y)], Round(r * 0.22), Gouache((255, 255, 250)), t0 + 0.3, dur=0.3)


# ------------------------------------------------------------------ symbols that bloom on the branches
def icon(w, kind, x, y, t0, s=22, col=GOLD):
    g = w.rng(f"icon{kind}")
    br, med = Rigger(1.0), Luminous(col, glow=0.22)
    C = lambda pts, closed=False: R.catmull(np.array(pts, float) * s + (x, y), 6, closed=closed)
    circ = lambda cx, cy, r, a0=0, a1=2 * math.pi: np.c_[x + (cx + r * np.cos(np.linspace(a0, a1, 28))) * s, y + (cy + r * np.sin(np.linspace(a0, a1, 28))) * s]
    strokes = {
        "briefcase": [np.array([(-1, -.4), (1, -.4), (1, .7), (-1, .7), (-1, -.4)]) * s + (x, y), C([(-.35, -.4), (-.32, -.75), (.32, -.75), (.35, -.4)]), np.array([(-1, .1), (1, .1)]) * s + (x, y)],
        "rings": [circ(-.35, 0, .55), circ(.35, 0, .55), C([(-.2, -.75), (0, -1.0), (.2, -.75)])],
        "child": [circ(0, -.55, .35), C([(-.55, -.1), (-.6, .5), (0, .85), (.6, .5), (.55, -.1)]), C([(-.3, .2), (0, .35), (.3, .2)])],
        "tear": [C([(0, -1), (-.45, .1), (-.4, .55), (0, .8), (.4, .55), (.45, .1), (0, -1)])],
        "car": [C([(-1.2, .35), (-1.15, -.05), (-.6, -.15), (-.35, -.6), (.45, -.6), (.75, -.15), (1.2, -.05), (1.2, .35)]), circ(-.6, .4, .25), circ(.65, .4, .25)],
        "feet": [C([(-.5, -.3), (-.7, .2), (-.55, .75), (-.25, .5), (-.25, -.2), (-.5, -.3)]), circ(-.45, -.6, .12), C([(.5, -.1), (.3, .4), (.45, .95), (.75, .7), (.75, 0), (.5, -.1)]), circ(.55, -.4, .12)],
        "rupee": [np.array([(-.6, -.8), (.6, -.8)]) * s + (x, y), np.array([(-.6, -.4), (.6, -.4)]) * s + (x, y), C([(-.6, -.8), (.1, -.8), (.45, -.55), (.1, -.1), (-.6, -.1)]), np.array([(-.6, -.1), (.45, .9)]) * s + (x, y)],
        "bowl": [C([(-1, -.1), (-.8, .5), (0, .75), (.8, .5), (1, -.1)]), np.array([(-1.05, -.1), (1.05, -.1)]) * s + (x, y)],
        "cap": [np.array([(-1.1, -.3), (0, -.75), (1.1, -.3), (0, .15), (-1.1, -.3)]) * s + (x, y), C([(-.6, -.05), (-.6, .45), (0, .65), (.6, .45), (.6, -.05)]), np.array([(1.1, -.3), (1.1, .5)]) * s + (x, y)],
        "crown": [np.array([(-1, .5), (-1, -.5), (-.5, 0), (0, -.8), (.5, 0), (1, -.5), (1, .5), (-1, .5)]) * s + (x, y)],
        "star": [np.array([(x + s * math.cos(-math.pi / 2 + k * 4 * math.pi / 5), y + s * math.sin(-math.pi / 2 + k * 4 * math.pi / 5)) for k in range(6)])],
    }[kind]
    t = t0
    for st in strokes:
        t = w.put(st, br, med, t, speed=130, taper=(.05, .15), end_p=.5) + 0.05
    w.put([(x, y), (x + .3, y)], Mop(s * 1.6), Light(col, intensity=0.035), t0, dur=1.0)


# ------------------------------------------------------------------ typography (udbhava's in-scene titles)
DEV = "NotoSerifDevanagari.ttf"
SH = 0.7                                         # readable type over the canopy
def title(w, dev, latin, eng, x, y, t0, t1, s=1.0):
    if dev: w.text(dev, x, y - 40 * s, t0, t1, size=int(30 * s), font=DEV, color=GOLD, glow=0.5, fade=0.9, shade=SH)
    w.text(latin, x, y, t0 + 0.25, t1, size=int(26 * s), font="Cormorant.ttf", color=(245, 238, 222), tracking=int(6 * s), glow=0.25, fade=0.9, shade=SH)
    if eng: w.text(eng, x, y + 30 * s, t0 + 0.5, t1, size=int(17 * s), font="Cormorant.ttf", color=(205, 215, 235), tracking=int(4 * s), fade=0.9, shade=SH)


def verse(w, l1, l2, eng, t0, t1):
    w.text(l1, W / 2, 46, t0, t1, size=30, font=DEV, color=GOLD, glow=0.55, fade=1.2, shade=SH)
    w.text(l2, W / 2, 92, t0 + 0.6, t1, size=30, font=DEV, color=GOLD, glow=0.55, fade=1.2, shade=SH)
    w.text(eng, W / 2, 140, t0 + 1.4, t1, size=24, font="EBGaramond-Italic.ttf", color=(240, 234, 220), fade=1.2, shade=SH)
    w.text("MUṆḌAKA UPANIṢAD · 3.1.1", W / 2, 172, t0 + 2.0, t1, size=13, font="Cormorant.ttf", color=GOLD, tracking=5, fade=1.2, shade=SH)


# ------------------------------------------------------------------ the score
def build(A, B):
    w = World(A, B)
    with w.p.passage("film", start=0.0, hands=1):
        nebula(w); stars(w)
        w.air(70, AMBER, 0, 30, vel=(4, -5), spread=6, size=1.3, strength=0.9)          # firelight embers
        w.air(40, (255, 220, 160), 30, 349, region=(150, 150, 1130, 620), vel=(0, -3), spread=3, size=0.7, strength=0.45)
        neti = 245.0 <= A < 281.0
        returned = A >= 281.0
        if not neti:
            ground_and_seed(w, 12.5 if not returned else 281.5)
            T0 = 16.2 if not returned else 283.0
            tend, lend = tree(w, T0, speed=70.0 if not returned else 120.0, leaves_at=21.5 if not returned else 286.0,
                              leaf_keep=1.0 if A < 321 else 0.35)
            pe = perch(w, 29.5 if not returned else 290.0)
            bird(w, "jiva", JIVA, pe + 0.2 if not returned else 291.0)
            bird(w, "sakshi", SAKSHI, pe + 2.0 if not returned else 292.0)
            if A < 321: fruit(w, 36.0 if not returned else 293.5)
            if A >= 198: halo(w, SAKSHI, BLUE, 209.0 if A < 281 else 294.0)                  # the witness is lit
            if A >= 321:
                halo(w, JIVA, BLUE, 324.0, inten=0.035)
                orb(w, 465, 285, (190, 220, 255), 325.0, r=14); orb(w, 940, 300, (200, 225, 255), 325.6, r=14)
                for x, y, c in ((560, 250, AMBER), (760, 240, (190, 220, 255)), (380, 360, AMBER), (900, 380, (190, 220, 255))):
                    orb(w, x, y, c, 326 + (x % 7) * 0.3, r=7, inten=0.15)

        # verse card
        verse(w, "द्वा सुपर्णा सयुजा सखाया", "समानं वृक्षं परिषस्वजाते ।", "Two birds, inseparable companions, cling to the same tree.", 18.5, 26.6)
        verse(w, "तयोरन्यः पिप्पलं स्वाद्वत्ति", "अनश्नन्नन्यो अभिचाकशीति ॥", "One eats the sweet fruit; the other, not eating, looks on.", 27.2, 32.4)

        # the two names, and the tree
        title(w, "जीव", "JĪVA", "THE ONE WHO WANTS", JIVA[0] - 10, 610, 58.8, 66.0)
        title(w, "साक्षी", "SAKSHI", "THE WITNESS", SAKSHI[0] + 10, 610, 73.8, 80.6)
        title(w, "माया", "MĀYĀ", "THE GREAT APPEARANCE", W / 2, 120, 81.0, 92.0)

        # sweet fruit, bitter fruit: symbols bloom where the narration names them
        if A < 147:
            for kind, x, y, t, c in (("briefcase", 400, 255, 98.6, GOLD), ("rings", 870, 240, 100.4, GOLD), ("child", 520, 205, 102.2, GOLD),
                                     ("tear", 760, 200, 105.6, BLUE), ("car", 330, 345, 113.2, GOLD), ("feet", 960, 340, 116.4, BLUE),
                                     ("rupee", 640, 175, 118.6, GOLD), ("bowl", 1010, 240, 122.6, BLUE), ("cap", 270, 250, 126.0, GOLD),
                                     ("crown", 820, 300, 128.6, GOLD), ("star", 460, 320, 130.4, GOLD)):
                icon(w, kind, x, y, t, col=c)

        # the chain of six links
        if 147 <= A < 198:
            cx, cy = JIVA[0] - 6, JIVA[1] - 16
            links = []
            for k in range(6):
                a = math.pi * (1.1 + k / 6 * 2)
                lx, ly = cx + 50 * math.cos(a), cy + 34 * math.sin(a)
                ta = a + math.pi / 2
                u = np.linspace(0, 2 * math.pi, 30)
                pts = np.c_[lx + 21 * np.cos(u) * math.cos(ta) - 8 * np.sin(u) * math.sin(ta), ly + 21 * np.cos(u) * math.sin(ta) + 8 * np.sin(u) * math.cos(ta)]
                w.rng(f"link{k}"); w.put(pts, Rigger(1.0), Luminous(GOLD, glow=0.2), 153.0 + k * 0.35, dur=0.4)
                links.append((lx, ly))
            LBL = [("अविद्या", "AVIDYĀ", "IGNORANCE", 155.3), ("अविवेक", "AVIVEKA", "NON-DISCRIMINATION", 160.4),
                   ("अभिमान", "ABHIMĀNA", "EGO", 167.2), ("राग द्वेष", "RĀGA · DVEṢA", "WANTING, NOT WANTING", 175.0),
                   ("कर्म", "KARMA", "ACTION", 182.2), ("देह", "DEHA", "A BODY, AGAIN", 186.4)]
            slots = [(170, 160), (170, 290), (170, 420), (1110, 160), (1110, 290), (1110, 420)]
            for (dev, lat, eng, t), (sx, sy), (lx, ly) in zip(LBL, slots, links):
                title(w, dev, lat, eng, sx, sy, t, 197.6, s=0.8)
                halo(w, (lx + 6, ly + 18, 1), AMBER, t, dur=0.8, inten=0.03, rx=10, ry=8)

        # witness chapter
        title(w, "", "THE EAR OF THE EAR", "THE EYE OF THE EYE · THE MIND OF THE MIND", W / 2, 120, 224.5, 236.0, s=0.95)

        # neti neti: the empty sky
        title(w, "नेति नेति", "NETI · NETI", "NOT THIS, NOT THIS", W / 2, 330, 251.0, 266.0, s=1.4)
        w.text("To define it is to deny it.", W / 2, 360, 272.5, 279.5, size=34, font="EBGaramond-Italic.ttf", glow=0.2, fade=1.4)

        # the return: four disciplines, two great sayings
        for k, (dev, lat, eng, t) in enumerate((("सेवा", "SEVĀ", "SELFLESS SERVICE", 283.9), ("विवेक", "VIVEKA", "DISCRIMINATION", 286.0),
                                                ("वैराग्य", "VAIRĀGYA", "DISPASSION", 287.7), ("शम", "ŚAMA", "STILLNESS", 289.3))):
            title(w, dev, lat, eng, 220 + k * 280, 110, t, 296.0, s=0.85)
        title(w, "अहं ब्रह्मास्मि", "AHAM BRAHMĀSMI", "I AM BRAHMAN", W / 2, 120, 297.7, 302.6, s=1.0)
        title(w, "तत् त्वम् असि", "TAT TVAM ASI", "YOU ARE THAT", W / 2, 120, 303.0, 308.4, s=1.0)

        # closing verse
        w.text("द्वा सुपर्णा सयुजा सखाया समानं वृक्षं परिषस्वजाते ।", W / 2, 70, 334.5, 349.5, size=28, font=DEV, color=GOLD, glow=0.55, fade=1.5, shade=SH)
        w.text("dvā suparṇā sayujā sakhāyā samānaṃ vṛkṣaṃ pariṣasvajāte", W / 2, 690, 335.0, 349.5, size=28,
               font="EBGaramond-Italic.ttf", per_word=0.45, fade=0.8)

        # narration subtitles, word by word
        for t0, t1, txt in subtitles():
            if t0 > 334: continue
            w.text(txt, W / 2, 690, t0, t1, size=27, font="EBGaramond-Italic.ttf", per_word=0.17, fade=0.45, fade_out=0.4)

    spec = {"duration": (B - A) + OVER, "fps": 24, "light": (-2.4, -1.0), "elev": 0.5, "glow_cap": 0.35}
    def cam(tg):   # gentle global camera: lean in on the birds while they are named and while the witness speaks
        keys = [(0, 1.0, .5, .5), (48, 1.0, .5, .5), (66, 1.14, .5, .6), (92, 1.0, .5, .5), (205, 1.0, .5, .5), (230, 1.12, .55, .6),
                (245, 1.0, .5, .5), (321, 1.0, .5, .5), (349, 1.06, .5, .52)]
        for (ta, *a), (tb, *b) in zip(keys, keys[1:]):
            if ta <= tg <= tb:
                k = (tg - ta) / (tb - ta); return tuple(x + (y - x) * k for x, y in zip(a, b))
        return tuple(keys[-1][1:])
    spec["camera"] = (cam(A), cam(B + OVER))
    return w, spec


def render_segment(name, out=None):
    seg = next(s for s in SEGMENTS if s[0] == name)
    t = time.time()
    w, spec = build(seg[1], seg[2])
    built = time.time() - t
    out = out or f"{ROOT}/full/{name}.mp4"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    w.p.render(out, spec)
    stats = dict(segment=name, strokes=len(w.p.strokes), seconds=round(spec["duration"], 2), build_s=round(built, 1), render_s=round(time.time() - t, 1),
                 peak_mem_mb=round(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 1024))
    print(json.dumps(stats)); open(out + ".json", "w").write(json.dumps(stats))


def preview(times):
    for tg in times:
        seg = next(s for s in SEGMENTS if s[1] <= tg < s[2] or (s is SEGMENTS[-1]))
        w, spec = build(seg[1], seg[2])
        w.p.render(f"{ROOT}/full/prev", spec, previews=[tg - seg[1]])
        os.replace(f"{ROOT}/full/prev_{tg - seg[1]:05.1f}.png", f"{ROOT}/full/still_{tg:05.1f}.png")


def stitch(out):
    files = [f"{ROOT}/full/{n}.mp4" for n, *_ in SEGMENTS]
    inp = sum([["-i", f] for f in files], [])
    fc, last, off = [], "[0:v]", 0.0
    for k in range(1, len(files)):
        n, a, b, xf = SEGMENTS[k - 1]
        off += (b - a) if k == 1 else (b - a)
        o = off - 0.0
        xf = max(xf, 0.1)
        fc.append(f"{last}[{k}:v]xfade=transition=fade:duration={xf}:offset={off:.3f}[v{k}]")
        last = f"[v{k}]"
    # xfade offsets are positions in the OUTPUT timeline; segments overlap by OVER, starting exactly at their global start
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inp, "-filter_complex", ";".join(fc), "-map", last,
                    "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p", out], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "seg": render_segment(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "preview": preview([float(v) for v in sys.argv[2].split(",")])
    elif cmd == "stitch": stitch(sys.argv[2])
