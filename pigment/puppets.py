"""
pigment.puppets — the cast of the shadow theatre (v5): Nachiketa, his father Vajashravas, and Yama.

Each is a pigment.shadow.Puppet made of dyed hides joined at pins. Local coordinates: feet at (0, 0), facing +x,
y down, in logical px at size 1.0. Poses are dicts of joint angles (radians); `pose` helpers build them.
Parts: dhoti (root) > torso > head (> knot | crown), torso > bupper > bfore, torso > fupper > ffore (> staff).
"""
import math
import numpy as np
from .shadow import Hide, Puppet, capsule, catmull

SKIN = (198, 128, 76)
CREAM = (240, 222, 170)
RED = (196, 52, 38)
GREEN_D = (40, 120, 70)
GOLD = (246, 196, 80)
HAIR = (52, 30, 22)


def S(pts, k):
    return np.asarray(pts, float) * k


def _head(k, beard=False, crown=False, skin=SKIN, seed=0):
    P = catmull([(-6, 2), (-11, -6), (-13, -16), (-9, -26), (0, -29), (9, -26), (13, -19), (14, -15), (18, -12),
                 (14, -10), (15, -6), (12, -3), (10, 1), (4, 3)], 6)
    h = Hide(S(P, k), skin, ink=1.6, seed=seed)
    hair = catmull([(-12, -12), (-13, -18), (-9, -27), (0, -30), (9, -27), (11, -22), (4, -23), (-3, -21), (-7, -14)], 6)
    if not crown: h.region(S(hair, k), HAIR); h.holes(S(hair[:28], k), 3.6 * k, 0.8 * k)
    # the eye: a big almond, in profile, cut through (the lamp is its white)
    eye = catmull([(4, -16), (8, -18.5), (12, -16), (8, -14.5)], 5)
    h.line(S(eye, k), 0.9 * k, True)
    h.holes(S([(8.6, -16.3)], k), 1, 1.25 * k)
    h.line(S([(3, -20.5), (8, -22), (12.5, -20.5)], k), 1.0 * k)               # brow
    h.line(S([(12, -6), (14.5, -6.5)], k), 0.7 * k)                             # mouth
    h.holes(S(catmull([(-3, -8), (-1, -11), (1, -8), (-1, -5)], 4), k), 1.6 * k, 0.6 * k, closed=True)   # earring
    return h


def _beard(k, seed=0):
    b = catmull([(13, -7), (12, -1), (8, 8), (1, 13), (-4, 6), (-5, -3), (1, -1), (7, -4)], 6)
    h = Hide(S(b, k), (232, 228, 214), ink=1.2, seed=seed)
    for i in range(4):
        h.line(S([(-2 + i * 3, -1), (-1 + i * 3, 6 + i)], k), 0.6 * k)
    return h.holes(S(b, k), 3.0 * k, 0.65 * k, closed=True)


def _limb(L, w0, w1, k, dye, band=None, seed=0, hand=True):
    pts = capsule((0, 0), (0, L), w0, w1)
    if hand:
        hp = capsule((0, L - 1), (1.5, L + 6), w1 * 0.9, w1 * 0.7)
        pts = np.vstack([pts[: len(pts) // 2], hp[: len(hp) // 2 + 1], pts[len(pts) // 2:]])
    h = Hide(S(pts, k), dye, ink=1.4, seed=seed)
    if band is not None:
        y = band
        h.region(S([(-w0, y - 1.6), (w0, y - 1.6), (w0, y + 1.6), (-w0, y + 1.6)], k), GOLD)
        h.holes(S([(-w0 / 2 + 1, y), (w0 / 2 - 1, y)], k), 2.4 * k, 0.6 * k)
    return h


def _hand(k, dye, seed=0, open_=False):
    """a hand on its own pin at the wrist: palm, thumb, fingers inked (pointing down +y, palm toward +x)"""
    P = catmull([(-3.2, 0), (3.0, 0), (3.6, 3), (5.8, 5.2), (5.4, 7), (3.4, 6), (3.2, 9), (1.8, 12.5), (-0.4, 13),
                 (-2.6, 11.5), (-3.6, 6)], 4)
    h = Hide(S(P, k), dye, ink=1.1, seed=seed)
    for x in (-1.6, 0.2, 1.9):
        h.line(S([(x, 7.5), (x + 0.1, 12)], k), 0.45 * k)
    h.holes(S([(-2.6, 1.4), (2.6, 1.4)], k), 1.7 * k, 0.5 * k)                # a bangle
    return h


def person(size=1.0, legs=1.0, torso=1.0, headk=1.0, skin=SKIN, dhoti=CREAM, border=RED, beard=False,
           crown=False, seed=1, sweep=0.6):
    """a standing figure; `size` 1 is the boy (~150 px)"""
    k = size; kl = size * legs; kt = size * torso; kh = size * headk
    parts = {}
    D = catmull([(-15, -78), (13, -78), (16, -60), (19, -38), (18, -26), (13, -14), (10, -8), (0, -7.5), (-8, -8),
                 (-13, -18), (-17, -40), (-17, -62)], 6)
    D[:, 0] *= k; D[:, 1] *= kl
    dh = Hide(D, dhoti, ink=1.8, seed=seed, sweep=sweep)
    hem = np.array([(-16, -17), (16, -17), (12, -7), (-10, -7)], float); hem[:, 0] *= k; hem[:, 1] *= kl
    dh.region(hem, border)
    wb = np.array([(-15, -78), (13, -78), (14, -71), (-15.6, -71)], float); wb[:, 0] *= k; wb[:, 1] *= kl
    dh.region(wb, border)
    dh.holes(np.array([(-12.5, -12.5), (14, -12.5)]) * [k, kl], 3.2 * k, 0.75 * k)
    dh.line(np.array([(-14, -40), (-11, -30), (-12, -19)]) * [k, kl], 0.7 * k)               # the tucked tail
    ft = Hide(np.array([(-8, -10), (9, -10), (11, -5), (22, -2.5), (23, 0), (-10, 0), (-11, -5)]) * [k, kl], skin, ink=1.4, seed=seed + 8)
    ft.holes(np.array([(-7, -6), (9, -6)]) * [k, kl], 2.6 * k, 0.55 * k)                    # anklets
    parts["feet"] = ft
    dh.holes(np.array([(-15, -74.5), (14.3, -74.5)]) * [k, kl], 3.2 * k, 0.75 * k)
    dh.line(np.array([(4, -71), (6, -40), (5, -17)]) * [k, kl], 0.8 * k)              # the pleat
    dh.holes(np.array([(5.2, -66), (6.3, -40), (5.4, -20)]) * [k, kl], 4.5 * k, 0.7 * k)
    dh.line(np.array([(-10, -70), (-11, -40), (-11.5, -17)]) * [k, kl], 0.6 * k)
    T = catmull([(-13, 2), (13, 2), (12, -10), (14.5, -22), (15, -34), (11, -44), (4, -49), (-5, -49), (-11, -46),
                 (-14.5, -36), (-15, -20)], 6) * [k, kt]
    to = Hide(T, skin, ink=1.6, seed=seed + 1, sweep=sweep + 0.4)
    thread = np.array([(-9, -46), (2, -24), (12, -1)]) * [k, kt]
    to.line(thread, 1.6 * k).holes(thread, 3.0 * k, 0.55 * k)
    neck = catmull([(-9, -44), (-2, -36), (8, -41)], 6, closed=False) * [k, kt]
    to.holes(neck, 2.6 * k, 0.8 * k)
    to.holes(np.array([(-13, -6), (12, -6)]) * [k, kt], 3.0 * k, 0.6 * k)
    hd = _head(kh, crown=crown, skin=skin, seed=seed + 2)
    if beard: parts["beard"] = _beard(kh, seed=seed + 9)
    parts.update(dhoti=dh, torso=to, head=hd)
    al = 21 * kt; fl = 17 * kt
    parts["bupper"] = _limb(21, 8.5, 6, kt, skin, band=7, seed=seed + 3, hand=False)
    parts["bfore"] = _limb(17, 6, 5, kt, skin, band=13, seed=seed + 4, hand=False)
    parts["bhand"] = _hand(kt, skin, seed=seed + 10)
    parts["fupper"] = _limb(21, 9, 6.2, kt, skin, band=7, seed=seed + 5, hand=False)
    parts["ffore"] = _limb(17, 6.2, 5.2, kt, skin, band=13, seed=seed + 6, hand=False)
    parts["fhand"] = _hand(kt, skin, seed=seed + 11)
    if not crown:
        kn = catmull([(-5, 2), (-6, -4), (-2, -8), (3, -6), (4, 0), (0, 3)], 5) * kh
        parts["knot"] = Hide(kn, HAIR, ink=1.2, seed=seed + 7).holes(kn, 2.2 * kh, 0.5 * kh, closed=True)
    J = dict(torso=(0, -76 * kl), head=(0, -47 * kt), bupper=(-6 * k, -42 * kt), bfore=(0, al), fupper=(5 * k, -42 * kt),
             ffore=(0, al), bhand=(0, fl - 0.5 * kt), fhand=(0, fl - 0.5 * kt), knot=(-6 * kh, -28 * kh), feet=(0, 0), beard=(0, 0))
    return parts, J


def build(name, parts, J, pose, extra=(), z=0, rods=None):
    pup = Puppet(name, pose, z=z, rods=rods or ())
    order = [("bupper", "torso"), ("bfore", "bupper"), ("bhand", "bfore"), ("dhoti", None), ("feet", "dhoti"), ("torso", "dhoti"), ("head", "torso"),
             ("knot", "head"), ("beard", "head")] + list(extra) + [("fupper", "torso"), ("ffore", "fupper"), ("fhand", "ffore")]
    for n, par in order:
        if n not in parts: continue
        pup.add(n, parts[n], par, J.get(n, (0, 0)))
    if "staff" in parts:                  # gripped by the front hand: drawn behind the hand, over the arm
        pup.order.remove("fhand"); pup.add("staff", parts["staff"], "fhand", J["staff"]); pup.order.append("fhand")
    return pup


def boy(pose, z=1):
    parts, J = person(1.0, seed=11)
    return build("boy", parts, J, pose, z=z, rods=[("ffore", (0, 19), 14), ("dhoti", (0, -40), -6)])


def father(pose, z=0):
    parts, J = person(1.55, legs=1.12, torso=1.02, headk=0.82, skin=(184, 118, 72), dhoti=(238, 232, 214),
                      border=(40, 128, 84), beard=True, seed=31)
    return build("father", parts, J, pose, z=z, rods=[("ffore", (0, 19), 18), ("dhoti", (0, -40), -8)])


def yama(pose, z=2):
    k = 1.9
    parts, J = person(k, legs=1.0, torso=1.05, headk=0.85, skin=(70, 168, 128), dhoti=(190, 44, 40), border=GOLD,
                      crown=True, seed=51, sweep=0.2)
    dh = parts["dhoti"]
    for y in np.arange(-66, -18, 7):                              # the chequered skirt: ink grid, a hole at each cross
        dh.line(np.array([(-15, y), (16, y)]) * [k, k], 0.7 * k)
    for x in np.arange(-12, 15, 6):
        dh.line(np.array([(x, -70), (x + 1, -17)]) * [k, k], 0.7 * k)
    pts = [(x, y) for y in np.arange(-62.5, -18, 7) for x in np.arange(-9, 15, 6)]
    for q in pts: dh.holes(np.array([q]) * k, 1, 0.8 * k)
    to = parts["torso"]                                           # the chest plate: a dark crescent of jewels
    plate = catmull([(-12, -40), (-2, -30), (10, -38), (12, -24), (0, -14), (-13, -22)], 6) * [k, k * 1.05]
    to.region(plate, (120, 30, 40)); to.holes(plate, 2.6 * k, 0.75 * k, closed=True)
    to.holes(catmull([(-8, -34), (0, -24), (9, -30)], 6, closed=False) * [k, k * 1.05], 2.6 * k, 0.8 * k)
    hk = k * 0.85
    cr = np.array([(-12, -18), (-10, -30), (-6, -46), (-2, -60), (0, -66), (3, -60), (7, -46), (11, -30), (13, -18)]) * hk
    crown = Hide(cr, GOLD, ink=1.4, seed=57, sweep=1.5)
    for y, col in ((-24, RED), (-36, (60, 140, 90)), (-48, RED)):
        crown.region(np.array([(-14, y - 2.4), (14, y - 2.4), (14, y + 2.4), (-14, y + 2.4)]) * hk, col)
        crown.holes(np.array([(-12, y), (12, y)]) * hk, 2.6 * hk, 0.75 * hk)
    crown.holes(cr, 3.0 * hk, 0.7 * hk)
    crown.holes(catmull([(0, -54), (-3, -51), (0, -48), (3, -51)], 4) * hk, 1.4 * hk, 0.6 * hk, closed=True)
    parts["crown"] = crown
    # hair falling behind the crown, and the staff with its noose
    staff = Hide(np.array([(-1.6, -70), (1.6, -70), (1.6, 60), (-1.6, 60)]) * k, (90, 50, 30), ink=1.0, seed=58)
    staff.holes(np.array([(0, -66), (0, 56)]) * k, 6 * k, 0.6 * k)
    ring = catmull([(0, -78), (-7, -72), (0, -64), (7, -72)], 8) * k
    st2 = Hide(np.vstack([staff.poly[:2], ring, staff.poly[2:]]), (90, 50, 30), ink=1.0, seed=58)
    st2.holes(np.array([(0, -60), (0, 56)]) * k, 6 * k, 0.6 * k).holes(ring, 2.0 * k, 0.6 * k, closed=True)
    parts["staff"] = st2
    J["crown"] = (0, 0); J["staff"] = (0.6 * k, 6.5 * k * 1.05)
    hd = parts["head"]                                            # Death's face: a curled moustache, a heavy earring
    hd.region(S(catmull([(11, -10), (16, -9.5), (21, -12.5), (19, -8), (14, -7), (11, -7.5)], 4), hk), (30, 24, 20))
    hd.holes(S(catmull([(-3, -9), (0, -12.5), (3, -9), (0, -4)], 5), hk), 1.4 * hk, 0.75 * hk, closed=True)
    locks = Hide(S(catmull([(-8, -22), (-14, -16), (-17, -4), (-15, 6), (-10, 8), (-8, 0), (-4, -10)], 6), hk), (34, 26, 30), ink=1.2, seed=59)
    locks.holes(S([(-12, -14), (-14, -4), (-12, 4)], hk), 3.2 * hk, 0.6 * hk)
    parts["locks"] = locks; J["locks"] = (0, 0)
    pup = build("yama", parts, J, pose, extra=[("crown", "head"), ("locks", "head")], z=z,
                 rods=[("ffore", (0, 19), 22), ("dhoti", (0, -40), -10)])
    pup.order.remove("locks"); pup.order.insert(pup.order.index("bupper"), "locks")   # behind everything
    return pup


def wave(t, a, b, per, ph=0.0):
    return a + (b - a) * (0.5 - 0.5 * math.cos((t / per + ph) * 2 * math.pi))
