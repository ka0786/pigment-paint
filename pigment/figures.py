"""
Figures with form (v3.2).

A figure is a body built from parts (tapered capsules, ellipses, polygons) in logical coordinates. It is
painted the way a painter models form instead of outlining it:

  1. a body tone laid over the whole silhouette,
  2. the shadow side, with strokes that wrap around each limb (cross-contour, along the form's iso-lines),
  3. the lit side toward a named light, with smaller and lighter strokes,
  4. a reflected-light rim on the lit edge and a fine contour line that thins where the light hits.

    fig = Figure().capsule((x0, y0), (x1, y1), r0, r1).ellipse(cx, cy, rx, ry)...
    fig.paint(p, t0, light=(lx, ly), palette=dict(shadow=, body=, lit=, rim=, line=), layer="lines")

seated(x, ground_y, s) returns a cross-legged seated figure (Nachiketa at the door).
"""
import math
import numpy as np
import cv2
from scipy import ndimage as ndi
from . import rules as R
from .tools import Round, Filbert, Rigger, Mop, Gouache, Luminous, Light

def _end(p, name, default):
    st = p.groups.get(name) or []
    return max([x.t0 + x.dur for x in st], default=default)


SS = 3          # the silhouette is rasterised at 3x logical so its edges and shading are smooth


class Figure:
    _n = 0                                                # passage-name counter
    def __init__(self):
        self.parts = []

    def capsule(self, a, b, r0, r1=None):
        self.parts.append(("cap", (tuple(a), tuple(b), float(r0), float(r0 if r1 is None else r1))))
        return self

    def ellipse(self, cx, cy, rx, ry, ang=0.0):
        self.parts.append(("ell", (cx, cy, rx, ry, ang)))
        return self

    def poly(self, pts):
        self.parts.append(("poly", np.asarray(pts, float)))
        return self

    # ------------------------------------------------------------ geometry
    def _bounds(self):
        xs, ys = [], []
        for k, v in self.parts:
            if k == "cap":
                (ax, ay), (bx, by), r0, r1 = v; r = max(r0, r1)
                xs += [ax - r, ax + r, bx - r, bx + r]; ys += [ay - r, ay + r, by - r, by + r]
            elif k == "ell":
                cx, cy, rx, ry, _ = v; r = max(rx, ry); xs += [cx - r, cx + r]; ys += [cy - r, cy + r]
            else:
                xs += list(v[:, 0]); ys += list(v[:, 1])
        pad = 6
        return int(min(xs)) - pad, int(min(ys)) - pad, int(max(xs)) + pad + 1, int(max(ys)) + pad + 1

    def masks(self):
        """per-part masks and the union, at SS x logical, plus the origin (logical)"""
        x0, y0, x1, y1 = self._bounds()
        w, h = (x1 - x0) * SS, (y1 - y0) * SS
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
        X = X / SS + x0; Y = Y / SS + y0
        parts = []
        for k, v in self.parts:
            if k == "cap":
                (ax, ay), (bx, by), r0, r1 = v
                dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy + 1e-9
                t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
                d = np.hypot(X - ax - t * dx, Y - ay - t * dy); r = r0 + (r1 - r0) * t
                m = np.clip((r - d) * SS * 0.5 + 0.5, 0, 1)
            elif k == "ell":
                cx, cy, rx, ry, ang = v
                c, s = math.cos(ang), math.sin(ang)
                u = ((X - cx) * c + (Y - cy) * s) / rx; q = (-(X - cx) * s + (Y - cy) * c) / ry
                rr = np.sqrt(u * u + q * q)
                m = np.clip((1 - rr) * min(rx, ry) * SS * 0.5 + 0.5, 0, 1)
            else:
                m = cv2.fillPoly(np.zeros((h, w), np.uint8), [np.round((v - (x0, y0)) * SS).astype(np.int32)], 255).astype(np.float32) / 255
                m = cv2.GaussianBlur(m, (0, 0), 0.7)
            parts.append(m.astype(np.float32))
        U = np.max(parts, axis=0)
        return parts, U, (x0, y0)

    def shading(self, light, wrap=0.35):
        """form height from each part's own dome (so a crossed arm still reads as round), normals, n.l"""
        parts, U, org = self.masks()
        Hgt = np.zeros_like(U)
        for m in parts:
            d = ndi.distance_transform_edt(m > 0.5).astype(np.float32)
            if d.max() <= 0: continue
            dome = np.sqrt(np.clip(d / d.max(), 0, 1)) * (d.max() / SS)   # rounded cross-section, height in logical px
            Hgt = np.maximum(Hgt, dome)
        Hgt = cv2.GaussianBlur(Hgt, (0, 0), 1.2 * SS)
        gy, gx = np.gradient(Hgt * SS)
        lx, ly = light; ln = math.hypot(lx, ly) + 1e-9; lx, ly = lx / ln, ly / ln
        lz = 0.45
        n = np.sqrt(gx * gx + gy * gy + 1)
        ndl = (-gx * lx - gy * ly + lz) / n / math.sqrt(1 + lz * lz)
        sh = np.clip((ndl + wrap) / (1 + wrap), 0, 1) * (U > 0.5)
        return parts, U, org, Hgt, gx, gy, sh

    # ------------------------------------------------------------ strokes that wrap the form
    @staticmethod
    def _wrap_strokes(band, gx, gy, org, rng, spacing, length, across=False):
        """strokes inside `band` (SS grid) running along the form's iso-lines (perpendicular to its slope)"""
        h, w = band.shape
        out = []
        step = SS * 1.2
        ys, xs = np.nonzero(band)
        if len(ys) == 0: return out
        n = int(len(ys) / SS ** 2 / (spacing * length) * 1.1) + 1     # long strokes: area / (spacing x length)
        pick = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
        for k in pick:
            x, y = float(xs[k]), float(ys[k])
            pts = [(x, y)]
            for sgn in (1, -1):
                cx, cy = x, y; line = []
                for _ in range(int(length * SS / step / 2)):
                    xi, yi = int(cx), int(cy)
                    if not (0 <= xi < w and 0 <= yi < h) or not band[yi, xi]: break
                    tx, ty = (gx[yi, xi], gy[yi, xi]) if across else (-gy[yi, xi], gx[yi, xi])
                    tn = math.hypot(tx, ty)
                    if tn < 1e-4: tx, ty = 1.0, 0.0
                    else: tx, ty = tx / tn, ty / tn
                    cx += tx * step * sgn; cy += ty * step * sgn
                    line.append((cx, cy))
                pts = (line[::-1] + pts) if sgn == -1 else (pts + line)
            if len(pts) >= 4:
                a = np.array(pts) / SS + org
                out.append(a)
        return out

    def paint(self, p, t0, light=(1.0, 0.0), palette=None, layer=None, scale=1.0, hands=24, seed=0,
              line_glow=0.05, rim=True, line=True, speed=900):
        """model the figure on painter p starting at t0. Returns the time it finishes."""
        P = dict(shadow=(30, 24, 38), body=(64, 50, 62), lit=(188, 130, 92), rim=(255, 196, 132), line=(246, 244, 236))
        P.update(palette or {})
        rng = np.random.default_rng(seed)
        parts, U, org, Hgt, gx, gy, sh = self.shading(light)
        inside = U > 0.5
        core = ndi.binary_erosion(inside, iterations=int(0.8 * SS))
        s = scale
        Figure._n += 1                                    # v4.4: deterministic, collision-free (was id(self))
        name = "fig%d_%d" % (Figure._n, int(t0 * 100))
        # 1. body tone: broad strokes along the form
        with p.passage(name + "_body", start=t0, hands=hands, layer=layer, pause=0.01):
            for a in self._wrap_strokes(inside, gx, gy, org, rng, 3.0 * s, 34 * s):
                p.stroke(a, Round(3.4 * s), Gouache(P["body"], opacity=0.95, body=0.1), speed=speed, taper=(0.1, 0.15), wobble=0.1)
        t1 = _end(p, name + "_body", t0)
        # 2. modelling: thin glazes that wrap across the form, from the shadow core to the light
        lit = P["lit"]; bd = P["body"]; shd = P["shadow"]
        mix = lambda a, b, k: tuple(int(x + (y - x) * k) for x, y in zip(a, b))
        # (band, colour, opacity, brush radius, stroke length, soft glaze?)
        bands = [(sh < 0.40, mix(bd, shd, 0.7), 0.22, 5.0, 26, True), (sh < 0.22, shd, 0.25, 4.0, 22, True),
                 (sh > 0.52, mix(bd, lit, 0.45), 0.22, 4.5, 24, True), (sh > 0.70, mix(bd, lit, 0.75), 0.25, 3.5, 20, True),
                 (sh < 0.30, shd, 0.30, 1.3, 16, False), (sh > 0.62, mix(bd, lit, 0.6), 0.35, 1.2, 14, False),
                 (sh > 0.86, lit, 0.55, 1.0, 9, False)]
        t = t1 - 0.3
        for k, (band, col, op, br, L, glaze) in enumerate(bands):
            nm = name + "_tone%d" % k
            with p.passage(nm, start=t, hands=hands, layer=layer, pause=0.01):
                for a in self._wrap_strokes(core & band, gx, gy, org, rng, br * (0.9 if glaze else 1.6) * s, L * s, across=glaze):
                    if glaze:     # soft glazes build a smooth turn of form
                        p.stroke(a, Mop(br * s), Gouache(col, opacity=op, body=0.0), speed=speed, taper=(0.2, 0.2), wobble=0.0)
                    else:         # a few drawn strokes along the form give it a painted surface
                        p.stroke(a, Filbert(br * s), Gouache(col, opacity=op, body=0.12), speed=speed, taper=(0.35, 0.35), wobble=0.05)
            t = max(t + 0.12, _end(p, nm, t) - 0.2)      # v4: never drifts backwards
        t3 = t + 0.2
        tend = t3
        # 4. contour: one fine line that thins in the light, and a rim of reflected light on the lit edge
        if line or rim:
            with p.passage(name + "_line", start=t3 - 0.2, hands=2, layer=layer):
                for c in R.contours(U, 0.5, min_pts=12):
                    a = c / SS + org
                    a = R.catmull(a[:: max(1, SS)], 2)
                    if line:
                        xi = np.clip((c[:, 0]).astype(int), 0, U.shape[1] - 1); yi = np.clip((c[:, 1]).astype(int), 0, U.shape[0] - 1)
                        p.stroke(a, Rigger(0.7 * s), Luminous(P["line"], glow=line_glow, opacity=0.55), speed=speed * 0.5, taper=(0.05, 0.05))
                    if rim:
                        # the lit stretch of the edge: outward normal facing the light
                        d = np.gradient(a, axis=0); nrm = np.c_[d[:, 1], -d[:, 0]]
                        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
                        # make normals point outward (away from the silhouette's middle)
                        cx, cy = a.mean(0)
                        if np.mean(np.sum((a - (cx, cy)) * nrm, 1)) < 0: nrm = -nrm
                        lx, ly = light; ln = math.hypot(lx, ly); f = (nrm[:, 0] * lx + nrm[:, 1] * ly) / ln
                        on = f > 0.35
                        edges = np.diff(np.r_[0, on.astype(int), 0])
                        for i0, i1 in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
                            if i1 - i0 < 4: continue
                            seg = a[i0:i1] - nrm[i0:i1] * 0.9 * s
                            p.stroke(seg, Rigger(0.9 * s), Luminous(P["rim"], glow=0.12, opacity=0.8), speed=speed * 0.5, taper=(0.3, 0.3))
            tend = _end(p, name + "_line", t3)
        return max(tend, t3, t1)


def seated(x, gy, s=1.0, facing=1):
    """a cross-legged seated figure, hands on the knee, facing right (facing=1) or left (-1).
    x is the spine at the ground, gy the ground line. Matches Nachiketa's line drawing at s=1."""
    f = facing
    X = lambda dx: x + dx * f * s
    Y = lambda dy: gy + dy * s
    fig = Figure()
    fig.ellipse(X(4), Y(-94), 12.5 * s, 13.5 * s, 0.15 * f)                 # head
    fig.ellipse(X(-3), Y(-106), 6 * s, 4 * s, -0.5 * f)                      # top-knot
    fig.capsule((X(2), Y(-82)), (X(1), Y(-74)), 4.6 * s, 5.4 * s)            # neck
    fig.poly([(X(-10), Y(-74)), (X(14), Y(-74)), (X(19), Y(-56)), (X(16), Y(-30)),
              (X(12), Y(-8)), (X(-16), Y(-4)), (X(-19), Y(-28)), (X(-15), Y(-58))])   # torso with a slight lean
    fig.capsule((X(-11), Y(-70)), (X(-14), Y(-12)), 6.5 * s, 9 * s)          # back, rounded
    fig.capsule((X(12), Y(-70)), (X(20), Y(-44)), 5.2 * s, 4.6 * s)          # upper arm
    fig.capsule((X(20), Y(-44)), (X(42), Y(-20)), 4.4 * s, 3.6 * s)          # forearm to the knee
    fig.ellipse(X(46), Y(-18), 5 * s, 3.6 * s, 0.4 * f)                      # hand
    fig.capsule((X(-14), Y(-6)), (X(50), Y(-10)), 9.5 * s, 8 * s)            # far thigh
    fig.capsule((X(56), Y(-8)), (X(10), Y(-1)), 7.5 * s, 6 * s)              # crossed shin, near
    fig.ellipse(X(60), Y(-6), 6.5 * s, 4.2 * s, -0.2 * f)                    # knee / foot
    return fig


def standing(x, gy, s=1.0, facing=1, step=0.0, arm=0.0, knee=(0.0, 0.0)):
    """a standing figure (~150 logical px tall at s=1), facing right (1) or left (-1).
    step in [-1, 1] opens the stride (a walk cycle samples it); arm in [-1, 1] swings the near arm.
    knee = (near, far) flexion 0..1: the swinging leg folds, its foot lifts and trails behind.
    x is between the feet at the ground, gy the ground line."""
    f = facing
    X = lambda dx: x + dx * f * s
    Y = lambda dy: gy + dy * s
    fig = Figure()
    st = 16 * step; sw = 14 * arm
    fig.ellipse(X(2), Y(-140), 11 * s, 12.5 * s, 0.1 * f)                    # head
    fig.ellipse(X(-4), Y(-151), 5.5 * s, 3.6 * s, -0.5 * f)                  # top-knot
    fig.capsule((X(1), Y(-128)), (X(0), Y(-120)), 4.2 * s, 5 * s)            # neck
    fig.poly([(X(-13), Y(-120)), (X(13), Y(-120)), (X(15), Y(-100)), (X(11), Y(-76)),
              (X(11), Y(-68)), (X(-11), Y(-68)), (X(-11), Y(-78)), (X(-15), Y(-102))])  # chest + waist
    fig.capsule((X(-3), Y(-74)), (X(3), Y(-70)), 10 * s, 9.5 * s)            # hips

    def leg(hx, foot_x, k, r):
        # thigh swings to the knee; a bent knee comes forward and up, the shin folds back and the foot lifts
        kx, ky = hx + (foot_x - hx) * 0.5 + 6 * k, -34 + 3 * k
        ax, ay = foot_x - 13 * k, -4 - 12 * k
        fig.capsule((X(hx), Y(-66)), (X(kx), Y(ky)), r[0] * s, r[1] * s)
        fig.capsule((X(kx), Y(ky)), (X(ax), Y(ay)), r[2] * s, r[3] * s)
        fig.ellipse(X(ax + 5 - 2 * k), Y(ay + 2 + 1.5 * k), r[4] * s, r[5] * s, (0.15 + 0.9 * k) * f)  # toes drop as it lifts
    leg(-5, -3 - st * 1.4, knee[1], (7.5, 5.5, 5.2, 3.8, 7.0, 2.8))         # far leg first, behind
    leg(5, 4 + st * 1.4, knee[0], (7.8, 5.8, 5.4, 4.0, 7.5, 3.0))           # near leg
    fig.capsule((X(12), Y(-116)), (X(14 + sw * 0.5), Y(-90)), 5 * s, 4.2 * s)        # near upper arm
    fig.capsule((X(14 + sw * 0.5), Y(-90)), (X(13 + sw), Y(-66)), 4.2 * s, 3.4 * s)  # near forearm
    fig.ellipse(X(13 + sw * 1.05), Y(-61), 3.8 * s, 4.6 * s, 0)              # hand
    return fig


# ------------------------------------------------------------ v4: a dressed figure (face, dhoti, shawl)
SKIN = dict(shadow=(9, 8, 14), body=(26, 20, 26), lit=(200, 128, 78), rim=(255, 190, 120))
DHOTI = dict(shadow=(30, 18, 16), body=(78, 48, 34), lit=(214, 146, 82), rim=(255, 204, 140))
SHAWL = dict(shadow=(16, 12, 20), body=(36, 28, 38), lit=(176, 128, 96), rim=(255, 210, 160))
# v6.3: skin for a figure modelled region by region (a face next to a lit robe). SKIN's near-black body is the udbhava
# silhouette look; as one region among bright ones it reads as a dark hole for a face (Narada in Dhruva v6.3).
SKIN_LIT = dict(shadow=(82, 48, 36), body=(164, 104, 70), lit=(232, 168, 118), rim=(255, 214, 168))


def seated_dressed(x, gy, s=1.0, facing=1):
    """Nachiketa, seated, with a profile (brow, nose, lips, chin), a dhoti over the crossed legs and an
    uttariya (shawl) over the far shoulder, crossing the chest. Returns dict of Figures + fold paths."""
    f = facing
    X = lambda dx: x + dx * f * s
    Y = lambda dy: gy + dy * s
    body = seated(x, gy, s, facing)
    # profile: the face is drawn forward of the skull, so the head reads as a head and not a ball
    body.ellipse(X(9), Y(-90), 8.5 * s, 9.5 * s, 0.3 * f)                    # cheek and jaw
    body.capsule((X(15.5), Y(-99)), (X(18.6), Y(-93)), 2.2 * s, 1.6 * s)     # nose
    body.ellipse(X(15.5), Y(-88.5), 2.4 * s, 1.8 * s, 0.2 * f)               # lips
    body.ellipse(X(13), Y(-83.5), 3.6 * s, 3.0 * s, 0.1 * f)                 # chin
    body.ellipse(X(-6), Y(-92), 4.0 * s, 6.0 * s, 0.1 * f)                   # back of the skull
    dhoti = Figure()
    dhoti.poly([(X(-21), Y(-16)), (X(-4), Y(-22)), (X(22), Y(-24)), (X(46), Y(-22)), (X(60), Y(-17)),
                (X(69), Y(-8)), (X(64), Y(1)), (X(36), Y(3)), (X(6), Y(3)), (X(-20), Y(2)), (X(-24), Y(-6))])
    dhoti.capsule((X(-12), Y(-14)), (X(48), Y(-14)), 9.5 * s, 8.0 * s)      # the cloth rounds over the thighs
    shawl = Figure()
    shawl.poly([(X(-12), Y(-77)), (X(-3), Y(-78)), (X(-7), Y(-60)), (X(-12), Y(-38)), (X(-15), Y(-16)),
                (X(-25), Y(-13)), (X(-23), Y(-36)), (X(-19), Y(-60))])       # over the far shoulder, falling down the back
    shawl.capsule((X(9), Y(-75)), (X(-7), Y(-42)), 2.8 * s, 3.4 * s)        # a narrow fold across the chest
    arm = Figure()                                                          # the near arm rests on the dhoti
    arm.capsule((X(20), Y(-44)), (X(42), Y(-20)), 4.4 * s, 3.6 * s)
    arm.ellipse(X(46), Y(-18), 5 * s, 3.6 * s, 0.4 * f)
    folds = [  # a few fold lines, drawn after the cloth is modelled
        [(X(-14), Y(-12)), (X(8), Y(-17)), (X(30), Y(-18))], [(X(4), Y(-3)), (X(26), Y(-9)), (X(50), Y(-12))],
        [(X(24), Y(-14)), (X(27), Y(-4)), (X(29), Y(3))], [(X(40), Y(-6)), (X(54), Y(-10)), (X(64), Y(-6))],
        [(X(-10), Y(-70)), (X(-15), Y(-50)), (X(-19), Y(-24))], [(X(-6), Y(-62)), (X(-12), Y(-40)), (X(-15), Y(-18))],
    ]
    return dict(body=body, dhoti=dhoti, shawl=shawl, arm=arm, folds=folds, eye=(X(11.5), Y(-96.5)), brow=[(X(8), Y(-100.5)), (X(13), Y(-101))])


def paint_dressed(p, parts, t0, light=(1.0, 0.15), layer=None, speed=650, hands=16, seed=4):
    """paint the body, then the dhoti and the shawl over it, then folds and the eye. Returns the end time."""
    t = parts["body"].paint(p, t0, light=light, layer=layer, speed=speed, hands=hands, seed=seed, palette=SKIN)
    t = parts["dhoti"].paint(p, t - 0.6, light=light, layer=layer, speed=speed, hands=hands, seed=seed + 1, palette=DHOTI, line=False)
    t = parts["arm"].paint(p, t - 0.4, light=light, layer=layer, speed=speed, hands=hands, seed=seed + 3, palette=SKIN)
    t = parts["shawl"].paint(p, t - 0.5, light=light, layer=layer, speed=speed, hands=hands, seed=seed + 2, palette=SHAWL, line=False)
    nm = "dress_%d" % int(t0 * 100)
    with p.passage(nm, start=t - 0.3, hands=3, layer=layer):
        for fpth in parts["folds"]:
            p.stroke(R.catmull(np.array(fpth, float), 6), Rigger(0.7), Gouache((22, 14, 16), opacity=0.55, body=0.05), speed=120, taper=(0.4, 0.5))
        ex, ey = parts["eye"]
        p.stroke([(ex - 1.6, ey), (ex + 1.4, ey + 0.3)], Rigger(0.7), Gouache((6, 5, 8), opacity=0.9, body=0.0), speed=40)
        p.stroke(np.array(parts["brow"], float), Rigger(0.6), Luminous((255, 196, 140), glow=0.04, opacity=0.5), speed=60, taper=(0.3, 0.3))
    return _end(p, nm, t)
