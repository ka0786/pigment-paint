"""
pigment.shadow — a painted shadow theatre (v5).

Inspired by Andhra tholu bommalata: translucent dyed-leather puppets pressed against a cloth screen that a lamp
lights from behind. Our own take, the thing a performed painting can do that a puppet show cannot:

  * every puppet is *made* on screen: its ink outline is drawn, the bare hide is washed in, the dyes are brushed
    on in streaky sweeps, then the perforations are punched one by one and the lamp shines through each hole;
  * a puppet has a depth: far from the screen (near the lamp) its shadow is big, soft and colourless, and it
    sharpens into colour as it is pressed to the cloth — Death arrives as a shadow that comes into focus;
  * the screen can be the whole frame (a theatre) or a window inside a painting (a door that becomes a screen).

Light model: the cloth is lit from behind, L(x, y, t). Each piece of hide multiplies it by its transmittance
(dye colour x leather mottling); ink is near-opaque; a hole lets the raw lamp through and blooms.
Coordinates are logical (as in the rest of pigment); `scale` multiplies them inside.
"""
import math
import os as _os
import numpy as np
import cv2
from . import fast

f32 = np.float32
SS = 3                                  # supersampling when a hide is cut (anti-aliased edges)


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return x * x * (3 - 2 * x)


def catmull(pts, n=8, closed=True):
    pts = np.asarray(pts, float)
    P = np.vstack([pts[-1], pts, pts[0], pts[1]]) if closed else np.vstack([pts[0], pts, pts[-1]])
    out = []
    m = len(pts) if closed else len(pts) - 1
    for i in range(m):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed: out.append(pts[-1])
    return np.array(out)


def capsule(p0, p1, w0, w1, n=10):
    """a tapered limb from p0 to p1 (widths w0, w1), round at both ends"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0; L = np.hypot(*d) + 1e-9; u = d / L; nrm = np.array([-u[1], u[0]])
    a = math.atan2(u[1], u[0])
    pts = []
    for k in np.linspace(-math.pi / 2, math.pi / 2, n):
        pts.append(p1 + w1 / 2 * np.array([math.cos(a + k), math.sin(a + k)]))
    for k in np.linspace(math.pi / 2, 3 * math.pi / 2, n):
        pts.append(p0 + w0 / 2 * np.array([math.cos(a + k), math.sin(a + k)]))
    return np.array(pts)


def resample(poly, step, closed=False):
    poly = np.asarray(poly, float)
    if closed: poly = np.vstack([poly, poly[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    if d[-1] < 1e-6: return poly[:1]
    s = np.arange(step / 2, d[-1], step)
    return np.c_[np.interp(s, d, poly[:, 0]), np.interp(s, d, poly[:, 1])]


def _soft(a, sigma):
    """Gaussian blur; v6.2: wide blurs (a puppet far from the cloth) run on a reduced copy (4-16x fewer pixels)"""
    f = int(min(4, sigma // 4)) if _os.environ.get("PIGMENT_ACCEL", "1") != "0" else 1
    if f < 2 or min(a.shape[:2]) < 8 * f: return cv2.GaussianBlur(a, (0, 0), sigma)
    h, w = a.shape[:2]
    sm = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(sm, (0, 0), sigma / f), (w, h), interpolation=cv2.INTER_LINEAR)


# ======================================================================= a piece of hide
class Hide:
    """one cut piece of leather. poly: outline in the part's local logical coords (pivot at (0, 0)).
    dye: RGB 0-255, the colour the lamp shows through it. Decorations are added with the methods below."""

    def __init__(self, poly, dye, ink=2.0, holes_edge=None, seed=0, sweep=(0.35, 1.0)):
        self.poly = np.asarray(poly, float)
        self.dye = np.array(dye, f32) / 255
        self.ink = ink
        self.regions = []               # (poly, dye) painted over the base dye
        self.lines = []                 # (polyline, width, closed): ink drawn inside
        self.hole_rows = []             # (polyline, spacing, radius, closed)
        self.seed = seed; self.sweep = sweep
        if holes_edge:                  # a row of punched dots just inside the outline
            sp, r, inset = holes_edge
            self.hole_rows.append(("inset", inset, sp, r))

    def region(self, poly, dye):
        self.regions.append((np.asarray(poly, float), np.array(dye, f32) / 255)); return self

    def line(self, pts, width=1.2, closed=False):
        self.lines.append((np.asarray(pts, float), width, closed)); return self

    def holes(self, pts, spacing=5.0, r=1.1, closed=False):
        self.hole_rows.append((np.asarray(pts, float), spacing, r, closed)); return self

    # ------------------------------------------------------------- cut: build the sprite fields once
    def cut(self, s):
        P = self.poly
        pad = 4 + self.ink
        x0, y0 = P.min(0) - pad; x1, y1 = P.max(0) + pad
        self.org = np.array([x0, y0]); k = s * SS
        w, h = int(math.ceil((x1 - x0) * s)), int(math.ceil((y1 - y0) * s))
        self.size = (w, h); self.s = s
        def to(pts): return np.round((np.asarray(pts) - self.org) * k * 16).astype(np.int32)
        big = (h * SS, w * SS)
        def down(a): return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        m = np.zeros(big, np.uint8); cv2.fillPoly(m, [to(P)], 255, cv2.LINE_AA, 4)
        cov = down(m.astype(f32) / 255)
        # ink outline + its drawing order (arc length of the nearest outline sample)
        e = np.zeros(big, np.uint8)
        cv2.polylines(e, [to(P)], True, 255, max(1, int(self.ink * k)), cv2.LINE_AA, 4)
        edge = down(e.astype(f32) / 255) * np.clip(cov * 1.6, 0, 1)
        samp = resample(P, 0.6, closed=True)
        seeds = np.ones((h, w), np.uint8)
        ij = np.clip(np.round((samp - self.org) * s).astype(int), 0, [w - 1, h - 1])
        seeds[ij[:, 1], ij[:, 0]] = 0
        _, lab = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        order = np.zeros(lab.max() + 1, f32)
        zy, zx = np.nonzero(seeds == 0)
        idx = lab[zy, zx]
        # each label belongs to one seed pixel; map it to that seed's arc fraction
        frac = {}
        for n_, (px, py) in enumerate(ij): frac[(px, py)] = n_ / max(1, len(ij) - 1)
        for a, b, l in zip(zx, zy, idx): order[l] = frac.get((a, b), 0)
        self.arc = order[lab].astype(f32)
        # dye with regions and ink lines
        g = np.random.default_rng(self.seed)
        T = np.empty((h, w, 3), f32); T[:] = self.dye
        for poly, dye in self.regions:
            r = np.zeros(big, np.uint8); cv2.fillPoly(r, [to(poly)], 255, cv2.LINE_AA, 4)
            a = down(r.astype(f32) / 255)[..., None]
            T = T * (1 - a) + dye * a
        ink = np.zeros(big, np.uint8)
        for pts, wd, cl in self.lines:
            cv2.polylines(ink, [to(pts)], cl, 255, max(1, int(wd * k)), cv2.LINE_AA, 4)
        ink = down(ink.astype(f32) / 255)
        # leather: low-frequency mottling + fibre grain (multiplicative on transmittance)
        mot = cv2.resize(g.normal(0, 1, (max(2, h // 18), max(2, w // 18))).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC)
        fib = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(f32), (0, 0), 0.8)
        leather = np.clip(0.92 + 0.07 * mot + 0.035 * fib, 0.7, 1.08)[..., None]
        self.Td = np.clip(T * leather, 0, 1) * (1 - ink[..., None] * 0.93)
        self.Th = np.clip(np.array((0.80, 0.62, 0.40), f32) * leather * 0.85, 0, 1)   # the bare hide, before dye
        self.cov, self.edge = cov, edge
        # holes: discs with an order (0..1) along their rows
        hm = np.zeros((h, w), f32); ho = np.ones((h, w), f32) * 2
        rows = []
        for row in self.hole_rows:
            if isinstance(row[0], str):
                _, inset, sp, r = row
                c = P.mean(0)
                pts = resample(P, sp, closed=True)
                # move each point inward along the vector to the outline's centroid-normal
                Q = np.vstack([P, P[:1]]); dists = []
                pts2 = []
                for q in pts:
                    v = c - q; v /= (np.hypot(*v) + 1e-9); pts2.append(q + v * inset)
                rows.append((np.array(pts2), r))
            else:
                pts, sp, r, cl = row
                rows.append((resample(pts, sp, closed=cl), r))
        allpts = sum(len(p_) for p_, _ in rows); n_ = 0
        for pts, r in rows:
            for q in pts:
                cx, cy = (q - self.org) * s; rr = r * s
                X0, X1 = int(max(0, cx - rr - 2)), int(min(w, cx + rr + 3)); Y0, Y1 = int(max(0, cy - rr - 2)), int(min(h, cy + rr + 3))
                if X1 <= X0 or Y1 <= Y0: n_ += 1; continue
                yy, xx = np.mgrid[Y0:Y1, X0:X1]
                d = np.clip(rr + 0.5 - np.hypot(xx + 0.5 - cx, yy + 0.5 - cy), 0, 1).astype(f32)
                inside = cov[Y0:Y1, X0:X1] > 0.6
                d = d * inside
                sel = d > hm[Y0:Y1, X0:X1]
                hm[Y0:Y1, X0:X1] = np.maximum(hm[Y0:Y1, X0:X1], d)
                ho[Y0:Y1, X0:X1][sel] = n_ / max(1, allpts - 1)
                n_ += 1
        self.hm, self.ho = hm, ho
        # brush sweep for wash + dye: diagonal sweeps with bristle streaks
        ang = g.uniform(*self.sweep) if isinstance(self.sweep, tuple) else self.sweep
        yy, xx = np.mgrid[0:h, 0:w].astype(f32)
        u = (xx * math.cos(ang) + yy * math.sin(ang)); v = (-xx * math.sin(ang) + yy * math.cos(ang))
        u = (u - u.min()) / (np.ptp(u) + 1e-9)
        st = g.normal(0, 1, 64).astype(f32); st = np.convolve(st, np.ones(3) / 3, "same")
        vv = (v - v.min()) / (np.ptp(v) + 1e-9) * 63
        streak = np.interp(vv.ravel(), np.arange(64), st).reshape(h, w)
        self.F = np.clip(u * 0.82 + 0.09 * streak + 0.03 * cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(f32), (0, 0), 2), 0, 1)
        self.F = (self.F - self.F.min()) / (np.ptp(self.F) + 1e-9)
        self._cache = None
        return self

    def sprite(self, po, pw, pd, ph):
        """absorbance D (h, w, 3) and hole light E (h, w) at a reveal state (outline, wash, dye, holes; 0..1)"""
        key = (round(po, 3), round(pw, 3), round(pd, 3), round(ph, 3))
        if self._cache is not None and self._cache[0] == key: return self._cache[1], self._cache[2]
        full = key == (1.0, 1.0, 1.0, 1.0)
        aout = self.edge * (smooth(-0.02, 0.0, po * 1.02 - self.arc) if po < 1 else 1.0)
        win = self.cov * (smooth(0.0, 0.06, pw * 1.06 - self.F) if pw < 1 else 1.0)
        dye = (smooth(0.0, 0.08, pd * 1.08 - self.F) if pd < 1 else np.ones_like(self.F))[..., None]
        T = self.Th * (1 - dye) + self.Td * dye
        a = aout[..., None]
        D = a * 0.95 + (1 - a) * win[..., None] * (1 - T)
        if ph > 0:
            on = self.hm * smooth(-0.004, 0.0, ph - self.ho)
            fl = self.hm * np.exp(-np.clip((ph - self.ho) * 60, 0, 30)) * (self.ho < ph)     # a flash as it is punched
            D = D * (1 - on[..., None])
            E = on * 0.9 + fl * 2.0
        else:
            E = np.zeros_like(self.F)
        D = D.astype(f32); E = E.astype(f32)
        if full or ph > 0 or pd > 0: self._cache = (key, D, E)
        return D, E


# ======================================================================= a jointed puppet
class Puppet:
    """parts joined at pins. add(name, hide, parent=None, at=(x, y) in parent coords). The pose function
    pose(t) -> dict(x=, y=, rot=, depth=, flip=, scale=, <part>=angle_rad ...). Rods are drawn to `rods` parts."""

    def __init__(self, name, pose, reveal=None, rods=(), z=0):
        self.name, self.pose, self.parts, self.order = name, pose, {}, []
        self.reveal = reveal or {}       # part -> (t_outline, t_wash, t_dye, t_holes, durations...)
        self.rods = rods; self.z = z

    def add(self, name, hide, parent=None, at=(0, 0), pin=True):
        self.parts[name] = dict(h=hide, parent=parent, at=np.array(at, float), pin=pin); self.order.append(name)
        return self

    def made(self, t0, outline=0.9, wash=0.7, dye=1.1, holes=1.4, stagger=0.35, order=None):
        """reveal every part in turn from t0: the puppet is drawn, washed, dyed and punched on screen"""
        names = order or self.order
        t = t0
        for n in names:
            self.reveal[n] = (t, outline, t + outline * 0.6, wash, t + outline * 0.6 + wash * 0.7, dye,
                              t + outline * 0.6 + wash * 0.7 + dye * 0.8, holes)
            t += stagger
        return t + outline + wash + dye + holes

    def state(self, n, t):
        r = self.reveal.get(n)
        if r is None: return 1.0, 1.0, 1.0, 1.0
        to, do, tw, dw, td, dd, th, dh = r
        c = lambda a, d: float(min(1.0, max(0.0, (t - a) / d)))
        return c(to, do), c(tw, dw), c(td, dd), c(th, dh)

    def transforms(self, t):
        P = self.pose(t)
        fl = -1.0 if P.get("flip") else 1.0; sc = P.get("scale", 1.0)
        R0 = P.get("rot", 0.0)
        sx = P.get("sx", 1.0)                          # horizontal squash (a hide turning on its rod)
        root = np.array([[sc * sx * fl * math.cos(R0), -sc * math.sin(R0), P["x"]],
                         [sc * sx * fl * math.sin(R0), sc * math.cos(R0), P["y"]], [0, 0, 1.0]])
        M = {}
        def get(n):                                    # parents first, whatever the drawing order
            if n in M: return M[n]
            p = self.parts[n]; a = P.get(n, 0.0)
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            Tr = np.array([[1, 0, p["at"][0]], [0, 1, p["at"][1]], [0, 0, 1.0]])
            M[n] = (get(p["parent"]) if p["parent"] else root) @ Tr @ R
            return M[n]
        for n in self.order: get(n)
        return M, P


# ======================================================================= the screen
class Stage:
    """a backlit cloth screen. rect: (x0, y0, x1, y1) logical, the part of the frame the stage renders.
    lamp: (x, y) logical, the hotspot behind the cloth. mask: optional polygon (logical) the screen fills."""

    def __init__(self, W, H, scale=2, rect=None, lamp=(760, 300), lamp_col=(255, 196, 120), spread=520,
                 ambient=0.10, floor=None, seed=11, vignette=0.75, mask=None, flicker=0.035):
        self.W, self.H, self.s = W, H, scale
        self.rect = rect or (0, 0, W, H)
        x0, y0, x1, y1 = self.rect
        self.ox, self.oy = x0, y0
        w, h = int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))
        self.w, self.h = w, h
        g = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:h, 0:w].astype(f32)
        X = xx / scale + x0; Y = yy / scale + y0
        lx, ly = lamp
        r2 = ((X - lx) ** 2 + ((Y - ly) * 1.15) ** 2) / (spread ** 2)
        hot = np.exp(-r2 * 1.4) * 1.0 + np.exp(-r2 * 4.5) * 0.22        # broad glow + a hotter core
        # cloth: a fine weave, slow stains, and darker seams where the cloth was stitched
        weave = 1 + 0.025 * (np.sin(xx * 2.1) * np.sin(yy * 2.3)) + 0.02 * cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(f32), (0, 0), 0.7)
        st = cv2.resize(g.normal(0, 1, (max(2, h // 160), max(2, w // 160))).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC)
        stain = 1 + 0.035 * st
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        vig = np.clip(1 - vignette * (((X - cx) / (x1 - x0)) ** 2 + ((Y - cy) / (y1 - y0)) ** 2) * 1.6, 0.05, 1)
        self.base = (np.clip(hot + ambient, 0, 2) * vig * weave * stain).astype(f32)
        self.col = np.array(lamp_col, f32) / 255
        self.floor = floor
        if floor is not None:                       # the dark ledge the puppets stand on
            fy = (floor - y0) * scale
            self.base *= (1 - 0.92 * smooth(fy - 3, fy + 3, yy)).astype(f32)
        self.mask = None
        if mask is not None:
            m = np.zeros((h * 4, w * 4), np.uint8)
            pts = np.round((np.asarray(mask) - [x0, y0]) * scale * 4 * 16).astype(np.int32)
            cv2.fillPoly(m, [pts], 255, cv2.LINE_AA, 4)
            self.mask = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(f32) / 255
        self.puppets = []
        self.fl_seed = g.uniform(0, 100, 4); self.flicker = flicker
        self.light_curve = None                    # t -> overall lamp level
        self.grain = np.clip(g.normal(0, 1.1, (h, w)), -5, 5).astype(f32)

    def add(self, pup):
        for p in pup.parts.values(): p["h"].cut(self.s)
        self.puppets.append(pup); self.puppets.sort(key=lambda q: q.z)
        return pup

    def lamp(self, t):
        a, b, c, d = self.fl_seed
        f = 1 + self.flicker * (0.6 * math.sin(t * 7.1 + a) + 0.3 * math.sin(t * 13.7 + b) + 0.25 * math.sin(t * 3.3 + c))
        return f * (self.light_curve(t) if self.light_curve else 1.0)

    def _puppet(self, pup, t):
        """screen-space absorbance + hole light of one puppet in its bbox; depth blur applied"""
        M, P = pup.transforms(t)
        s = self.s; depth = float(P.get("depth", 0.0)); op = float(P.get("opacity", 1.0))
        if op <= 0.002: return None
        items = []
        bx0 = by0 = 1e9; bx1 = by1 = -1e9
        for n in pup.order:
            hd = pup.parts[n]["h"]; st = pup.state(n, t)
            if st[0] <= 0 and st[1] <= 0: continue
            w, h = hd.size
            # sprite px -> local logical: q = org + px / s ; -> screen px: (M q - rect0) * s
            A = np.array([[1 / s, 0, hd.org[0]], [0, 1 / s, hd.org[1]], [0, 0, 1.0]])
            S = np.array([[s, 0, -self.ox * s], [0, s, -self.oy * s], [0, 0, 1.0]])
            Mx = S @ M[n] @ A
            cs = Mx @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1.0]])
            bx0 = min(bx0, cs[0].min()); bx1 = max(bx1, cs[0].max()); by0 = min(by0, cs[1].min()); by1 = max(by1, cs[1].max())
            items.append((hd, st, Mx, (cs[0].min(), cs[0].max(), cs[1].min(), cs[1].max())))
        if not items: return None
        rods = []
        for (pn, (rx, ry), dx) in pup.rods:            # a rod from a point on a part, down past the ledge
            if pup.state(pn, t)[1] <= 0.3: continue      # rods arrive once their hide is washed in
            q = (np.array([[s, 0, -self.ox * s], [0, s, -self.oy * s], [0, 0, 1.0]]) @ M[pn] @ np.array([rx, ry, 1.0]))
            wx = q[0] / s + self.ox
            e = np.array([(wx + dx * (1 if not P.get("flip") else -1) - self.ox) * s, (self.oy + self.h / s + 40 - self.oy) * s])
            rods.append((q[:2], e))
            bx0 = min(bx0, q[0], e[0]); bx1 = max(bx1, q[0], e[0]); by0 = min(by0, q[1], e[1]); by1 = max(by1, q[1], e[1])
        blur = depth * 14 * s
        pad = int(3 * blur + 4)
        X0, Y0 = max(0, int(bx0) - pad), max(0, int(by0) - pad)
        X1, Y1 = min(self.w, int(bx1) + pad + 2), min(self.h, int(by1) + pad + 2)
        if X1 <= X0 or Y1 <= Y0: return None
        bw, bh = X1 - X0, Y1 - Y0
        keep = np.ones((bh, bw, 3), f32); E = np.zeros((bh, bw), f32)
        for hd, st, Mx, (cx0, cx1, cy0, cy1) in items:       # each hide warps into its own small rectangle
            D, Eh = hd.sprite(*st)
            u0, u1 = max(X0, int(cx0) - 1), min(X1, int(math.ceil(cx1)) + 2)
            v0, v1 = max(Y0, int(cy0) - 1), min(Y1, int(math.ceil(cy1)) + 2)
            if u1 <= u0 or v1 <= v0: continue
            Mb = (np.array([[1, 0, -u0], [0, 1, -v0], [0, 0, 1.0]]) @ Mx)[:2].astype(np.float32)
            Dw = cv2.warpAffine(D, Mb, (u1 - u0, v1 - v0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sl = (slice(v0 - Y0, v1 - Y0), slice(u0 - X0, u1 - X0))
            keep[sl] *= (1 - Dw)
            if E.any() and not Eh.any(): E[sl] *= (1 - Dw.max(-1))
            if Eh.any():
                Ew = cv2.warpAffine(Eh, Mb, (u1 - u0, v1 - v0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                E[sl] = np.maximum(E[sl] * (1 - Dw.max(-1)), Ew)
        if rods:
            r = np.zeros((bh, bw), np.uint8)
            for q, e in rods:
                cv2.line(r, (int((q[0] - X0) * 16), int((q[1] - Y0) * 16)), (int((e[0] - X0) * 16), int((e[1] - Y0) * 16)),
                         255, max(1, int(0.8 * s)), cv2.LINE_AA, 4)
            rr = cv2.GaussianBlur(r.astype(f32) / 255, (0, 0), 0.5 + 0.6 * s) * 0.45
            keep *= (1 - rr[..., None])
        D = 1 - keep
        if depth > 0.01:                               # far from the cloth: soft, grey, a little paler
            k = min(1.0, depth)
            gD = D.mean(-1, keepdims=True)
            D = D * (1 - k) + gD * k
            D = _soft(D, blur) * (1 - 0.25 * k)
            if E.any(): E = _soft(E, blur) * (1 - k) ** 2
        if op < 1: D = D * op; E = E * op
        return (Y0, Y1, X0, X1), D, E

    def render(self, t):
        """linear RGB of the lit screen (h, w, 3) and its hole light"""
        lv = self.lamp(t)
        keep = np.ones((self.h, self.w, 3), f32); E = np.zeros((self.h, self.w), f32)
        for pup in self.puppets:
            r = self._puppet(pup, t)
            if r is None: continue
            (Y0, Y1, X0, X1), D, Eh = r
            keep[Y0:Y1, X0:X1] *= (1 - D)
            if Eh.any(): E[Y0:Y1, X0:X1] = np.maximum(E[Y0:Y1, X0:X1] * (1 - D.max(-1)), Eh)
        if not hasattr(self, "_L0"): self._L0 = (self.base[..., None] * self.col).astype(f32)
        L = self._L0 * f32(lv)
        out = L * keep
        if E.any():
            hl = E[..., None] * L * f32(1.3)
            w2, h2 = self.w // 2, self.h // 2
            h2_ = cv2.resize(hl, (w2, h2), interpolation=cv2.INTER_AREA)
            b1 = cv2.GaussianBlur(h2_, (0, 0), 1.0 * self.s)
            h8 = cv2.resize(h2_, (self.w // 8, self.h // 8), interpolation=cv2.INTER_AREA)
            b2 = cv2.resize(cv2.GaussianBlur(h8, (0, 0), 1.75 * self.s), (w2, h2), interpolation=cv2.INTER_LINEAR)
            out = out + hl + cv2.resize(b1 * f32(0.9) + b2 * f32(2.0), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        # the lamp also blooms softly through the cloth
        sm = cv2.resize(np.maximum(out - 0.9, 0), (max(1, self.w // 8), max(1, self.h // 8)), interpolation=cv2.INTER_AREA)
        out = out + cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3), (self.w, self.h), interpolation=cv2.INTER_LINEAR) * f32(0.6)
        return out.astype(f32)

    def image(self, t, white=1.2):
        X = np.ascontiguousarray(self.render(t))
        im = np.empty((self.h, self.w, 3), np.uint8)
        fast.tonemap(X, self.grain, im, f32(white))
        return im

    # ------------------------------------------------------------- hooks into a Painter
    def full_frame(self, painter, opacity=lambda t: 1.0):
        """the stage is the whole frame; anything the painter paints (luminous lines on black paper) is
        screen-blended over it, and the painter's type sits on top"""
        def fn(im, t, cam):
            o = opacity(t)
            st = self.image(t)
            if (st.shape[0], st.shape[1]) != im.shape[:2]: st = cv2.resize(st, (im.shape[1], im.shape[0]))
            if o < 1: st = (st.astype(f32) * o).astype(np.uint8)
            a = im.astype(np.uint16); b = st.astype(np.uint16)
            return (255 - ((255 - a) * (255 - b) + 127) // 255).astype(np.uint8)
        painter.overlay(fn); return fn

    def window(self, painter, opacity, spill=0.55, unroll=None):
        """the stage fills `mask` inside the painting (e.g. a door). opacity(t) 0..1. The screen's light also
        spills softly onto the painting around it."""
        def fn(im, t, cam):
            o = float(opacity(t))
            if o <= 0.002: return im
            z, cx0, cy0 = cam
            st = self.image(t).astype(f32) / 255
            m = (self.mask if self.mask is not None else np.ones((self.h, self.w), f32))
            if unroll is not None:                     # the cloth falls from the top of the frame, a ragged lit edge
                u = float(unroll(t))
                if u <= 0.001: return im
                if u < 0.999:
                    if not hasattr(self, "_rag"):
                        g = np.random.default_rng(9)
                        rag = np.convolve(g.normal(0, 1, self.w + 40), np.ones(25) / 25, "same")[20:20 + self.w]
                        self._rag = (rag / (np.abs(rag).max() + 1e-9)).astype(f32)
                    edge = u * (self.h + 30 * self.s) - 15 * self.s + self._rag * 6 * self.s
                    yy = np.arange(self.h, dtype=f32)[:, None]
                    m = m * np.clip((edge[None, :] - yy) / (3 * self.s), 0, 1)
            H, W = im.shape[:2]
            # stage px -> screen px through the camera: (ox*s + u - cx0) * z
            Mx = np.array([[z, 0, (self.ox * self.s - cx0) * z], [0, z, (self.oy * self.s - cy0) * z]], np.float32)
            cs = Mx @ np.array([[0, self.w, 0, self.w], [0, 0, self.h, self.h], [1, 1, 1, 1.0]], np.float32)
            pad = int(40 * self.s * z)
            X0, X1 = max(0, int(cs[0].min()) - pad), min(W, int(cs[0].max()) + pad)
            Y0, Y1 = max(0, int(cs[1].min()) - pad), min(H, int(cs[1].max()) + pad)
            if X1 <= X0 or Y1 <= Y0: return im
            Mb = Mx.copy(); Mb[0, 2] -= X0; Mb[1, 2] -= Y0
            bw, bh = X1 - X0, Y1 - Y0
            sw = cv2.warpAffine(st, Mb, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            mw = cv2.warpAffine(m, Mb, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None] * f32(o)
            base = im[Y0:Y1, X0:X1].astype(f32) / 255
            glow = cv2.GaussianBlur(sw * mw, (0, 0), 14 * self.s * z) * f32(spill * o)
            out = base * (1 - mw) + sw * mw
            out = 1 - (1 - out) * (1 - glow)            # light spills onto the painting around the door
            im = im.copy(); im[Y0:Y1, X0:X1] = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
            return im
        painter.overlay(fn); return fn


import os as _os
if _os.environ.get("PIGMENT_ACCEL", "1") != "0":          # v6.2: the screen without full-frame numpy passes
    from . import stagefast as _sf
    _sf.install(Stage)
