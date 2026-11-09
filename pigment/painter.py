"""
pigment.painter — the hand and the process.

  Stroke     a path performed with one brush and one medium: pressure in/out, ink load
             running dry, dry-brush skipping on paper tooth, hand wobble, slowing on curves.
  Painter    collects strokes into PASSAGES (sketch, block-in, form, detail, highlight, glaze).
             Each passage has its own number of hands; strokes keep the order you give them
             (big to small, dark to light) and hands must travel between strokes.
  render     performs the painting in time, with the wet layer drying, a moving light that
             rakes the impasto and gold, glow, and a slow camera.
"""
import math, os, subprocess, threading, queue
import cv2
from contextlib import contextmanager
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from . import fast

f32 = np.float32
RIBBONS = True          # v3.1: strokes are continuous ribbons (set False for the old dab chain)
RIBBON_GAIN = 4.0       # additive media (light, glow, ink) match the old dab chain's strength


def smoothstep(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def ease(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)


def _slices(H, W, x, y, R):
    xi, yi = int(round(x)), int(round(y))
    x0, y0 = xi - R, yi - R
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, xi + R + 1), min(H, yi + R + 1)
    if cx0 >= cx1 or cy0 >= cy1: return None
    return slice(cy0, cy1), slice(cx0, cx1), slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0)


class Stroke:
    def __init__(self, path, brush, medium, rng, size=None, radii=None, taper=(0.1, 0.3), end_p=0.2,
                 load=1.0, dry=0.3, drybrush=0.0, wobble=0.5, spacing=0.28):
        pts = np.asarray(path, float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.r_[0, np.cumsum(seg)]; L = max(cum[-1], 1e-3)
        size = size or brush.size
        rr = np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(radii)), radii) if radii is not None \
            else np.full(len(pts), float(size))
        a, b = taper
        # dabs spaced by the LOCAL radius: thin tapered tips get dense dabs, the fat belly sparse ones
        sf = np.linspace(0, L, max(2, min(20000, int(L / 0.25) + 1)))
        uf = sf / L
        pf = np.maximum(smoothstep(0, max(a, 1e-3), uf) * (1 - (1 - end_p) * smoothstep(1 - max(b, 1e-3), 1, uf)), 0.12)
        rf = np.interp(sf, cum, rr) * pf
        dens = 1.0 / np.maximum(0.5, spacing * np.maximum(0.6, rf))
        cd = np.r_[0, np.cumsum((dens[1:] + dens[:-1]) * 0.5 * np.diff(sf))]
        n = max(2, min(4000, int(math.ceil(cd[-1])) + 1))
        s = np.interp(np.linspace(0, cd[-1], n), cd, sf)
        c = np.c_[np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])]
        r = np.interp(s, cum, rr)
        tan = np.gradient(c, axis=0); tan /= (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9)
        nor = np.c_[-tan[:, 1], tan[:, 0]]
        knots = rng.random(int(n / 30) + 3)
        wob = (np.interp(np.arange(n) / 30, np.arange(len(knots)), knots) - 0.5) * 2 * wobble
        self.c = c + nor * wob[:, None]
        u = s / L
        press = smoothstep(0, max(a, 1e-3), u) * (1 - (1 - end_p) * smoothstep(1 - max(b, 1e-3), 1, u))
        self.r = r * np.maximum(press, 0.12)
        self.ang = np.arctan2(tan[:, 1], tan[:, 0])
        self.load = np.clip(load * (1 - dry * u), 0.02, 1)
        self.brush, self.medium, self.drybrush = brush, medium, drybrush
        self.n, self.L = n, L
        self.flow = np.clip(np.gradient(s) / (0.25 * np.maximum(self.r, 0.5)), 0.02, 1.0)
        d = np.diff(self.ang)
        curv = np.abs(np.angle(np.exp(1j * d))) if n > 2 else np.zeros(max(0, n - 2))
        cost = 1 + 5 * np.r_[0, curv][: n - 1]
        cc = np.r_[0, np.cumsum(cost)]; self.cost = cc / cc[-1]
        self.t0, self.dur, self.last = 0.0, 1.0, -1
        self.start, self.end = self.c[0], self.c[-1]

    def idx(self, t):
        p = ease((t - self.t0) / self.dur)
        return self.n - 1 if p >= 1 else int(np.searchsorted(self.cost, p, side="right")) - 1

    def use_ribbon(self):
        """continuous ribbon for real strokes; dabs for dots, pads and textured brushes (fan, sponge, knife)"""
        if not getattr(self.brush, "ribbon", True) or not RIBBONS: return False
        return self.L > 2.0 * float(self.r.max())

    def _ribbon_prep(self, cv):
        r = np.maximum(0.6, self.r); R = float(r.max()) + 3
        y0 = max(0, int(self.c[:, 1].min() - R)); y1 = min(cv.H, int(self.c[:, 1].max() + R) + 2)
        x0 = max(0, int(self.c[:, 0].min() - R)); x1 = min(cv.W, int(self.c[:, 0].max() + R) + 2)
        self._M = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), f32); self._Mo = (y0, x0)
        self._HB = np.zeros((3,) + self._M.shape, f32)
        self._rc = (np.ascontiguousarray(self.c[:, 0]), np.ascontiguousarray(self.c[:, 1]), r.astype(np.float64), self.load.astype(np.float64))
        rm = float(np.median(r))
        nb = int(min(1024, max(64, 2 * rm * 1.1 / 0.35)))
        self._br = np.ascontiguousarray(self.brush.br(np.linspace(-rm, rm, nb) * 1.1), dtype=np.float64)

    def _bank(self):
        """the stroke's dab stamps, packed once for the compiled kernel"""
        r = np.maximum(0.6, self.r)
        rk = np.round(r * 4) / 4
        ak = np.round((self.ang % math.pi) / math.pi * 24).astype(np.int64) % 24
        code = np.round(rk * 4).astype(np.int64) * 32 + ak
        uq, du = np.unique(code, return_inverse=True)
        st = [self.brush.stamp((c // 32) / 4, (c % 32) / 24 * math.pi) for c in uq]
        Rm = max(s[2] for s in st); S = 2 * Rm + 1
        bm = np.zeros((len(st), S, S), f32); bh = np.zeros((len(st), S, S), f32)
        for i, (m, hm, R) in enumerate(st):
            bm[i, :2 * R + 1, :2 * R + 1] = m; bh[i, :2 * R + 1, :2 * R + 1] = hm
        self._kb = (np.ascontiguousarray(self.c[:, 0]), np.ascontiguousarray(self.c[:, 1]), du.astype(np.int64), bm, bh,
                    np.array([s[2] for s in st], np.int64), self.load.astype(np.float64), self.flow.astype(np.float64))

    def paint(self, cv, t):
        if t < self.t0 or self.last >= self.n - 1: return False
        j = self.idx(t)
        lay = getattr(self, "layer", None)
        tg = cv if lay is None else cv.layer(lay)       # the sheet this stroke paints on
        med, wet = self.medium, self.medium.wet
        if j <= self.last:
            return True
        kp = None if wet else med.kern()
        if kp is not None and fast.HAVE_NUMBA and self.use_ribbon():
            if getattr(self, "_M", None) is None: self._ribbon_prep(cv)
            kind, op, body, pick, gloss, glow, strength = kp
            i0, i1 = max(0, self.last), j            # segments: point i -> i+1
            if i1 > i0:
                box = fast.lay_ribbon(kind, i0, i1, self._rc[0], self._rc[1], self._rc[2], self._rc[3], self._br,
                                      float(self.brush.streak), float(self.brush.soft), self._M, self._HB, self._Mo[0], self._Mo[1],
                                      tg.C, tg.A, tg.Hh, tg.G, tg.E, tg.D, cv.tooth, med.color, med.K,
                                      op, body, pick, gloss, glow, strength, float(self.drybrush),
                                      bool(getattr(med, "km", True)), float(RIBBON_GAIN))
                if box[0] >= 0: tg.mark(*box)
        elif kp is not None and fast.HAVE_NUMBA:
            if getattr(self, "_kb", None) is None: self._bank()
            cx, cy, du, bm, bh, bR, load, flow = self._kb
            kind, op, body, pick, gloss, glow, strength = kp
            box = fast.lay_dabs(kind, self.last + 1, j + 1, cx, cy, du, bm, bh, bR, load, flow,
                                tg.C, tg.A, tg.Hh, tg.G, tg.E, tg.D, cv.tooth, med.color, med.K,
                                op, body, pick, gloss, glow, strength, float(self.drybrush))
            if box[0] >= 0: tg.mark(*box)
        else:
            H, W = (cv.water.shape if wet else (cv.H, cv.W))
            sc = 0.5 if wet else 1.0
            for k in range(self.last + 1, j + 1):
                m, hm, R = self.brush.stamp(self.r[k] * sc, self.ang[k])
                sl = _slices(H, W, self.c[k, 0] * sc, self.c[k, 1] * sc, R)
                if sl is None: continue
                sy, sx, my, mx = sl
                mm = m[my, mx]
                ld = self.load[k]
                if self.drybrush > 0 and not wet:
                    gate = np.clip((cv.tooth[sy, sx] - (1 - ld) * self.drybrush) / 0.15, 0, 1)
                    mm = mm * gate
                med.apply(tg, sy, sx, mm, hm[my, mx], ld, self.flow[k])
                if not wet: tg.mark(sy.start, sy.stop, sx.start, sx.stop)
        cv.dyed()
        self.last = j
        if self.last >= self.n - 1: self._kb = None; self._M = None; self._HB = None     # free the packed stamps / coverage
        return True


class Fill:
    """v6.2: a smooth graded ground (a sky) laid in as one performed sweep: a soft, ragged, streaky front moves
    across the rect over `dur` and leaves an exact, even gradient behind it (no overlapping brush rows, so no
    blotches or bands). Behaves like a Stroke for the scheduler, the renderer and fades."""
    fixed = None

    def __init__(self, cv, rect, colors, dur=2.5, curve=1.0, opacity=1.0, edge=60.0, streak=0.35, direction="down",
                 variation=0.0, seed=0, layer=None):
        s = cv.s
        x0, y0, x1, y1 = [int(round(v * s)) for v in rect]
        self.box = (max(0, y0), min(cv.H, y1), max(0, x0), min(cv.W, x1))
        self.rect = (x0, y0, x1, y1); self.cols = np.array(colors, f32) / 255
        self.curve, self.op, self.edge, self.streak = float(curve), float(opacity), float(edge) * s, float(streak)
        self.dir, self.var, self.seed, self.layer = direction, float(variation), int(seed), layer
        self.dur = max(0.05, float(dur)); self.t0 = 0.0; self.n = 2; self.last = -1
        cx, cy = (x0 + x1) / 2 / s, (y0 + y1) / 2 / s
        self.start = self.end = np.array([cx, cy]) * s
        self.L = float(max(x1 - x0, y1 - y0)); self._a = None
        self.c = np.array([[x0, cy * s], [x1, cy * s]], float); self.r = np.array([1.0])   # for fades that target the passage
        self.rect_mask = self.box

    def _prep(self):
        y0, y1, x0, x1 = self.box; h, w = y1 - y0, x1 - x0
        g = np.random.default_rng(self.seed)
        ry0, ry1 = self.rect[1], self.rect[3]
        k = np.clip((np.arange(y0, y1, dtype=f32) - ry0) / max(1, ry1 - ry0), 0, 1) ** self.curve      # 0 top .. 1 bottom
        nst = len(self.cols); pos = k * (nst - 1); i = np.minimum(nst - 2, pos.astype(int)); f = (pos - i)[:, None]
        rows = self.cols[i] * (1 - f) + self.cols[i + 1] * f
        col = np.repeat(rows[:, None, :], w, axis=1)
        if self.var > 0:                                     # a very low-frequency breath across the sky (no blotches)
            nz = cv2.resize(g.normal(0, 1, (4, 6)).astype(f32), (w, h), interpolation=cv2.INTER_CUBIC)
            col = col * (1 + self.var * 0.08 * nz[..., None])
        self._col = np.clip(col, 0, 1).astype(f32)
        along = w if self.dir in ("down", "up") else h        # ragged front + bristle streaks, only inside the moving edge
        rag = np.convolve(g.normal(0, 1, along + 64), np.ones(48) / 48, "same")[32:32 + along]
        self._rag = (rag / (np.abs(rag).max() + 1e-9) * 0.35 * self.edge).astype(f32)
        sx_, sy_ = (2.0, 6.0) if self.dir in ("down", "up") else (6.0, 2.0)
        st = cv2.GaussianBlur(g.normal(0, 1, (max(8, h // 3), max(8, w // 3))).astype(f32), (0, 0), sigmaX=sx_, sigmaY=sy_)
        st = cv2.resize(st, (w, h), interpolation=cv2.INTER_LINEAR)
        self._st = (st / (np.abs(st).max() + 1e-9) * self.streak * self.edge * 0.5).astype(f32)
        self._a = np.zeros((h, w), f32)

    def paint(self, cv, t):
        if t < self.t0 or self.last >= self.n - 1: return False
        if self._a is None: self._prep()
        p = ease((t - self.t0) / self.dur)
        y0, y1, x0, x1 = self.box; h, w = y1 - y0, x1 - x0
        if h <= 0 or w <= 0: self.last = 1; return False
        e = self.edge; span = (h if self.dir in ("down", "up") else w) + 2 * e
        front = -e + p * (span + e)                           # distance the sweep has travelled into the rect (px)
        if self.dir in ("down", "up"):
            yy = np.arange(h, dtype=f32)[:, None] if self.dir == "down" else (h - 1 - np.arange(h, dtype=f32))[:, None]
            d = front - yy + self._rag[None, :] + self._st
        else:
            xx = np.arange(w, dtype=f32)[None, :] if self.dir == "right" else (w - 1 - np.arange(w, dtype=f32))[None, :]
            d = front - xx + self._rag[:, None] + self._st
        at = np.clip(d / e, 0, 1) * f32(self.op) if p < 1 else np.full((h, w), f32(self.op))
        inc = at - self._a
        m = inc > 1e-5
        if m.any():
            dd = np.where(m, inc / np.maximum(1e-6, 1 - self._a), 0).astype(f32)
            tg = cv if self.layer is None else cv.layer(self.layer)
            ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
            a0, a1, b0, b1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
            sl = (slice(y0 + a0, y0 + a1), slice(x0 + b0, x0 + b1)); dl = dd[a0:a1, b0:b1]
            tg.C[sl] += (self._col[a0:a1, b0:b1] - tg.C[sl]) * dl[..., None]
            tg.A[sl] += (1 - tg.A[sl]) * dl
            self._a = np.maximum(self._a, at)
            tg.mark(y0 + a0, y0 + a1, x0 + b0, x0 + b1); cv.dyed()
        if p >= 1: self.last = 1; self._a = self._col = self._st = None
        return True


def _plane_written(cv, layer, plane):
    """v6.3: tell the accelerated compositor that a sheet's plane was written directly (it skips planes never written)"""
    try:
        from . import accel as AX
        f = AX._flags(cv); i = cv.names().index(layer if layer is not None else "base")
        f[AX.PLANES.index(plane), i] = True
    except Exception:
        pass


class Glow:
    """v6.3: a soft radial light (a halo, a discus glow, the light around a god) with a continuous falloff: no rings,
    no hard inner edge. Painting several Mop circles of different radii gave a bullseye of bands; this writes the
    emitted light of one smooth profile over `dur` (it swells in from the centre). Behaves like a Stroke for the
    scheduler, the renderer and fades.
      profile "soft"  (1 + 3 (d/r)^2)^-1.4, faded smoothly to zero by 2.6 r (a halo with a bright heart)
              "gauss" exp(-2.2 (d/r)^2)
              "ring"  a gaussian band of width `width` centred on r (smooth on both sides)
    ry makes it an ellipse; `hole` (0..1) dims the very centre (a halo behind a head)."""
    fixed = None

    def __init__(self, cv, center, r, color, intensity=0.5, ry=None, profile="soft", width=None, hole=0.0, dur=1.5,
                 layer=None, reach=2.6):
        s = cv.s; self.s = s
        self.cx, self.cy = float(center[0]) * s, float(center[1]) * s
        self.rx, self.ry = float(r) * s, float(ry if ry is not None else r) * s
        self.col = np.array(color, f32) / 255 * f32(intensity); self.profile = profile
        self.width = float(width if width is not None else r * 0.35) * s; self.hole = float(hole)
        ext = reach if profile != "ring" else 1.0 + 3.0 * self.width / max(1.0, min(self.rx, self.ry))
        R = max(self.rx, self.ry) * ext
        self.box = (max(0, int(self.cy - R * self.ry / max(self.rx, self.ry)) - 2), min(cv.H, int(self.cy + R * self.ry / max(self.rx, self.ry)) + 3),
                    max(0, int(self.cx - R * self.rx / max(self.rx, self.ry)) - 2), min(cv.W, int(self.cx + R * self.rx / max(self.rx, self.ry)) + 3))
        self.reach = ext
        self.layer = layer; self.dur = max(0.05, float(dur)); self.t0 = 0.0; self.n = 2; self.last = -1
        self.start = self.end = np.array([self.cx, self.cy]); self.L = 1.0; self._p = None; self._cur = 0.0
        self.c = np.array([[self.cx, self.cy], [self.cx + 1, self.cy]]); self.r = np.array([max(self.rx, self.ry) * 0.5 / s])
        self.rect_mask = self.box

    def _prep(self):
        y0, y1, x0, x1 = self.box
        Y, X = np.mgrid[y0:y1, x0:x1].astype(f32)
        d = np.sqrt(((X - self.cx) / max(1.0, self.rx)) ** 2 + ((Y - self.cy) / max(1.0, self.ry)) ** 2)
        if self.profile == "gauss": pr = np.exp(-2.2 * d * d)
        elif self.profile == "ring":
            rr = np.sqrt(((X - self.cx) * self.ry / max(1.0, self.rx)) ** 2 + (Y - self.cy) ** 2)   # in ry pixels
            pr = np.exp(-0.5 * ((rr - self.ry) / max(1.0, self.width * self.ry / max(self.rx, self.ry))) ** 2)
        else: pr = (1 + 3.0 * d * d) ** -1.4
        u = np.clip(d / self.reach, 0, 1); pr = pr * (1 - u * u * (3 - 2 * u))      # smooth to zero at the reach: no edge
        if self.hole > 0: pr = pr * (1 - self.hole * np.exp(-(d / 0.55) ** 2))
        self._p = pr.astype(f32)

    def paint(self, cv, t):
        if t < self.t0 or self.last >= self.n - 1: return False
        if self._p is None: self._prep()
        k = ease(min(1.0, (t - self.t0) / self.dur))
        if k - self._cur > 1e-4 or k >= 1:
            y0, y1, x0, x1 = self.box
            tg = cv if self.layer is None else cv.layer(self.layer)
            tg.E[y0:y1, x0:x1] += self._p[..., None] * self.col * f32(k - self._cur)
            self._cur = k; tg.mark(y0, y1, x0, x1)
            _plane_written(cv, self.layer, "E")
        if k >= 1: self.last = 1; self._p = None
        return True


def schedule(items, hands, start, travel=900.0, pause=0.05):
    """greedy: each stroke goes to the hand that can start it soonest (free time + travel to it).
    Vectorised over hands, so thousands of hands and strokes stay cheap."""
    ft = np.full(hands, float(start)); px = np.zeros(hands); py = np.zeros(hands); has = np.zeros(hands, bool)
    end = start
    for st, ready in items:
        if getattr(st, "fixed", None) is not None:
            end = max(end, st.t0 + st.dur); continue
        r = start if ready is None else max(start, ready)
        sx, sy = float(st.start[0]), float(st.start[1])
        tr = np.where(has, np.hypot(px - sx, py - sy) / travel, 0.0)
        t0 = np.maximum(r, ft + tr + pause)
        hi = int(np.argmin(t0))
        st.t0 = float(t0[hi]); ft[hi] = st.t0 + st.dur
        px[hi], py[hi] = float(st.end[0]), float(st.end[1]); has[hi] = True
        end = max(end, st.t0 + st.dur)
    return end


class Painter:
    def __init__(self, canvas, seed=0):
        self.cv = canvas; self.rng = np.random.default_rng(seed)
        # v4.4: compositor state initialised here (was created lazily with hasattr/getattr)
        self._vig = None; self._S = None; self._Scap = None
        self._occ_cache, self._occ_frame = {}, 0
        self._Sw = self._Ew = None
        self.overlays = []
        self.strokes, self.ends, self.starts = [], {}, {}
        self._cur = None; self.twinkles = []; self.log = []; self.texts = []; self.motes = []
        self.groups = {}; self.fades = []; self.op_keys = {}; self._layer = None; self.motion = {}; self.flocks = []; self.walkers = []; self.lights = []; self.pools = []; self._tw_end = {}
        self.rains = []; self.occlude = {}; self.ripples = []

    def layer(self, name, opacity=1.0, occlude=None):
        """add a sheet on top of the stack. Paint into it with passage(..., layer=name) or stroke(layer=name);
        animate it with opacity(); erase inside it with fade(layer=name). Layers below are never touched.
        v6.2 occlude="silhouette": moving sheets below pass behind this sheet's filled outlines, not just its lines."""
        if occlude: self.occlude[name] = occlude
        self.cv.add_layer(name, opacity)
        self.op_keys.setdefault(name, [(0.0, 0.0, float(opacity))])
        return name

    def opacity(self, name, t0, dur, to):
        """non-destructive: the whole layer dissolves (or returns) to `to` over [t0, t0+dur]"""
        self.op_keys.setdefault(name, [(0.0, 0.0, self.cv.layer(name).op)]).append((float(t0), max(1e-3, float(dur)), float(to)))

    def _apply_opacity(self, t):
        for name, keys in self.op_keys.items():
            v = keys[0][2]
            for t0, d, to in sorted(keys[1:]):
                if t < t0: break
                v = v + (to - v) * ease((t - t0) / d)
            self.cv.set_opacity(name, v)

    def stroke(self, path, brush, medium, dur=None, speed=240.0, ready=None, at=None, layer=None, **kw):
        sc = self.cv.s
        if sc != 1:                       # logical -> sheet pixels
            path = np.asarray(path, float) * sc
            if kw.get("radii") is not None: kw["radii"] = np.asarray(kw["radii"], float) * sc
            kw["size"] = (kw.get("size") or brush.size) * sc
            kw["wobble"] = kw.get("wobble", 0.5) * sc
        st = Stroke(path, brush, medium, self.rng, **kw)
        st.layer = layer if layer is not None else self._layer
        st.dur = dur if dur is not None else max(0.06, st.L / sc / speed)
        st.fixed = at                     # explicit start time: bypasses the hands (e.g. causal growth)
        if at is not None: st.t0 = at
        self._cur.append((st, ready))
        return st

    def fill(self, rect, colors, dur=2.5, layer=None, **kw):
        """v6.2: a smooth graded ground swept in over dur (see Fill). Inside a passage, like stroke()."""
        st = Fill(self.cv, rect, colors, dur=dur, layer=layer if layer is not None else self._layer, **kw)
        self._cur.append((st, None))
        return st

    def glow(self, center, r, color, layer=None, **kw):
        """v6.3: a smooth radial light swelled in over dur (see Glow). Inside a passage, like stroke()."""
        st = Glow(self.cv, center, r, color, layer=layer if layer is not None else self._layer, **kw)
        self._cur.append((st, None))
        return st

    @contextmanager
    def passage(self, name, start=None, after=None, gap=0.0, hands=1, travel=900.0, pause=0.05, layer=None):
        self._cur = []; prev_layer = self._layer
        if layer is not None:
            if layer not in self.cv.names(): self.layer(layer)
            self._layer = layer
        try:
            yield self
        finally:
            self._layer = prev_layer
        items, self._cur = self._cur, None
        t0 = start if start is not None else self.ends[after] + gap
        self.starts[name] = t0
        self.ends[name] = schedule(items, hands, t0, travel * self.cv.s, pause) if items else t0
        self.strokes += [s for s, _ in items]
        self.groups[name] = [s for s, _ in items]
        self.log.append((name, round(t0, 2), round(self.ends[name], 2), len(items)))

    def twinkle(self, x, y, color, radius, t0, period=3.0, amp=0.5, strength=1.0, t1=None, fade=0.6):
        """a point light that breathes (logical coords). t1 (v4) ends it, dimming over `fade` seconds."""
        self.twinkles.append((x, y, np.array(color, f32) / 255, radius, t0, period, amp, strength,
                              self.rng.uniform(0, 6.28)))
        if t1 is not None: self._tw_end[len(self.twinkles) - 1] = (t1, fade)


    # ------------------------------------------------------------ subtraction
    def fade(self, t0, dur, keep=0.0, passage=None, rect=None, mask=None, pad=3, soft=4.0, what=("paint", "light"), layer="*"):
        """Take paint away over time (erasure, neti-neti, a scene dissolving) inside one render.
        Target: a passage's strokes (by name, may be a list), a rect (x0, y0, x1, y1), a float mask (H, W),
        or the whole canvas. keep is what remains at the end (0 = gone, 0.3 = a ghost).
        layer: "*" erases through every sheet under the target; a layer name erases only on that sheet.
        what: "paint" (opaque + transparent media + impasto) and/or "light" (emitted glow)."""
        sc = self.cv.s
        if rect is not None: rect = [v * sc for v in rect]
        if mask is not None and np.asarray(mask).shape != (self.cv.H, self.cv.W):
            mask = cv2.resize(np.asarray(mask, f32), (self.cv.W, self.cv.H), interpolation=cv2.INTER_LINEAR)
        self.fades.append(dict(t0=t0, dur=max(1e-3, dur), keep=keep, passage=passage, rect=rect, mask=mask,
                               pad=pad * sc, soft=soft * sc, what=set(what), done=0.0, m=None, layer=layer))

    def _fade_mask(self, F):
        H, W = self.cv.H, self.cv.W
        if F["mask"] is not None:
            m = np.asarray(F["mask"], f32)
        elif F["passage"] is not None:
            m = np.zeros((H, W), np.uint8)
            names = F["passage"] if isinstance(F["passage"], (list, tuple)) else [F["passage"]]
            for nm in names:
                for st in self.groups.get(nm, []):
                    if getattr(st, "rect_mask", None) is not None:
                        a0, a1, b0, b1 = st.rect_mask; m[a0:a1, b0:b1] = 255; continue
                    th = max(1, int(round(2 * float(st.r.max()) * 1.3 + F["pad"])))
                    cv2.polylines(m, [np.round(st.c[::2]).astype(np.int32)], False, 255, thickness=th, lineType=cv2.LINE_AA)
            m = m.astype(f32) / 255
            if F["soft"] > 0: m = np.clip(cv2.GaussianBlur(m, (0, 0), F["soft"]) * 1.6, 0, 1)
        elif F["rect"] is not None:
            m = np.zeros((H, W), f32); x0, y0, x1, y1 = [int(v) for v in F["rect"]]; m[y0:y1, x0:x1] = 1
            if F["soft"] > 0: m = cv2.GaussianBlur(m, (0, 0), F["soft"])
        else:
            m = np.ones((H, W), f32)
        ys, xs = np.nonzero(m > 1e-3)
        if len(ys) == 0: return None, None
        box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        return np.ascontiguousarray(m[box[0]:box[1], box[2]:box[3]]), box

    def _apply_fades(self, t):
        cv = self.cv
        for F in self.fades:
            if t < F["t0"] or F["done"] >= 1: continue
            if F["m"] is None:
                F["m"], F["box"] = self._fade_mask(F)
                if F["m"] is None: F["done"] = 1; continue
            p = ease((t - F["t0"]) / F["dur"])
            g0 = 1 - (1 - F["keep"]) * F["done"]; g1 = 1 - (1 - F["keep"]) * p
            ratio = 0.0 if g1 <= 1e-6 else g1 / max(g0, 1e-6)
            F["done"] = p
            if abs(ratio - 1) < 1e-6: continue
            y0, y1, x0, x1 = F["box"]; sl = (slice(y0, y1), slice(x0, x1))
            r = (1 - F["m"] * (1 - ratio)).astype(f32); r3 = r[..., None]
            sheets = cv.layers if F["layer"] == "*" else [cv.layer(F["layer"])]
            for L in sheets:
                if "paint" in F["what"]:
                    L.A[sl] *= r; L.D[sl] *= r3; L.Hh[sl] *= r; L.G[sl] *= r; L.metal[sl] *= r
                if "light" in F["what"]:
                    L.E[sl] *= r3
            for L in sheets:
                if L.moving: L.mark(y0, y1, x0, x1)
            cv.mark(y0, y1, x0, x1); cv.touched()

    # ------------------------------------------------------------ moving sheets
    def move(self, name, t0, dur, dx=None, dy=None, scale=None, rot=None, pivot=None):
        """move a whole sheet (v3.2): over [t0, t0+dur] it eases to offset (dx, dy) in logical px, scale and
        rotation (radians) about pivot (logical; default the middle of what it holds). Keys chain. Paint the
        sheet as usual (it may keep painting while it moves); layers below are never touched."""
        L = self.cv.layer(name)
        if not L.moving:
            L.moving = True; self.cv.mark_all()
            self.motion[name] = dict(keys=[], sway=None, pivot=None)
        m = self.motion[name]
        if pivot is not None: m["pivot"] = (float(pivot[0]), float(pivot[1]))
        if dur is not None:
            m["keys"].append((float(t0), max(1e-3, float(dur)), dx, dy, scale, rot))

    def sway(self, name, amp=(0.0, 4.0), period=5.0, rot=0.0, phase=0.0, t0=0.0):
        """gentle living drift on a sheet: sinusoidal offset (logical px) and rotation, starting at t0"""
        self.move(name, 0, None)
        self.motion[name]["sway"] = (amp, float(period), float(rot), float(phase), float(t0))

    def _xform(self, name, t):
        m = self.motion[name]
        v = [0.0, 0.0, 1.0, 0.0]
        for t0, d, *tg in sorted(m["keys"], key=lambda k: k[0]):
            if t < t0: break
            k = ease(min(1.0, (t - t0) / d))
            for j in range(4):
                if tg[j] is not None: v[j] = v[j] + (tg[j] - v[j]) * k
        if m.get("extra") is not None:          # v6.3: a sheet that moves with a voice (speaker) or other function of t
            ex = m["extra"](t); v[0] += ex[0]; v[1] += ex[1]; v[3] += ex[2]
        if m["sway"] is not None:
            (ax, ay), per, rr, ph, ts = m["sway"]
            if t > ts:
                k = min(1.0, (t - ts) / 1.5); w = 2 * math.pi * (t - ts) / per + ph
                v[0] += ax * math.sin(w * 0.73 + 1.1) * k; v[1] += ay * math.sin(w) * k; v[3] += rr * math.sin(w * 0.61 + 0.4) * k
        return v

    def _sprites(self, t, S, Et, cap):
        """composite the moving sheets over the static frame: returns (S', E') (new arrays, cache untouched)"""
        cv = self.cv; sc = cv.s
        lx, ly, lz, key = cv._lgt
        S2, E2 = None, None
        self._occ_frame += 1
        for li, L in enumerate(cv.layers):
            if not L.moving or L.op <= 1e-4: continue
            sp = L.sprite(lx, ly, lz, key)
            if sp is None: continue
            y0, y1, x0, x1 = sp["box"]
            m = self.motion[L.name]
            if m["pivot"] is None:
                m["pivot"] = ((x0 + x1) / 2 / sc, (y0 + y1) / 2 / sc)
            dx, dy, z, r = self._xform(L.name, t)
            px, py = m["pivot"][0] * sc, m["pivot"][1] * sc
            c, s_ = math.cos(r) * z, math.sin(r) * z
            # local (crop) -> screen: pivot + d + R*S*(crop + origin - pivot)
            ox, oy = x0 - px, y0 - py
            M = np.array([[c, -s_, px + dx * sc + c * ox - s_ * oy], [s_, c, py + dy * sc + s_ * ox + c * oy]], np.float64)
            h, w = y1 - y0, x1 - x0
            corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ M.T
            X0 = max(0, int(math.floor(corners[:, 0].min())) - 2); X1 = min(cv.W, int(math.ceil(corners[:, 0].max())) + 2)
            Y0 = max(0, int(math.floor(corners[:, 1].min())) - 2); Y1 = min(cv.H, int(math.ceil(corners[:, 1].max())) + 2)
            if X0 >= X1 or Y0 >= Y1: continue
            M2 = M.copy(); M2[0, 2] -= X0; M2[1, 2] -= Y0
            dsz = (X1 - X0, Y1 - Y0)
            wp = lambda a: cv2.warpAffine(a, M2, dsz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            a = wp(np.ascontiguousarray(sp["a"]))[..., None] * f32(L.op)
            rgb = wp(sp["rgb"]); e = wp(sp["e"]) * f32(L.op)
            if S2 is None: S2, E2 = S.copy(), Et.copy()
            vg = self._vig[Y0:Y1, X0:X1]
            sl = (slice(Y0, Y1), slice(X0, X1))
            # v4.2 depth order: a moving sheet slides *between* the static sheets. Paint on the static sheets
            # above it (opaque cover, or emitted light) occludes it, so mist drifts behind the boy, not over him.
            occ = self._occluder(li, Y0, Y1, X0, X1)
            if occ is not None: a = a * (1 - occ)[..., None]; e = e * (1 - occ)[..., None]; rgb = rgb * (1 - occ)[..., None]
            S2[sl] = S2[sl] * (1 - a) + (rgb * f32(L.op) + np.minimum(e, cap) * f32(0.8)) * vg
            E2[sl] = E2[sl] * (1 - a) + e
        return (S, Et) if S2 is None else (S2, E2)

    def _occluder(self, li, Y0, Y1, X0, X1):
        """coverage (0..1) of the static sheets above sheet li over a screen box. v4.4: built once over the
        whole frame per paint version (refreshed at most every 6 frames) and sliced, so a sheet that moves
        no longer misses the cache every time its box shifts by a pixel."""
        cv = self.cv
        above = [k for k in range(li + 1, len(cv.layers)) if not cv.layers[k].moving and cv.layers[k].op > 1e-4]
        if not above: return None
        ops = tuple(round(cv.layers[k].op, 3) for k in above)
        ver = getattr(cv, "_occ_ver", 0)
        hit = self._occ_cache.get(li)
        if hit is None or hit[1] != ops or (hit[0] != ver and self._occ_frame - hit[2] >= 6):
            m = np.zeros((cv.H, cv.W), f32)
            for k in above:
                op = f32(cv.layers[k].op)
                E = cv.Es[k]; e = np.maximum(np.maximum(E[..., 0], E[..., 1]), E[..., 2]) if E.ndim == 3 else E   # same as E.max(-1), ~9x faster on a 3-wide axis
                c = np.clip(np.maximum(cv.As[k], e * f32(3.0)), 0, 1)
                if self.occlude.get(cv.layers[k].name) == "silhouette": c = self._silhouette(c)
                np.maximum(m, c * op, out=m)
            hit = (ver, ops, self._occ_frame, m); self._occ_cache[li] = hit
        return hit[3][Y0:Y1, X0:X1]

    def _silhouette(self, c):
        """v6.2: a line drawing's filled outline (outer contours, holes filled), so a moving sheet beneath it
        (mist) passes behind the whole figure and not through the gaps between its lines.
        v6.2 fix: the mask is built at LOGICAL resolution by max-pooling (not area-averaging), then the line is
        dilated 2 logical px before the 4-px cell close + fill, and the fill is upsampled. A thin line (1-2 sheet
        px) used to be averaged away by an 8x8 INTER_AREA at scale 2 (0.08 of a deer's body covered vs 0.82 at
        scale 1); now both scales give the same outline."""
        sc = max(1, int(round(self.cv.s))); H, W = c.shape
        h, w = H // sc, W // sc
        lg = c[:h * sc, :w * sc].reshape(h, sc, w, sc).max(axis=(1, 3)) if sc > 1 else c
        b = (lg > 0.08).astype(np.uint8)
        b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        k = 4; hs, ws = h // k, w // k                          # cells of 4 logical px: cheap, scale-invariant
        small = b[:hs * k, :ws * k].reshape(hs, k, ws, k).max(axis=(1, 3))
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cs, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        f = np.zeros_like(small); cv2.drawContours(f, cs, -1, 1, -1)
        f = cv2.GaussianBlur(f.astype(f32), (0, 0), 1.0)
        return np.maximum(c, cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR))

    # ------------------------------------------------------------ typography + living air
    def text(self, text, x, y, t0, t1, size=30, font="EBGaramond-Italic.ttf", color=(240, 236, 225), anchor="mm",
             per_word=0.0, fade=0.7, fade_out=0.7, glow=0.0, tracking=0, shade=0.0):
        """Set type that lives on top of the painting (titles, verses, subtitles). per_word > 0 reveals
        word by word, that many seconds apart. glow adds a soft luminous halo (udbhava gold titles).
        shade (0..1) dims the painting just around the letters, so type stays readable over busy art."""
        from PIL import ImageFont, ImageDraw
        sc = self.cv.s; x, y, size, tracking = x * sc, y * sc, int(round(size * sc)), tracking * sc
        fp = font if os.path.isabs(font) else os.path.join(os.path.dirname(__file__), "fonts", font)
        F = ImageFont.truetype(fp, size)
        words = text.split(" ") if per_word > 0 else [text]
        sp = F.getlength(" ") + tracking
        widths = [F.getlength(w) + tracking * max(0, len(w) - 1) for w in words]
        total = sum(widths) + sp * (len(words) - 1)
        asc, desc = F.getmetrics(); pad = int(size * 0.6)
        Wt, Ht = int(total) + 2 * pad, asc + desc + 2 * pad
        im = Image.new("L", (Wt, Ht), 0); d = ImageDraw.Draw(im)
        cuts, cx = [], pad
        for w, wd in zip(words, widths):
            if tracking:
                xx = cx
                for ch in w: d.text((xx, pad), ch, font=F, fill=255); xx += F.getlength(ch) + tracking
            else:
                d.text((cx, pad), w, font=F, fill=255)
            cuts.append((int(cx - 2), int(cx + wd + sp / 2))); cx += wd + sp
        a = np.asarray(im, f32) / 255
        g = cv2.GaussianBlur(a, (0, 0), size * 0.22) * glow if glow > 0 else None
        sh = None
        if shade > 0:
            d = cv2.dilate(a, np.ones((max(3, size // 4),) * 2, np.uint8))
            sh = cv2.GaussianBlur(d, (0, 0), size * 0.35); sh = np.clip(sh / max(1e-3, sh.max()) * 1.6, 0, 1) * shade
        ox = {"l": 0, "m": -Wt / 2, "r": -Wt}[anchor[0]] + x; oy = {"t": pad, "m": -Ht / 2, "b": -Ht + pad}[anchor[1]] + y
        self.texts.append(dict(a=a, g=g, x=int(round(ox)), y=int(round(oy)), t0=t0, t1=t1, cuts=cuts, per_word=per_word,
                               fade=fade, fade_out=fade_out, col=np.array(color, f32) / 255, sh=sh))

    def air(self, n, color, t0=0.0, t1=1e9, region=None, vel=(0, -6), spread=8.0, size=1.0, strength=0.6, seed=None,
            style="motes", length=18.0, fade=2.0):
        """drifting motes / embers / dust: always alive, never painted down.
        v6.2 style "rain": thin luminous streaks `length` px long falling along vel (full resolution)."""
        g = np.random.default_rng(seed if seed is not None else int(self.rng.integers(1e9)))
        x0, y0, x1, y1 = region or (0, 0, self.cv.lw, self.cv.lh)      # logical coords
        P = np.c_[g.uniform(x0, x1, n), g.uniform(y0, y1, n)]
        V = np.array(vel, f32) + g.normal(0, spread, (n, 2))
        if style == "snow":       # v6.3: crisp flakes at full resolution, each its own size, shape, spin and sway
            self.rains.append(dict(kind="snow", P=P, V=V, s=g.uniform(0.45, 1.0, n), r=(g.pareto(2.2, n) * 0.55 + 0.7).clip(0.7, 3.2) * size,
                                   arms=g.choice([0, 0, 6, 6, 6, 4], n), rot=g.uniform(0, 1.05, n), spin=g.normal(0, 0.8, n),
                                   ph=g.uniform(0, 6.28, n), fr=g.uniform(0.4, 1.2, n), sway=g.uniform(3, 12, n),
                                   col=np.array(color, f32) / 255, t0=t0, t1=t1, box=(x0, y0, x1, y1), k=strength, fade=fade))
            return
        if style == "rain":
            self.rains.append(dict(P=P, V=V, s=g.uniform(0.35, 1.0, n), L=g.uniform(0.6, 1.0, n) * length, col=np.array(color, f32) / 255,
                                   t0=t0, t1=t1, box=(x0, y0, x1, y1), k=strength, w=size, fade=fade))
            return
        self.motes.append(dict(P=P, V=V, ph=g.uniform(0, 6.28, n), fr=g.uniform(0.2, 0.7, n), s=g.uniform(0.4, 1.0, n) * size,
                               col=np.array(color, f32) / 255, t0=t0, t1=t1, box=(x0, y0, x1, y1), k=strength))

    # ------------------------------------------------------------ living things: flocks
    def flock(self, path, t0, dur, n=5, size=9.0, color=(255, 214, 150), style="light", strength=1.2, width=1.1,
              flap=0.55, spread=26.0, lag=0.35, glide=0.3, seed=None, fade=1.0):
        """birds that fly a path (logical points), redrawn every frame, so wings really beat.
        style "light": luminous line birds that bloom (udbhava); "ink": dark silhouettes against a sky.
        size = half wingspan (logical px). flap = wingbeat period (s). glide = share of time spent gliding.
        spread = formation scatter; lag = seconds each bird trails the leader."""
        from . import rules as R
        g = np.random.default_rng(seed if seed is not None else int(self.rng.integers(1e9)))
        P = R.catmull(np.asarray(path, float), 24)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        off = np.c_[g.normal(0, spread, n), g.normal(0, spread * 0.5, n)]; off[0] = 0
        self.flocks.append(dict(P=P, d=d, t0=t0, dur=dur, n=n, off=off, lag=np.arange(n) * lag + g.uniform(0, lag * 0.5, n) * (np.arange(n) > 0),
                                sz=size * g.uniform(0.75, 1.1, n), per=flap * g.uniform(0.85, 1.15, n), ph=g.uniform(0, 6.28, n),
                                gl=glide, col=np.array(color, f32) / 255, style=style, k=strength, w=width, fade=fade,
                                wob=g.uniform(0, 6.28, (n, 2))))

    def _bird_shapes(self, F, t):
        """polylines (screen px) for each visible bird of flock F at time t"""
        sc = self.cv.s; out = []; P, d = F["P"], F["d"]
        for i in range(F["n"]):
            u = (t - F["t0"] - F["lag"][i]) / F["dur"]
            if not (0 <= u <= 1): continue
            s_ = u * d[-1]; j = min(len(d) - 2, int(np.searchsorted(d, s_) - 1)); j = max(0, j)
            f = (s_ - d[j]) / max(1e-6, d[j + 1] - d[j]); p = P[j] + (P[j + 1] - P[j]) * f
            tg = P[j + 1] - P[j]; hd = math.atan2(tg[1], tg[0])
            wb = F["wob"][i]
            p = p + F["off"][i] + 3.0 * np.array([math.sin(t * 0.9 + wb[0]), math.sin(t * 1.3 + wb[1])])
            # wingbeat: fast downstroke, slower upstroke, with glides
            ph = (t / F["per"][i] + F["ph"][i] / 6.28) % 1.0
            cyc = (t / (F["per"][i] * 6) + F["ph"][i]) % 1.0
            gliding = cyc < F["gl"]
            DOWN = 0.4                                                            # share of the beat spent on the downstroke
            w = 0.25 if gliding else (math.cos(math.pi * ph / DOWN) if ph < DOWN else -math.cos(math.pi * (ph - DOWN) / (1 - DOWN)))   # 1 up -> -1 down -> 1 up
            w = 0.15 + 0.85 * (0.5 + 0.5 * w) if not gliding else 0.42            # 1 = wings up, 0 = down
            S = F["sz"][i]
            env = min(1.0, (t - F["t0"] - F["lag"][i]) / F["fade"], (F["t0"] + F["lag"][i] + F["dur"] - t) / F["fade"])
            # bird seen from front/side: body at origin; each wing a tapered, curved blade (shoulder -> elbow -> tip)
            lift = (w - 0.4) * S * 0.9
            def wing(sg):
                sh = np.array([sg * S * 0.10, -S * 0.02]); el = np.array([sg * S * 0.48, -lift * 0.75 - S * 0.14])
                tp = np.array([sg * S, -lift * 1.3 + S * 0.10])
                u = np.linspace(0, 1, 10)[:, None]
                c = (1 - u) ** 2 * sh + 2 * u * (1 - u) * el + u ** 2 * tp          # quadratic centreline
                tg = np.gradient(c, axis=0); nrm = np.c_[-tg[:, 1], tg[:, 0]] * sg
                nrm /= np.maximum(1e-6, np.hypot(*nrm.T))[:, None]
                th = S * 0.17 * (1 - u[:, 0]) ** 0.8 + S * 0.012                   # thick at the shoulder, a point at the tip
                top = c - nrm * th[:, None] * 0.35; bot = c + nrm * th[:, None]      # trailing edge sweeps back below
                return np.vstack([top, bot[::-1]])
            body = np.c_[np.cos(np.linspace(0, 6.28, 12)) * S * 0.16, np.sin(np.linspace(0, 6.28, 12)) * S * 0.09 + S * 0.02]
            tail = np.array([[-S * 0.05, S * 0.08], [0, S * 0.26], [S * 0.05, S * 0.08]])
            polys = [wing(-1), wing(1), body, tail]
            # bank slightly with the path's heading (birds flying left/right stay readable)
            bank = 0.35 * math.sin(hd) if abs(math.cos(hd)) > 0.2 else 0.0
            c, s2 = math.cos(bank), math.sin(bank)
            Rm = np.array([[c, s2], [-s2, c]])
            out.append(([(q @ Rm + p) * sc for q in polys], env))
        return out

    def _flocks(self, t, S, Et, copied):
        sc = self.cv.s
        for F in self.flocks:
            if t < F["t0"] or t > F["t0"] + F["dur"] + F["lag"][-1] + 0.1: continue
            for polys, env in self._bird_shapes(F, t):
                allp = np.vstack(polys)
                x0, y0 = np.floor(allp.min(0)).astype(int) - 8; x1, y1 = np.ceil(allp.max(0)).astype(int) + 8
                X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(self.cv.W, x1), min(self.cv.H, y1)
                if X0 >= X1 or Y0 >= Y1: continue
                m = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
                qs = [np.round((q - (X0, Y0)) * 16).astype(np.int32) for q in polys]
                cv2.fillPoly(m, qs, 255, cv2.LINE_AA, shift=4)
                a = (m.astype(f32) / 255)[..., None] * f32(env)
                if not copied: S, Et = S.copy(), Et.copy(); copied = True
                sl = (slice(Y0, Y1), slice(X0, X1))
                if F["style"] == "ink":
                    S[sl] *= (1 - a * f32(min(1.0, F["k"])))
                else:
                    S[sl] += a * F["col"] * f32(F["k"] * 0.6)            # filled bodies: keep them below white-hot
                    Et[sl] += a * F["col"] * f32(F["k"] * 0.9)
        return S, Et

    # ------------------------------------------------------------ walkers: a painted walk cycle
    def walker(self, make, path, t0, dur, poses=8, cycle=1.1, light=(1.0, 0.1), palette=None, box=(110, 200),
               fade=1.0, bob=2.0, seed=0, elev=0.55, light_angle=-2.2, opacity=1.0, hold=0.0, extra=None):
        """a figure that walks a path (logical points). make(step, arm, facing) -> Figure standing on (box_w/2, box_h-6)
        of a box x box logical sheet. Each of `poses` phases of the stride is painted once, with full form, on its
        own small canvas; the frames then play in step while the figure travels (hand-painted animation)."""
        from . import rules as R
        from .canvas import Canvas
        P = np.asarray(path, float)
        facing = 1 if P[-1, 0] >= P[0, 0] else -1
        bw, bh = box; sprites = []
        import inspect
        try:                                                    # older makers take (step, arm, facing), no knees
            inspect.signature(make).bind(0.0, 0.0, facing, (0.0, 0.0)); knees = True
        except TypeError:
            knees = False
        except ValueError:                                      # no signature available (some builtins): assume new style
            knees = True
        for k in range(poses):
            ph = k / poses * 2 * math.pi
            sub = Canvas(bw, bh, paper=(0, 0, 0), seed=seed, scale=self.cv.s)
            sp = Painter(sub, seed=seed); sp.layer("w")
            # the leg moving forward (swing) folds at the knee; peak flexion just after toe-off
            kn = max(0.0, math.cos(ph - 0.35)) ** 1.5; kf = max(0.0, -math.cos(ph - 0.35)) ** 1.5
            fig = make(math.sin(ph), -0.8 * math.sin(ph), facing, *(((kn, kf),) if knees else ()))   # errors inside make() surface
            fig.paint(sp, 0.0, light=(light[0] * facing, light[1]), palette=palette, layer="w", seed=seed, hands=24)
            if extra is not None:                               # things the figure carries, painted last, in front of the body
                with sp.passage("extra", start=1e5, layer="w"): extra(sp, facing)
            for st in sorted(sp.strokes, key=lambda z: z.t0): st.paint(sub, 1e9)
            sub.composite(light_angle, elev)
            L = sub.layers[-1]; spr = L.sprite(*sub._lgt)
            sprites.append(dict(rgb=spr["rgb"].copy(), a=np.ascontiguousarray(spr["a"]).copy(), e=spr["e"].copy(),
                                box=spr["box"]))
        Pc = R.catmull(P, 24); d = np.r_[0, np.cumsum(np.hypot(*np.diff(Pc, axis=0).T))]
        self.walkers.append(dict(spr=sprites, P=Pc, d=d, t0=t0, dur=dur, cycle=cycle, bw=bw, bh=bh, fade=fade, bob=bob, op=opacity, hold=float(hold)))

    def _walkers(self, t, S, Et, copied, cap):
        sc = self.cv.s
        for Wk in self.walkers:
            hold = Wk.get("hold", 0.0)
            u = (t - Wk["t0"]) / Wk["dur"]
            if not (0 <= u <= 1 + hold / Wk["dur"]): continue
            end = Wk["t0"] + Wk["dur"] + hold                          # v6.2: 'hold' = stands still at the end of the path
            env = min(1.0, (t - Wk["t0"]) / Wk["fade"], (end - t) / Wk["fade"]) * Wk["op"]
            P, d = Wk["P"], Wk["d"]; s_ = min(1.0, u) * d[-1]
            j = max(0, min(len(d) - 2, int(np.searchsorted(d, s_) - 1))); f = (s_ - d[j]) / max(1e-6, d[j + 1] - d[j])
            x, y = P[j] + (P[j + 1] - P[j]) * f
            if u <= 1:
                phs = ((t - Wk["t0"]) / Wk["cycle"]) % 1.0
                k = int(phs * len(Wk["spr"])) % len(Wk["spr"]); sp = Wk["spr"][k]
                y -= Wk["bob"] * abs(math.sin(phs * 2 * math.pi))      # the body rises over each planted foot
            else:
                sp = Wk["spr"][0]                                      # phase 0: feet together, standing
            by0, by1, bx0, bx1 = sp["box"]
            ox = (x - Wk["bw"] / 2) * sc + bx0; oy = (y - (Wk["bh"] - 6)) * sc + by0
            X0, Y0 = int(math.floor(ox)), int(math.floor(oy)); fx, fy = ox - X0, oy - Y0
            h, w = sp["a"].shape
            M = np.array([[1, 0, fx], [0, 1, fy]], np.float32); dsz = (w + 2, h + 2)
            wp = lambda a: cv2.warpAffine(a, M, dsz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            A, rgb, e = wp(sp["a"]), wp(sp["rgb"]), wp(sp["e"])
            cx0, cy0 = max(0, X0), max(0, Y0); cx1, cy1 = min(self.cv.W, X0 + w + 2), min(self.cv.H, Y0 + h + 2)
            if cx0 >= cx1 or cy0 >= cy1: continue
            ls = (slice(cy0 - Y0, cy1 - Y0), slice(cx0 - X0, cx1 - X0)); sl = (slice(cy0, cy1), slice(cx0, cx1))
            if not copied: S, Et = S.copy(), Et.copy(); copied = True
            a = A[ls][..., None] * f32(env); ee = e[ls] * f32(env)
            S[sl] = S[sl] * (1 - a) + (rgb[ls] * f32(env) + np.minimum(ee, cap) * f32(0.8)) * self._vig[sl]
            Et[sl] = Et[sl] * (1 - a) + ee
        return S, Et

    # ------------------------------------------------------------ v4: point lights that act on the paint
    def light(self, x, y, color, intensity=1.0, radius=160.0, t0=0.0, t1=1e9, fade=1.0, flicker=0.0,
              casters=None, ground=None, shadow=0.75, rake=0.6, pool=0.05, seed=None):
        """a point light (logical x, y) that warms the paint around it (falloff radius), rakes the impasto
        (lit side of each ridge brightens, far side darkens), lays a soft pool of light on the ground, and
        casts soft shadows of `casters` (layer names) along the ground line `ground` (logical y), away from it.
        flicker in 0..1 animates the intensity like a flame."""
        g = np.random.default_rng(seed if seed is not None else int(self.rng.integers(1e9)))
        self.lights.append(dict(x=x, y=y, col=np.array(color, f32) / 255, I=intensity, r=radius, t0=t0, t1=t1, fade=fade,
                                fl=flicker, casters=casters or [], gy=ground, sh=shadow, rake=rake, pool=pool,
                                ph=g.uniform(0, 100, 3), cache=None))

    def _light_static(self, Lt):
        """per-light fields that only change when paint does: falloff, raking term, shadow map"""
        cv = self.cv; sc = cv.s
        R = Lt["r"] * sc * 2.6
        X0, X1 = max(0, int(Lt["x"] * sc - R)), min(cv.W, int(Lt["x"] * sc + R))
        Y0, Y1 = max(0, int(Lt["y"] * sc - R)), min(cv.H, int(Lt["y"] * sc + R))
        yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(f32)
        dx, dy = xx - Lt["x"] * sc, yy - Lt["y"] * sc
        d = np.sqrt(dx * dx + dy * dy) + 1e-3
        r = Lt["r"] * sc
        fall = (1.0 / (1.0 + (d / r) ** 2)) * np.clip(1.25 - d / R, 0, 1)        # inverse-square-ish, cut off smoothly
        # raking: the light's direction against the slope of the impasto (base sheet height)
        Hb = cv.Hs[0][Y0:Y1, X0:X1]
        gx = cv2.Sobel(Hb, cv2.CV_32F, 1, 0, ksize=3); gy_ = cv2.Sobel(Hb, cv2.CV_32F, 0, 1, ksize=3)
        sl = np.percentile(np.abs(gx), 99) + 1e-6
        rake = np.clip(-(gx * dx + gy_ * dy) / d / sl, -1, 1)
        shadow = np.zeros_like(fall)
        if Lt["casters"] and Lt["gy"] is not None:
            gyp = Lt["gy"] * sc
            for name in Lt["casters"]:
                i = cv.names().index(name)
                A = cv.As[i][Y0:Y1, X0:X1].copy()
                A[int(max(0, gyp - Y0)):] = 0                        # only what stands above the ground casts
                # throw it away from the light along the ground: x' = x + k(x-lx)/(..) * h, y' = gy + 0.22 h
                cx = float((A.sum(0) * np.arange(X0, X1)).sum() / max(1e-3, A.sum()))
                sx = float(np.clip((cx - Lt["x"] * sc) / max(30.0, abs(cx - Lt["x"] * sc)), -1, 1)) * 1.6
                lyp = gyp - Y0
                M = np.array([[1, -sx, sx * lyp], [0, -0.16, lyp * 1.16]], np.float32)   # h = lyp - y
                S_ = cv2.warpAffine(A, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR, borderValue=0)
                S_[:int(max(0, lyp - 2))] = 0
                shadow = np.maximum(shadow, cv2.GaussianBlur(S_, (0, 0), 9 * sc))
            shadow = np.clip(shadow * 1.3, 0, 1)
        pool = (fall * np.clip((yy - Lt["gy"] * sc) / (8 * sc), 0, 1)) if Lt["gy"] is not None else fall * 0
        vig = (1 - 0.35 * (((xx - cv.W / 2) / cv.W) ** 2 + ((yy - cv.H / 2) / cv.H) ** 2) * 2)[..., None].astype(f32)   # same as frame()'s
        shf = (1 - shadow * f32(Lt["sh"])).astype(f32)
        col = Lt["col"].astype(f32)
        A = (fall * (1.6 + f32(Lt["rake"]) * rake))[..., None] * col * shf[..., None]
        P = (pool * f32(Lt["pool"]))[..., None] * col * shf[..., None] * vig
        Lt["cache"] = dict(box=(Y0, Y1, X0, X1), shf=np.ascontiguousarray(shf), A=np.ascontiguousarray(A.astype(f32)),
                           P=np.ascontiguousarray(P.astype(f32)), t=None)

    def _lights(self, t, S, Et, copied):
        cv = self.cv
        for Lt in self.lights:
            if not (Lt["t0"] <= t <= Lt["t1"] + Lt["fade"]): continue
            env = min(1.0, (t - Lt["t0"]) / Lt["fade"]) * (1.0 if t <= Lt["t1"] else max(0.0, 1 - (t - Lt["t1"]) / Lt["fade"]))
            c = Lt["cache"]
            if c is None or (c["t"] is not None and t - c["t"] > 2.0 and t < Lt["t0"] + 30):  # refresh while paint is still arriving
                self._light_static(Lt); c = Lt["cache"]; c["t"] = t
            if c["t"] is None: c["t"] = t
            ph = Lt["ph"]
            fl = 1.0 + Lt["fl"] * (0.55 * math.sin(t * 7.3 + ph[0]) + 0.3 * math.sin(t * 13.1 + ph[1]) + 0.15 * math.sin(t * 23.7 + ph[2]))
            k = f32(Lt["I"] * env * fl)
            Y0, Y1, X0, X1 = c["box"]
            if not copied: S, Et = S.copy(), Et.copy(); copied = True
            fast.light_apply(S, Y0, X0, c["shf"], c["A"], c["P"], k)
        return S, Et

    # ------------------------------------------------------------ v4: still water that mirrors the scene
    def ripple(self, x, y, t0=0.0, t1=1e9, every=1.4, r=40.0, squash=0.26, color=(220, 230, 255), strength=0.5, life=2.6, width=1.0, n=1, spread=0.0, seed=0):
        """v6.3: rings spreading on water from (x, y): a new ring every `every` s, growing to radius r over `life` s and
        fading; squash = ry / rx (perspective). n sources scattered within `spread` px (rain on a lake, a struggle)."""
        g = np.random.default_rng(seed)
        src = [(x, y, 0.0)] if n <= 1 else [(x + g.uniform(-spread, spread), y + g.uniform(-spread, spread) * squash, g.uniform(0, every)) for _ in range(n)]
        self.ripples.append(dict(src=src, t0=t0, t1=t1, every=max(0.1, every), r=r, sq=squash, col=np.array(color, f32) / 255, k=strength,
                                 life=life, w=width))

    def _ripples(self, out, t):
        sc = self.cv.s; H, W = out.shape[:2]; F = 16
        for R in self.ripples:
            if not (R["t0"] <= t <= R["t1"] + R["life"]): continue
            buf = np.zeros((H, W), np.uint8)
            for (x, y, ph) in R["src"]:
                k0 = math.floor((t - R["t0"] - ph) / R["every"])
                for k in range(max(0, k0 - int(R["life"] / R["every"]) - 1), k0 + 1):
                    b = R["t0"] + ph + k * R["every"]
                    if b > R["t1"]: break
                    u = (t - b) / R["life"]
                    if not (0 <= u < 1): continue
                    rr = R["r"] * (0.15 + 0.85 * math.sqrt(u)); v = int(255 * (1 - u) ** 1.6)
                    cv2.ellipse(buf, (int(x * sc * F), int(y * sc * F)), (max(1, int(rr * sc * F)), max(1, int(rr * R["sq"] * sc * F))), 0, 0, 360, v,
                                max(1, int(round(R["w"] * sc))), cv2.LINE_AA, 4)
            ys, xs = np.nonzero(buf.any(1))[0], np.nonzero(buf.any(0))[0]
            if len(ys) == 0: continue
            sl = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
            env = min(1.0, (t - R["t0"]) / 0.6)
            sub = buf[sl].astype(f32) / 255; sub = sub + cv2.GaussianBlur(sub, (0, 0), 1.5 * sc) * f32(0.5)
            if not out.flags.writeable: out = out.copy()
            out[sl] += (sub * f32(R["k"] * env))[..., None] * R["col"]
        return out

    def pool(self, cx, cy, rx, ry, axis=None, strength=0.6, tint=(150, 160, 210), ripple=1.6, t0=0.0, fade=2.0, seed=None, rect=None):
        """an elliptical pool (logical) that reflects what is above `axis` (default: its top edge), with soft
        edges, darkened and tinted, and slow ripples. The reflection includes glow, so lights bloom in it."""
        if rect is not None:                  # v6.3: a soft-edged rectangle of water (a lake to the frame edges)
            x0, y0, x1, y1 = rect; cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        self.pools.append(dict(cx=cx, cy=cy, rx=rx, ry=ry, axis=axis if axis is not None else cy - ry, k=strength,
                               tint=np.array(tint, f32) / 255, rip=ripple, t0=t0, fade=fade, cache=None, rect=rect is not None))

    def _pools(self, t, S, Et, copied):
        cv = self.cv; sc = cv.s
        for P in self.pools:
            if t < P["t0"]: continue
            env = f32(min(1.0, (t - P["t0"]) / P["fade"]))
            if P["cache"] is None:
                X0, X1 = max(0, int((P["cx"] - P["rx"]) * sc)), min(cv.W, int((P["cx"] + P["rx"]) * sc))
                Y0, Y1 = max(0, int((P["cy"] - P["ry"]) * sc)), min(cv.H, int((P["cy"] + P["ry"]) * sc))
                yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(f32)
                if P.get("rect"):
                    ex_ = np.clip((P["rx"] - np.abs(xx / sc - P["cx"])) / 30.0, 0, 1); ey_ = np.clip((yy / sc - (P["cy"] - P["ry"])) / 6.0, 0, 1)
                    m = ex_ * ey_ * np.clip((P["cy"] + P["ry"] - yy / sc) / 12.0, 0, 1)
                else:
                    e = ((xx / sc - P["cx"]) / P["rx"]) ** 2 + ((yy / sc - P["cy"]) / P["ry"]) ** 2
                    m = np.clip((1 - e) * 4, 0, 1) ** 1.5
                P["cache"] = dict(box=(Y0, Y1, X0, X1), m=m[..., None].astype(f32), xx=xx, yy=yy)
            c = P["cache"]; Y0, Y1, X0, X1 = c["box"]; xx, yy = c["xx"], c["yy"]
            ax = P["axis"] * sc
            # mirrored source row, rippled: horizontal wobble grows with distance from the axis
            dist = (yy - ax)
            wob = P["rip"] * sc * (np.sin(yy / (3.2 * sc) + t * 1.7) * 0.6 + np.sin(yy / (1.3 * sc) - t * 2.9) * 0.4) * (0.3 + dist / (P["ry"] * 2 * sc))
            mx = (xx + wob).astype(np.float32); my = np.clip(2 * ax - yy, 0, cv.H - 1).astype(np.float32)
            if not copied: S, Et = S.copy(), Et.copy(); copied = True
            rS = cv2.remap(S, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            rE = cv2.remap(Et, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            fres = (1.0 - 0.45 * np.clip(dist / (P["ry"] * 2 * sc), 0, 1))[..., None]   # fainter far from the axis
            a = c["m"] * f32(P["k"]) * env
            sl = (slice(Y0, Y1), slice(X0, X1))
            S[sl] = S[sl] * (1 - a) + rS * P["tint"] * a * fres * 0.9
            Et[sl] = Et[sl] * (1 - a * 0.5) + rE * a * f32(0.6)
        return S, Et

    def _air(self, e4, t):
        h4, w4 = e4.shape[:2]
        for m in self.motes:
            if not (m["t0"] <= t <= m["t1"]): continue
            env = min(1, (t - m["t0"]) / 2.0, (m["t1"] - t) / 2.0)
            x0, y0, x1, y1 = m["box"]
            P = m["P"] + m["V"] * t + 6 * np.c_[np.sin(t * m["fr"] + m["ph"]), np.cos(t * m["fr"] * 0.7 + m["ph"])]
            P[:, 0] = x0 + (P[:, 0] - x0) % (x1 - x0); P[:, 1] = y0 + (P[:, 1] - y0) % (y1 - y0)
            fl = 0.55 + 0.45 * np.sin(t * 2.1 * m["fr"] + m["ph"] * 3)
            xi = np.clip((P[:, 0] / 4).astype(int), 0, w4 - 1); yi = np.clip((P[:, 1] / 4).astype(int), 0, h4 - 1)
            np.add.at(e4, (yi, xi), (m["s"] * fl * m["k"] * env)[:, None] * m["col"])

    def _rain(self, out, t):
        """v6.2: rain as thin luminous streaks drawn at full resolution, added before the tonemap"""
        sc = self.cv.s; H, W = out.shape[:2]
        for R in self.rains:
            if not (R["t0"] <= t <= R["t1"] + R["fade"]): continue
            env = min(1.0, (t - R["t0"]) / R["fade"], (R["t1"] + R["fade"] - t) / R["fade"]) if R["fade"] > 0 else 1.0
            if env <= 0: continue
            x0, y0, x1, y1 = R["box"]
            if R.get("kind") == "snow":
                out = self._snow(out, R, t, env); continue
            P = R["P"] + R["V"] * t
            P[:, 0] = x0 + (P[:, 0] - x0) % (x1 - x0); P[:, 1] = y0 + (P[:, 1] - y0) % (y1 - y0)
            u = R["V"] / (np.linalg.norm(R["V"], axis=1, keepdims=True) + 1e-9)
            Q = P - u * R["L"][:, None]
            buf = np.zeros((H, W), np.uint8)
            for (ax, ay), (bx, by), s_ in zip(P * sc * 16, Q * sc * 16, R["s"]):
                cv2.line(buf, (int(bx), int(by)), (int(ax), int(ay)), int(60 + 195 * s_), max(1, int(round(R["w"] * sc))), cv2.LINE_AA, 4)
            ys, xs = np.nonzero(buf.any(1))[0], np.nonzero(buf.any(0))[0]
            if len(ys) == 0: continue
            sl = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
            if not out.flags.writeable: out = out.copy()
            out[sl] += (buf[sl].astype(f32) * f32(R["k"] * env / 255))[..., None] * R["col"]
        return out

    def _snow(self, out, R, t, env):
        """v6.3: snowflakes drawn crisp at full resolution (the motes' quarter grid made them soft blurry dots):
        small ones are sharp round grains, larger ones six- (or four-) armed stars that turn as they fall, every
        flake swaying on its own phase; a faint 1-px soft core keeps the edges from aliasing."""
        sc = self.cv.s; H, W = out.shape[:2]; x0, y0, x1, y1 = R["box"]
        P = R["P"] + R["V"] * t
        P[:, 0] += R["sway"] * np.sin(t * R["fr"] + R["ph"])
        P[:, 0] = x0 + (P[:, 0] - x0) % (x1 - x0); P[:, 1] = y0 + (P[:, 1] - y0) % (y1 - y0)
        buf = np.zeros((H, W), np.uint8); F = 16
        for (x, y), s_, r, arms, a0, sp in zip(P * sc, R["s"], R["r"] * sc, R["arms"], R["rot"], R["spin"]):
            v = int(90 + 165 * s_); c = (int(x * F), int(y * F))
            if arms == 0 or r < 1.2 * sc:
                cv2.circle(buf, c, max(F // 2, int(r * 0.55 * F)), v, -1, cv2.LINE_AA, 4)
            else:
                a = a0 + sp * t
                for k in range(int(arms) // 2):
                    th = a + k * math.pi / (int(arms) // 2); dx, dy = math.cos(th) * r * F, math.sin(th) * r * F
                    cv2.line(buf, (int(c[0] - dx), int(c[1] - dy)), (int(c[0] + dx), int(c[1] + dy)), v, max(1, int(round(0.45 * sc))), cv2.LINE_AA, 4)
                cv2.circle(buf, c, max(F // 2, int(r * 0.28 * F)), v, -1, cv2.LINE_AA, 4)
        ys, xs = np.nonzero(buf.any(1))[0], np.nonzero(buf.any(0))[0]
        if len(ys) == 0: return out
        a, b, c0, d = max(0, ys[0] - 3), ys[-1] + 4, max(0, xs[0] - 3), xs[-1] + 4
        sub = buf[a:b, c0:d].astype(f32) / 255
        sub = sub + cv2.GaussianBlur(sub, (0, 0), 1.2 * sc) * f32(0.35)
        if not out.flags.writeable: out = out.copy()
        out[a:b, c0:d] += (sub * f32(R["k"] * env))[..., None] * R["col"]
        return out

    def _type(self, im, t):
        H, W = im.shape[:2]; out = None
        for T in self.texts:
            if not (T["t0"] <= t <= T["t1"] + T["fade_out"]): continue
            a = T["a"]; h, w = a.shape
            if T["per_word"] > 0:
                cols = np.zeros(w, f32)
                for i, (c0, c1) in enumerate(T["cuts"]):
                    cols[max(0, c0):max(0, c1)] = np.clip((t - T["t0"] - i * T["per_word"]) / T["fade"], 0, 1)
                cols[T["cuts"][-1][1]:] = cols[max(0, T["cuts"][-1][1] - 1)]
                k = cols[None, :]
            else:
                k = np.clip((t - T["t0"]) / T["fade"], 0, 1)
            if t > T["t1"]: k = k * max(0, 1 - (t - T["t1"]) / T["fade_out"])
            x, y = T["x"], T["y"]; X0, Y0, X1, Y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if X0 >= X1 or Y0 >= Y1: continue
            if out is None: out = im.astype(f32) / 255
            sl = (slice(Y0, Y1), slice(X0, X1)); asl = (slice(Y0 - y, Y1 - y), slice(X0 - x, X1 - x))
            kk = k if np.isscalar(k) else k[:, asl[1]]
            A = (a[asl] * kk)[..., None]
            R = out[sl]
            if T.get("sh") is not None: R *= (1 - T["sh"][asl] * kk)[..., None]
            if T["g"] is not None: R += (T["g"][asl] * kk)[..., None] * T["col"]
            R[:] = R * (1 - A) + T["col"] * A
        return im if out is None else (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # ------------------------------------------------------------ performance
    def _light(self, t, spec):
        a0, a1 = spec.get("light", (-2.2, -1.2))
        return a0 + (a1 - a0) * min(1, t / spec["duration"])

    def frame(self, t, spec):
        cv = self.cv; W, H = cv.W, cv.H; sc = cv.s
        lw, lh = cv.lw, cv.lh
        lit, reg = cv.composite(self._light(t, spec), spec.get("elev", 0.5))
        cap = f32(spec.get("glow_cap", 9.0))
        if self._vig is None:
            Y, X = np.mgrid[0:H, 0:W].astype(f32)
            self._vig = (1 - 0.35 * (((X - W / 2) / W) ** 2 + ((Y - H / 2) / H) ** 2) * 2)[..., None].astype(f32)
            self._vig4 = np.ascontiguousarray(cv2.resize(self._vig[..., 0], (lw // 4, lh // 4), interpolation=cv2.INTER_AREA)[..., None])
            g = np.random.default_rng(5)
            gs = spec.get("grain", 1.2)                 # static film grain: costs no bitrate, never crawls
            self._grain = np.ascontiguousarray(np.clip(g.normal(0, gs, (H, W)), -6, 6).astype(f32))
            self._S = None
        # static layer: lit paint + emitted light cores, vignetted. Updated only where paint changed.
        if self._S is None or self._Scap != cap:
            self._S = (lit + np.minimum(cv.Et, cap) * f32(0.8)) * self._vig; self._Scap = cap
        elif reg is not None:
            y0, y1, x0, x1 = reg
            self._S[y0:y1, x0:x1] = (lit[y0:y1, x0:x1] + np.minimum(cv.Et[y0:y1, x0:x1], cap) * f32(0.8)) * self._vig[y0:y1, x0:x1]
        S, Et = (self._S, cv.Et) if not self.motion else self._sprites(t, self._S, cv.Et, cap)
        if self.walkers: S, Et = self._walkers(t, S, Et, S is not self._S, cap)
        if self.lights: S, Et = self._lights(t, S, Et, S is not self._S)
        if self.pools: S, Et = self._pools(t, S, Et, S is not self._S)
        if self.flocks: S, Et = self._flocks(t, S, Et, S is not self._S)
        # HDR bloom: a mip pyramid of the emitted light, each level softly blurred, summed back up
        lv = np.minimum(cv2.resize(Et, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cap)
        levels = []
        for _ in range(6):
            levels.append(lv)
            if min(lv.shape[:2]) < 8: break
            lv = cv2.resize(lv, (lv.shape[1] // 2, lv.shape[0] // 2), interpolation=cv2.INTER_AREA)
        wts = spec.get("bloom", (0.55, 0.6, 0.55, 0.45, 0.35, 0.25))
        acc = None
        for k in range(len(levels) - 1, -1, -1):
            b = cv2.GaussianBlur(levels[k], (0, 0), 1.0) * f32(wts[k] if k < len(wts) else 0.2)
            acc = b if acc is None else b + cv2.resize(acc, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        # twinkles + drifting motes: point lights, bloomed on the logical quarter grid as before
        e4 = np.zeros((lh // 4, lw // 4, 3), f32)
        for ti, (x, y, col, r, t0, per, amp, s, ph) in enumerate(self.twinkles):
            if t < t0: continue
            k = s * min(1, (t - t0) / 0.8) * (1 - amp + amp * (0.5 + 0.5 * math.sin((t - t0) * 6.28 / per + ph)))
            if ti in self._tw_end:
                t1, fd = self._tw_end[ti]
                if t > t1: k *= max(0.0, 1 - (t - t1) / fd)
            xi, yi = int(x / 4), int(y / 4)
            if 0 <= xi < e4.shape[1] and 0 <= yi < e4.shape[0]:
                e4[yi, xi] += col * k * (r * r / 6)
        if self.motes: self._air(e4, t)
        pts = (cv2.GaussianBlur(e4, (0, 0), 1.2) * f32(1.2) + cv2.GaussianBlur(e4, (0, 0), 6) * f32(1.6)) * self._vig4
        acc = acc + cv2.resize(pts, (acc.shape[1], acc.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = cv2.add(S, cv2.resize(acc, (W, H), interpolation=cv2.INTER_LINEAR) * self._vig)
        if self.rains: out = self._rain(out, t)
        if self.ripples: out = self._ripples(out, t)
        im = np.empty((H, W, 3), np.uint8)
        z, x0, y0 = self._camera(t, spec)
        if abs(z - 1) > 1e-4 or abs(x0) > 0.01 or abs(y0) > 0.01:      # v4.4: crop+zoom fused into the tonemap
            fast.tonemap_cam(out, self._grain, im, f32(spec.get("white", 1.2)), float(z), float(x0), float(y0))
        else:
            fast.tonemap(out, self._grain, im, f32(spec.get("white", 1.2)))
        for fn in self.overlays: im = fn(im, t, (z, x0, y0))      # v5: shadow screens etc., under the type
        if self.texts: im = self._type(im, t)
        return im

    def overlay(self, fn):
        """v5: fn(im_uint8, t, (zoom, x0, y0)) -> im, run on every frame after the camera and before the type.
        Used by pigment.shadow to set a backlit shadow-theatre screen into (or over) the painting."""
        self.overlays.append(fn); return fn

    def _camera(self, t, spec):
        """(zoom, x0, y0) of the camera window in screen px; (1, 0, 0) when there is no camera move"""
        cam = spec.get("camera")
        if not cam: return 1.0, 0.0, 0.0
        W, H = self.cv.W, self.cv.H
        k = ease(t / spec["duration"]); a, b = cam
        z = a[0] + (b[0] - a[0]) * k
        cx = (a[1] + (b[1] - a[1]) * k) * W; cy = (a[2] + (b[2] - a[2]) * k) * H
        w, h = W / z, H / z
        return z, min(max(0, cx - w / 2), W - w), min(max(0, cy - h / 2), H - h)

    def frame_image(self, t, spec):
        return Image.fromarray(self.frame(t, spec))

    def render(self, out, spec, previews=None):
        fps, dur = spec.get("fps", 24), spec["duration"]
        order = sorted(self.strokes, key=lambda s: s.t0)
        nxt, active = 0, []
        ff = None
        if previews is None:
            enc = {"delivery": ["-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-tune", "film"],
                   "master": ["-preset", "slow", "-crf", "14", "-pix_fmt", "yuv444p10le"],
                   "draft": ["-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
                   # v4.3: chunks that are re-encoded later: 4.5x less x264 CPU than delivery, ~half the RAM, same fidelity
                   "intermediate": ["-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p"]}[
                   os.environ.get("PIGMENT_ENCODE") or spec.get("encode", "delivery")]
            import tempfile, shutil
            inter = (os.environ.get("PIGMENT_ENCODE") or spec.get("encode")) == "intermediate"
            if inter:      # v4.3: write beside the output (survives a sandbox reset); no faststart needed for concat
                tmp_out = out + ".partial.mp4"
            else:          # faststart needs a seekable local disk (fails on JuiceFS)
                tmp_out = os.path.join(tempfile.gettempdir(), "pigment_%d_%s" % (os.getpid(), os.path.basename(out)))
            vf = []
            if spec.get("out_size"): vf = ["-vf", "scale=%d:%d:flags=lanczos" % tuple(spec["out_size"])]
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{self.cv.W}x{self.cv.H}", "-r", str(fps), "-i", "-"] + vf + ["-c:v", "libx264"] + (["-threads", os.environ["PIGMENT_X264_THREADS"]] if os.environ.get("PIGMENT_X264_THREADS") else []) + enc +
                                  ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                   ] + ([] if inter else ["-movflags", "+faststart"]) + [tmp_out], stdin=subprocess.PIPE)
        prev = sorted(previews or [])
        if ff:
            q = queue.Queue(maxsize=8)
            werr = []
            def writer():                                   # v4.3: a dead ffmpeg no longer hangs the render
                while True:
                    buf = q.get()
                    if buf is None: break
                    if werr: continue
                    try: ff.stdin.write(buf)
                    except (BrokenPipeError, OSError) as e: werr.append(e)
            wt = threading.Thread(target=writer, daemon=True); wt.start()
        n = int(dur * fps)
        ch = os.environ.get("PIGMENT_CHUNK")            # v4: "k/N" composites and encodes only frames [k*n/N, (k+1)*n/N)
        f0, f1 = 0, n
        rg = os.environ.get("PIGMENT_RANGE")           # v4.3: "a:b" fractions of the film (cost-balanced chunks); wins over CHUNK
        if rg and ff:
            a_, b_ = (float(v) for v in rg.split(":"))
            f0, f1 = int(round(a_ * n)), int(round(b_ * n))
        elif ch and ff:
            kk, NN = (int(v) for v in ch.split("/"))
            f0, f1 = kk * n // NN, (kk + 1) * n // NN
        for i in range(f1):
            t = i / fps
            while nxt < len(order) and order[nxt].t0 <= t:
                active.append(order[nxt]); nxt += 1
            for st in active: st.paint(self.cv, t)
            active = [s for s in active if s.last < s.n - 1]
            self.cv.step_wet(1 / fps)
            if self.fades: self._apply_fades(t)
            if len(self.op_keys): self._apply_opacity(t)
            if ff and i >= f0:
                if werr: break
                q.put(self.frame(t, spec).tobytes())          # encoding overlaps with painting
                if i % 240 == 0: print(f"frame {i}/{n}", flush=True)
            elif prev and t + 1e-6 >= prev[0]:
                self.frame_image(t, spec).save(f"{out}_{prev.pop(0):05.1f}.png")
                if not prev: break
        if ff:
            q.put(None); wt.join()
            try: ff.stdin.close()
            except OSError: pass
            rc = ff.wait()
            if werr or rc != 0:
                raise RuntimeError(f"ffmpeg failed (exit {rc}): {werr[0] if werr else ''}; partial left at {tmp_out}")
            if inter: os.replace(tmp_out, out)
            else: shutil.move(tmp_out, out)
