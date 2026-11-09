"""
pigment.canvas — the physical surface.

Layers (all float32, full resolution unless noted):
  tooth   paper height (0..1). Drives granulation, dry-brush skipping, chalk catching, raking light.
  D       optical density of transparent media (watercolour, ink, charcoal). Colour = paper * exp(-D).
  C, A    opaque paint colour and coverage (gouache, oil, chalk, gold).
  Hh      paint body height (impasto). Lit by a moving light, so thick paint glints.
  G       gloss (oil glossy, gouache matte).  metal: gold-leaf mask.
  E       emitted light (the "light" medium). Bloomed.
  water, wp   (half res) the wet layer: water and suspended pigment. Pigment flows while wet,
              crowds to drying edges (edge darkening), settles into paper valleys (granulation).
"""
import math
import numpy as np
import cv2
from scipy import ndimage as ndi
from . import fast

f32 = np.float32


class Layer:
    """one sheet of the stack: its own paint (D, C, A), impasto Hh, gloss G, gold metal and glow E.
    Strokes paint into a layer; a layer can fade or be erased without touching the layers under it.
    Anything a medium asks for that a layer does not own (tooth, the wet layer...) comes from the canvas."""
    def __init__(self, cv, name, opacity=1.0):
        self.__dict__.update(cv=cv, name=name, op=float(opacity), box=None, moving=False, sdirty=None, spr=None)

    def __getattr__(self, k):
        return getattr(self.__dict__["cv"], k)

    def mark(self, y0, y1, x0, x1):
        b = self.box
        self.box = (y0, y1, x0, x1) if b is None else (min(b[0], y0), max(b[1], y1), min(b[2], x0), max(b[3], x1))
        if self.moving:                     # a moving sheet is lit on its own (sprite), never in the static stack
            d = self.sdirty
            self.sdirty = (y0, y1, x0, x1) if d is None else (min(d[0], y0), max(d[1], y1), min(d[2], x0), max(d[3], x1))
        else:
            self.cv.mark(y0, y1, x0, x1)

    def sprite(self, lx, ly, lz, key):
        """this sheet lit by itself, cropped to what it holds: (rgb premultiplied, alpha, glow, (y0, x0)) or None"""
        cv = self.cv
        if self.box is None: return None
        y0, y1, x0, x1 = self.box
        y0, x0 = max(0, y0 - 3), max(0, x0 - 3); y1, x1 = min(cv.H, y1 + 3), min(cv.W, x1 + 3)
        sp = self.spr
        if sp is None or sp["box"] != (y0, y1, x0, x1) or sp["key"] != key:
            h, w = y1 - y0, x1 - x0
            sp = dict(box=(y0, y1, x0, x1), key=key, rgb=np.zeros((h, w, 3), f32), e=np.zeros((h, w, 3), f32),
                      paper=np.zeros((h, w, 3), f32))
            reg = (0, h, 0, w)
        elif self.sdirty is not None:
            a0, a1, b0, b1 = self.sdirty
            reg = (max(0, a0 - 1 - y0), min(y1 - y0, a1 + 1 - y0), max(0, b0 - 1 - x0), min(x1 - x0, b1 + 1 - x0))
        else:
            return sp
        self.sdirty = None
        i = cv.layers.index(self)
        sl = (slice(i, i + 1), slice(y0, y1), slice(x0, x1))
        if reg[1] > reg[0] and reg[3] > reg[2]:
            fast.lit_region(*reg, sp["paper"], cv.Ds[sl], cv.Cs[sl], cv.As[sl], cv.Hs[sl], cv.tooth[y0:y1, x0:x1],
                            cv.Gs[sl], cv.Ms[sl], cv.Es[sl], np.ones(1), lx, ly, lz, sp["rgb"], sp["e"])
        sp["a"] = cv.As[i, y0:y1, x0:x1]
        self.spr = sp
        return sp

    def touched(self): self.cv.touched()
    def dyed(self): self.cv.dyed()


class Canvas:
    def __init__(self, W, H, paper=(236, 228, 210), seed=0, scale=1):
        """W, H are the LOGICAL size every score is written in. scale > 1 supersamples: the sheets are
        W*scale x H*scale pixels and the Painter multiplies coordinates, radii and type by scale."""
        self.s = int(scale); self.lw, self.lh = W, H
        W, H = W * self.s, H * self.s
        self.W, self.H = W, H
        rng = np.random.default_rng(seed)
        t = np.zeros((H, W), f32)
        for s, w in [(1, .30), (2, .30), (5, .22), (18, .18)]:
            s = s * self.s
            n = rng.random((H // s + 3, W // s + 3)).astype(f32)
            t += ndi.zoom(n, s, order=1)[:H, :W] * w
        fib = ndi.zoom(rng.random((H // (2 * self.s) + 3, W // (24 * self.s) + 3)).astype(f32), (2 * self.s, 24 * self.s), order=1)[:H, :W]
        t = t * 0.85 + fib * 0.15
        t = (t - t.min()) / (t.max() - t.min())
        self.tooth = t.astype(f32)
        self.paper = (np.array(paper, f32) / 255)[None, None] * (0.95 + 0.05 * self.tooth)[..., None]
        self.layers = [Layer(self, "base")]
        self._alloc(1)
        self.Et = np.zeros((H, W, 3), f32)      # emitted light of all layers, kept current by composite()
        h2, w2 = H // 2, W // 2
        self.water = np.zeros((h2, w2), f32)
        self.wp = np.zeros((h2, w2, 3), f32)
        self.tooth2 = self.tooth[::2, ::2][:h2, :w2].copy()
        self._hver, self._dver, self._occ_ver = 0, 0, 0
        self._wet_box = None
        self.dirty = None          # (y0, y1, x0, x1) changed since the last composite
        self._lit, self._lkey = None, None
        self.light_step = 0.004 * self.s    # light angle is re-lit in steps this small (invisible)
        self.evaporation = 0.035   # per second; lower = longer wet-in-wet time

    # -------------------------------------------------- layers
    def _alloc(self, n, old=None):
        H, W = self.H, self.W
        new = dict(Ds=np.zeros((n, H, W, 3), f32), Cs=np.zeros((n, H, W, 3), f32), As=np.zeros((n, H, W), f32),
                   Hs=np.zeros((n, H, W), f32), Gs=np.zeros((n, H, W), f32), Ms=np.zeros((n, H, W), f32),
                   Es=np.zeros((n, H, W, 3), f32))
        for k, v in new.items():
            if old is not None: v[:len(old[k])] = old[k]
            setattr(self, k, v)
        for i, L in enumerate(self.layers):
            L.__dict__.update(D=self.Ds[i], C=self.Cs[i], A=self.As[i], Hh=self.Hs[i], G=self.Gs[i], metal=self.Ms[i], E=self.Es[i])
        b = self.layers[0]                      # the base layer keeps the old names: cv.C, cv.D, ...
        self.D, self.C, self.A, self.Hh, self.G, self.metal, self.E = b.D, b.C, b.A, b.Hh, b.G, b.metal, b.E

    def add_layer(self, name, opacity=1.0):
        """a new sheet on top of the stack (about 48 MB at 1280x720)"""
        if name in self.names(): return self.layer(name)
        old = {k: getattr(self, k) for k in ("Ds", "Cs", "As", "Hs", "Gs", "Ms", "Es")}
        self.layers.append(Layer(self, name, opacity))
        self._alloc(len(self.layers), old)
        self.mark_all()
        return self.layers[-1]

    def names(self): return [L.name for L in self.layers]

    def layer(self, name=None):
        if name is None: return self.layers[0]
        for L in self.layers:
            if L.name == name: return L
        raise KeyError(f"no layer {name!r}; add it with add_layer")

    def set_opacity(self, name, op):
        L = self.layer(name)
        if abs(L.op - op) > 1e-5:
            L.op = float(op)
            if L.moving: return               # applied when the sprite is composited
            if L.box is not None: self.mark(*L.box)
            elif L is self.layers[0]: self.mark_all()

    # -------------------------------------------------- wet media physics
    def step_wet(self, dt):
        """wet-layer physics, run only inside the bounding box of wet paper"""
        if self._wet_box is None:
            return
        y0, y1, x0, x1 = self._wet_box
        h2, w2 = self.water.shape
        y0, x0 = max(0, y0 - 6), max(0, x0 - 6); y1, x1 = min(h2, y1 + 6), min(w2, x1 + 6)
        w = self.water[y0:y1, x0:x1]; wp = self.wp[y0:y1, x0:x1]; t2 = self.tooth2[y0:y1, x0:x1]
        if w.max() < 1e-3:
            self._deposit(wp.copy(), y0, x0); wp[:] = 0; self._wet_box = None
            return
        wb = cv2.GaussianBlur(w, (0, 0), 1.4, borderType=cv2.BORDER_REFLECT)
        wet = np.clip(w * (1 / 0.08), 0, 1)
        nw = np.maximum(w, wb * 0.92) * 0.6 + w * 0.4          # water creeps a little into dry paper
        pb = cv2.GaussianBlur(wp, (0, 0), 1.6, borderType=cv2.BORDER_REFLECT)
        wp += (pb - wp) * (0.55 * wet)[..., None]               # pigment diffuses while wet
        grad = np.abs(wb - w)
        dryness = np.clip(1 - nw * (1 / 0.25), 0, 1)           # rims form only as the wash dries
        rate = (0.006 + (2.5 * grad + 0.08 * (1 - t2)) * dryness) * (dt * 6)
        rate = np.where(nw < 0.02, f32(1.0), np.clip(rate, 0, 1)).astype(f32)
        dep = wp * rate[..., None]
        wp -= dep
        self._deposit(dep, y0, x0)
        nw = np.maximum(0, nw - dt * self.evaporation)
        nw[nw < 0.02] = 0
        self.water[y0:y1, x0:x1] = nw
        ys, xs = np.nonzero(nw > 0)
        self._wet_box = None if len(ys) == 0 and wp.max() < 1e-5 else \
            ((y0 + ys.min(), y0 + ys.max() + 1, x0 + xs.min(), x0 + xs.max() + 1) if len(ys) else (y0, y1, x0, x1))

    def wet_touch(self, sy, sx):
        b = (sy.start, sy.stop, sx.start, sx.stop)
        o = self._wet_box
        self._wet_box = b if o is None else (min(o[0], b[0]), max(o[1], b[1]), min(o[2], b[2]), max(o[3], b[3]))

    def _deposit(self, dep, y0=0, x0=0):
        h, w = dep.shape[:2]
        up = cv2.resize(dep, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
        Y0, X0 = y0 * 2, x0 * 2
        Y1, X1 = min(self.H, Y0 + h * 2), min(self.W, X0 + w * 2)
        gran = (0.65 + 0.7 * (1 - self.tooth[Y0:Y1, X0:X1]))[..., None]   # pigment settles in valleys
        self.D[Y0:Y1, X0:X1] += up[:Y1 - Y0, :X1 - X0] * gran
        self._dver += 1
        self.mark(Y0, Y1, X0, X1)

    # -------------------------------------------------- look
    def mark(self, y0, y1, x0, x1):
        self._occ_ver += 1       # v4.2: invalidates moving-sheet occluders
        d = self.dirty
        self.dirty = (y0, y1, x0, x1) if d is None else (min(d[0], y0), max(d[1], y1), min(d[2], x0), max(d[3], x1))

    def mark_all(self):
        """call after editing canvas arrays directly (outside strokes)"""
        self.dirty = (0, self.H, 0, self.W)

    def composite(self, light_angle, light_elev=0.55):
        """lit colour of the canvas. Incremental: only the rectangle paint touched since the last call is
        recomputed, unless the light moved a whole step. Returns (image, region) where region is the
        rectangle that changed, or None. The image is a cache: do not modify it."""
        q = int(round(light_angle / self.light_step))
        key = (q, round(light_elev, 4))
        a = q * self.light_step
        lx, ly, lz = math.cos(a) * (1 - light_elev), math.sin(a) * (1 - light_elev), light_elev
        ln = math.sqrt(lx * lx + ly * ly + lz * lz); lx, ly, lz = lx / ln, ly / ln, lz / ln
        if self._lit is None or key != self._lkey:
            if self._lit is None: self._lit = np.zeros((self.H, self.W, 3), f32)
            reg = (0, self.H, 0, self.W); self._lkey = key
        elif self.dirty is not None:
            y0, y1, x0, x1 = self.dirty
            reg = (max(0, y0 - 1), min(self.H, y1 + 1), max(0, x0 - 1), min(self.W, x1 + 1))
        else:
            return self._lit, None
        self.dirty = None
        ops = np.array([0.0 if L.moving else L.op for L in self.layers], np.float64)
        self._lgt = (lx, ly, lz, key)
        fast.lit_region(*reg, self.paper, self.Ds, self.Cs, self.As, self.Hs, self.tooth, self.Gs, self.Ms, self.Es, ops,
                        lx, ly, lz, self._lit, self.Et)
        return self._lit, reg

    def touched(self): self.cv.touched()
    def dyed(self): self.cv.dyed()


class Canvas:
    def __init__(self, W, H, paper=(236, 228, 210), seed=0, scale=1):
        """W, H are the LOGICAL size every score is written in. scale > 1 supersamples: the sheets are
        W*scale x H*scale pixels and the Painter multiplies coordinates, radii and type by scale."""
        self.s = int(scale); self.lw, self.lh = W, H
        W, H = W * self.s, H * self.s
        self.W, self.H = W, H
        rng = np.random.default_rng(seed)
        t = np.zeros((H, W), f32)
        for s, w in [(1, .30), (2, .30), (5, .22), (18, .18)]:
            s = s * self.s
            n = rng.random((H // s + 3, W // s + 3)).astype(f32)
            t += ndi.zoom(n, s, order=1)[:H, :W] * w
        fib = ndi.zoom(rng.random((H // (2 * self.s) + 3, W // (24 * self.s) + 3)).astype(f32), (2 * self.s, 24 * self.s), order=1)[:H, :W]
        t = t * 0.85 + fib * 0.15
        t = (t - t.min()) / (t.max() - t.min())
        self.tooth = t.astype(f32)
        self.paper = (np.array(paper, f32) / 255)[None, None] * (0.95 + 0.05 * self.tooth)[..., None]
        self.layers = [Layer(self, "base")]
        self._alloc(1)
        self.Et = np.zeros((H, W, 3), f32)      # emitted light of all layers, kept current by composite()
        h2, w2 = H // 2, W // 2
        self.water = np.zeros((h2, w2), f32)
        self.wp = np.zeros((h2, w2, 3), f32)
        self.tooth2 = self.tooth[::2, ::2][:h2, :w2].copy()
        self._hver, self._dver, self._occ_ver = 0, 0, 0
        self._wet_box = None
        self.dirty = None          # (y0, y1, x0, x1) changed since the last composite
        self._lit, self._lkey = None, None
        self.light_step = 0.004 * self.s    # light angle is re-lit in steps this small (invisible)
        self.evaporation = 0.035   # per second; lower = longer wet-in-wet time

    # -------------------------------------------------- layers
    def _alloc(self, n, old=None):
        H, W = self.H, self.W
        new = dict(Ds=np.zeros((n, H, W, 3), f32), Cs=np.zeros((n, H, W, 3), f32), As=np.zeros((n, H, W), f32),
                   Hs=np.zeros((n, H, W), f32), Gs=np.zeros((n, H, W), f32), Ms=np.zeros((n, H, W), f32),
                   Es=np.zeros((n, H, W, 3), f32))
        for k, v in new.items():
            if old is not None: v[:len(old[k])] = old[k]
            setattr(self, k, v)
        for i, L in enumerate(self.layers):
            L.__dict__.update(D=self.Ds[i], C=self.Cs[i], A=self.As[i], Hh=self.Hs[i], G=self.Gs[i], metal=self.Ms[i], E=self.Es[i])
        b = self.layers[0]                      # the base layer keeps the old names: cv.C, cv.D, ...
        self.D, self.C, self.A, self.Hh, self.G, self.metal, self.E = b.D, b.C, b.A, b.Hh, b.G, b.metal, b.E

    def add_layer(self, name, opacity=1.0):
        """a new sheet on top of the stack (about 48 MB at 1280x720)"""
        if name in self.names(): return self.layer(name)
        old = {k: getattr(self, k) for k in ("Ds", "Cs", "As", "Hs", "Gs", "Ms", "Es")}
        self.layers.append(Layer(self, name, opacity))
        self._alloc(len(self.layers), old)
        self.mark_all()
        return self.layers[-1]

    def names(self): return [L.name for L in self.layers]

    def layer(self, name=None):
        if name is None: return self.layers[0]
        for L in self.layers:
            if L.name == name: return L
        raise KeyError(f"no layer {name!r}; add it with add_layer")

    def set_opacity(self, name, op):
        L = self.layer(name)
        if abs(L.op - op) > 1e-5:
            L.op = float(op)
            if L.moving: return               # applied when the sprite is composited
            if L.box is not None: self.mark(*L.box)
            elif L is self.layers[0]: self.mark_all()

    # -------------------------------------------------- wet media physics
    def step_wet(self, dt):
        """wet-layer physics, run only inside the bounding box of wet paper"""
        if self._wet_box is None:
            return
        y0, y1, x0, x1 = self._wet_box
        h2, w2 = self.water.shape
        y0, x0 = max(0, y0 - 6), max(0, x0 - 6); y1, x1 = min(h2, y1 + 6), min(w2, x1 + 6)
        w = self.water[y0:y1, x0:x1]; wp = self.wp[y0:y1, x0:x1]; t2 = self.tooth2[y0:y1, x0:x1]
        if w.max() < 1e-3:
            self._deposit(wp.copy(), y0, x0); wp[:] = 0; self._wet_box = None
            return
        wb = cv2.GaussianBlur(w, (0, 0), 1.4, borderType=cv2.BORDER_REFLECT)
        wet = np.clip(w * (1 / 0.08), 0, 1)
        nw = np.maximum(w, wb * 0.92) * 0.6 + w * 0.4          # water creeps a little into dry paper
        pb = cv2.GaussianBlur(wp, (0, 0), 1.6, borderType=cv2.BORDER_REFLECT)
        wp += (pb - wp) * (0.55 * wet)[..., None]               # pigment diffuses while wet
        grad = np.abs(wb - w)
        dryness = np.clip(1 - nw * (1 / 0.25), 0, 1)           # rims form only as the wash dries
        rate = (0.006 + (2.5 * grad + 0.08 * (1 - t2)) * dryness) * (dt * 6)
        rate = np.where(nw < 0.02, f32(1.0), np.clip(rate, 0, 1)).astype(f32)
        dep = wp * rate[..., None]
        wp -= dep
        self._deposit(dep, y0, x0)
        nw = np.maximum(0, nw - dt * self.evaporation)
        nw[nw < 0.02] = 0
        self.water[y0:y1, x0:x1] = nw
        ys, xs = np.nonzero(nw > 0)
        self._wet_box = None if len(ys) == 0 and wp.max() < 1e-5 else \
            ((y0 + ys.min(), y0 + ys.max() + 1, x0 + xs.min(), x0 + xs.max() + 1) if len(ys) else (y0, y1, x0, x1))

    def wet_touch(self, sy, sx):
        b = (sy.start, sy.stop, sx.start, sx.stop)
        o = self._wet_box
        self._wet_box = b if o is None else (min(o[0], b[0]), max(o[1], b[1]), min(o[2], b[2]), max(o[3], b[3]))

    def _deposit(self, dep, y0=0, x0=0):
        h, w = dep.shape[:2]
        up = cv2.resize(dep, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
        Y0, X0 = y0 * 2, x0 * 2
        Y1, X1 = min(self.H, Y0 + h * 2), min(self.W, X0 + w * 2)
        gran = (0.65 + 0.7 * (1 - self.tooth[Y0:Y1, X0:X1]))[..., None]   # pigment settles in valleys
        self.D[Y0:Y1, X0:X1] += up[:Y1 - Y0, :X1 - X0] * gran
        self._dver += 1
        self.mark(Y0, Y1, X0, X1)

    # -------------------------------------------------- look
    def mark(self, y0, y1, x0, x1):
        self._occ_ver += 1       # v4.2: invalidates moving-sheet occluders
        d = self.dirty
        self.dirty = (y0, y1, x0, x1) if d is None else (min(d[0], y0), max(d[1], y1), min(d[2], x0), max(d[3], x1))

    def mark_all(self):
        """call after editing canvas arrays directly (outside strokes)"""
        self.dirty = (0, self.H, 0, self.W)

    def composite(self, light_angle, light_elev=0.55):
        """lit colour of the canvas. Incremental: only the rectangle paint touched since the last call is
        recomputed, unless the light moved a whole step. Returns (image, region) where region is the
        rectangle that changed, or None. The image is a cache: do not modify it."""
        q = int(round(light_angle / self.light_step))
        key = (q, round(light_elev, 4))
        a = q * self.light_step
        lx, ly, lz = math.cos(a) * (1 - light_elev), math.sin(a) * (1 - light_elev), light_elev
        ln = math.sqrt(lx * lx + ly * ly + lz * lz); lx, ly, lz = lx / ln, ly / ln, lz / ln
        if self._lit is None or key != self._lkey:
            if self._lit is None: self._lit = np.zeros((self.H, self.W, 3), f32)
            reg = (0, self.H, 0, self.W); self._lkey = key
        elif self.dirty is not None:
            y0, y1, x0, x1 = self.dirty
            reg = (max(0, y0 - 1), min(self.H, y1 + 1), max(0, x0 - 1), min(self.W, x1 + 1))
        else:
            return self._lit, None
        self.dirty = None
        ops = np.array([0.0 if L.moving else L.op for L in self.layers], np.float64)
        self._lgt = (lx, ly, lz, key)
        fast.lit_region(*reg, self.paper, self.Ds, self.Cs, self.As, self.Hs, self.tooth, self.Gs, self.Ms, self.Es, ops,
                        lx, ly, lz, self._lit, self.Et)
        return self._lit, reg

    def _shiny_bbox(self):
        if getattr(self, "_sb_ver", None) != self._base_ver:
            self._sb_ver = self._base_ver
            ys, xs = np.nonzero(self._shiny)
            self._sbbox = None if len(ys) == 0 else (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        return self._sbbox

    # v4.4: hooks called after height / transparent-pigment changes. Versions are kept for tools that
    # want to cache derived maps; nothing in the engine reads them today.
    def touched(self):
        self._hver += 1

    def dyed(self):
        self._dver += 1
