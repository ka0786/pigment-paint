"""v4.3 accelerators (from the v4.2 code review, research/code_review_v4_2.md).
Installed by pigment/__init__.py unless PIGMENT_ACCEL=0. Each flag swaps in a faster, output-equivalent
version (at most 1 LSB on ~0.0005% of pixels, checked over the whole Nachiketa film):
  sprite  one fused numba pass per moving sheet (warp + occlusion + over) into reused buffers
  lit     lit_region with a prebuilt height map and per-layer "plane was written" flags
  alloc   lazy layer planes: no zero copies when the stack grows, all-zero planes skipped in fades (-0.7 GB/worker at 1440p)
  type    type composited only over the active text boxes
  bloom   fused bloom upsample in tonemap (slower on 1 thread: off by default)"""
import math, numpy as np, cv2
from numba import njit, prange
from . import painter as PM, canvas as CM, fast
f32 = np.float32
ease = PM.ease

# ---------------------------------------------------------------- P2: bloom upsample + vignette + add fused into tonemap
@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def tonemap_bloom(S, acc, vig, grain, out, white):
    H, W = grain.shape; h, w = acc.shape[0], acc.shape[1]
    sy = h / H; sx = w / W
    for y in prange(H):
        fy = (y + 0.5) * sy - 0.5
        iy = int(math.floor(fy)); wy = fy - iy
        y0 = min(max(iy, 0), h - 1); y1 = min(max(iy + 1, 0), h - 1)
        for x in range(W):
            fx = (x + 0.5) * sx - 0.5
            ix = int(math.floor(fx)); wx = fx - ix
            x0 = min(max(ix, 0), w - 1); x1 = min(max(ix + 1, 0), w - 1)
            v = vig[y, x, 0]
            r = S[y, x, 0] + ((acc[y0, x0, 0] * (1 - wx) + acc[y0, x1, 0] * wx) * (1 - wy) + (acc[y1, x0, 0] * (1 - wx) + acc[y1, x1, 0] * wx) * wy) * v
            g = S[y, x, 1] + ((acc[y0, x0, 1] * (1 - wx) + acc[y0, x1, 1] * wx) * (1 - wy) + (acc[y1, x0, 1] * (1 - wx) + acc[y1, x1, 1] * wx) * wy) * v
            b = S[y, x, 2] + ((acc[y0, x0, 2] * (1 - wx) + acc[y0, x1, 2] * wx) * (1 - wy) + (acc[y1, x0, 2] * (1 - wx) + acc[y1, x1, 2] * wx) * wy) * v
            m = max(r, max(g, b))
            if m > 0.8:
                mm = 0.8 + 0.2 * (1.0 - np.exp(-(m - 0.8) / 0.2))
                k = mm / m
                r *= k; g *= k; b *= k
                if m > 1.0:
                    ww = (m - 1.0) / (m - 1.0 + white)
                    r += (mm - r) * ww; g += (mm - g) * ww; b += (mm - b) * ww
            gr = grain[y, x]
            out[y, x, 0] = min(255, max(0, int(r * 255.0 + gr + 0.5)))
            out[y, x, 1] = min(255, max(0, int(g * 255.0 + gr + 0.5)))
            out[y, x, 2] = min(255, max(0, int(b * 255.0 + gr + 0.5)))

# ---------------------------------------------------------------- P3: moving sheet: inverse warp + occlusion + over, one pass
@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _bil(Z, c, u, v, h, w):
    iu = int(math.floor(u)); iv = int(math.floor(v)); fu = u - iu; fv = v - iv
    s = 0.0
    if 0 <= iv < h:
        if 0 <= iu < w: s += Z[iv, iu, c] * (1 - fu) * (1 - fv)
        if 0 <= iu + 1 < w: s += Z[iv, iu + 1, c] * fu * (1 - fv)
    if 0 <= iv + 1 < h:
        if 0 <= iu < w: s += Z[iv + 1, iu, c] * (1 - fu) * fv
        if 0 <= iu + 1 < w: s += Z[iv + 1, iu + 1, c] * fu * fv
    return s

@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def sprite_over(S, E, Y0, Y1, X0, X1, Mi, A3, RGB, EM, has_e, occ, has_occ, op, cap, vig):
    h, w = A3.shape[0], A3.shape[1]
    for y in prange(Y0, Y1):
        for x in range(X0, X1):
            u = Mi[0, 0] * x + Mi[0, 1] * y + Mi[0, 2]
            v = Mi[1, 0] * x + Mi[1, 1] * y + Mi[1, 2]
            if u <= -1.0 or v <= -1.0 or u >= w or v >= h: continue
            a = _bil(A3, 0, u, v, h, w) * op
            e0 = 0.0; e1 = 0.0; e2 = 0.0
            if has_e:
                e0 = _bil(EM, 0, u, v, h, w) * op; e1 = _bil(EM, 1, u, v, h, w) * op; e2 = _bil(EM, 2, u, v, h, w) * op
            if a <= 0.0 and e0 == 0.0 and e1 == 0.0 and e2 == 0.0: continue
            r0 = _bil(RGB, 0, u, v, h, w); r1 = _bil(RGB, 1, u, v, h, w); r2 = _bil(RGB, 2, u, v, h, w)
            if has_occ:
                k = 1.0 - occ[y - Y0, x - X0]
                a *= k; e0 *= k; e1 *= k; e2 *= k; r0 *= k; r1 *= k; r2 *= k
            vg = vig[y, x, 0]
            S[y, x, 0] = S[y, x, 0] * (1 - a) + (r0 * op + min(e0, cap) * 0.8) * vg
            S[y, x, 1] = S[y, x, 1] * (1 - a) + (r1 * op + min(e1, cap) * 0.8) * vg
            S[y, x, 2] = S[y, x, 2] * (1 - a) + (r2 * op + min(e2, cap) * 0.8) * vg
            E[y, x, 0] = E[y, x, 0] * (1 - a) + e0; E[y, x, 1] = E[y, x, 1] * (1 - a) + e1; E[y, x, 2] = E[y, x, 2] * (1 - a) + e2

def _sprites_fused(self, t, S, Et, cap):
    cv = self.cv; sc = cv.s
    lx, ly, lz, key = cv._lgt
    copied = False
    self._occ_frame = getattr(self, "_occ_frame", 0) + 1
    for li, L in enumerate(cv.layers):
        if not L.moving or L.op <= 1e-4: continue
        sp = L.sprite(lx, ly, lz, key)
        if sp is None: continue
        y0, y1, x0, x1 = sp["box"]
        m = self.motion[L.name]
        if m["pivot"] is None: m["pivot"] = ((x0 + x1) / 2 / sc, (y0 + y1) / 2 / sc)
        dx, dy, z, r = self._xform(L.name, t)
        px, py = m["pivot"][0] * sc, m["pivot"][1] * sc
        c, s_ = math.cos(r) * z, math.sin(r) * z
        ox, oy = x0 - px, y0 - py
        M = np.array([[c, -s_, px + dx * sc + c * ox - s_ * oy], [s_, c, py + dy * sc + s_ * ox + c * oy]], np.float64)
        h, w = y1 - y0, x1 - x0
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ M.T
        X0 = max(0, int(math.floor(corners[:, 0].min())) - 2); X1 = min(cv.W, int(math.ceil(corners[:, 0].max())) + 2)
        Y0 = max(0, int(math.floor(corners[:, 1].min())) - 2); Y1 = min(cv.H, int(math.ceil(corners[:, 1].max())) + 2)
        if X0 >= X1 or Y0 >= Y1: continue
        Mi = cv2.invertAffineTransform(M)
        if not copied:                                     # persistent work buffers: no 2 x 44 MB allocations per frame
            if getattr(self, "_Sw", None) is None: self._Sw, self._Ew = np.empty_like(S), np.empty_like(Et)
            np.copyto(self._Sw, S); np.copyto(self._Ew, Et); S, Et = self._Sw, self._Ew; copied = True
        if "has_e" not in sp or sp.get("_hv") is not sp["rgb"]:
            sp["has_e"] = bool(sp["e"].any()); sp["_hv"] = sp["rgb"]
        if sp.get("a3") is None or sp["a3"].shape[:2] != sp["a"].shape or sp.get("_a_src") is not sp["a"] or True:
            sp["a3"] = np.ascontiguousarray(sp["a"])[..., None]
        occ = self._occluder(li, Y0, Y1, X0, X1)
        sprite_over(S, Et, Y0, Y1, X0, X1, Mi, sp["a3"], sp["rgb"], sp["e"], sp["has_e"],
                    occ if occ is not None else np.zeros((1, 1), f32), occ is not None, float(L.op), float(cap), self._vig)
    return S, Et

# ---------------------------------------------------------------- P1: type only over the union of the active text boxes
def _type_union(self, im, t):
    H, W = im.shape[:2]; act = []
    for T in self.texts:
        if not (T["t0"] <= t <= T["t1"] + T["fade_out"]): continue
        h, w = T["a"].shape; x, y = T["x"], T["y"]
        X0, Y0, X1, Y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if X0 < X1 and Y0 < Y1: act.append((T, X0, Y0, X1, Y1))
    if not act: return im
    UX0 = min(a[1] for a in act); UY0 = min(a[2] for a in act); UX1 = max(a[3] for a in act); UY1 = max(a[4] for a in act)
    out = im[UY0:UY1, UX0:UX1].astype(f32) / 255
    for T, X0, Y0, X1, Y1 in act:
        a = T["a"]; h, w = a.shape; x, y = T["x"], T["y"]
        if T["per_word"] > 0:
            cols = np.zeros(w, f32)
            for i, (c0, c1) in enumerate(T["cuts"]):
                cols[max(0, c0):max(0, c1)] = np.clip((t - T["t0"] - i * T["per_word"]) / T["fade"], 0, 1)
            cols[T["cuts"][-1][1]:] = cols[max(0, T["cuts"][-1][1] - 1)]
            k = cols[None, :]
        else:
            k = np.clip((t - T["t0"]) / T["fade"], 0, 1)
        if t > T["t1"]: k = k * max(0, 1 - (t - T["t1"]) / T["fade_out"])
        sl = (slice(Y0 - UY0, Y1 - UY0), slice(X0 - UX0, X1 - UX0)); asl = (slice(Y0 - y, Y1 - y), slice(X0 - x, X1 - x))
        kk = k if np.isscalar(k) else k[:, asl[1]]
        A = (a[asl] * kk)[..., None]
        R = out[sl]
        if T.get("sh") is not None: R *= (1 - T["sh"][asl] * kk)[..., None]
        if T["g"] is not None: R += (T["g"][asl] * kk)[..., None] * T["col"]
        R[:] = R * (1 - A) + T["col"] * A
    if not im.flags.writeable: im = im.copy()
    im[UY0:UY1, UX0:UX1] = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return im

# ---------------------------------------------------------------- frame() with P2 (fused tail)
def frame_fused(self, t, spec):
    cv = self.cv; W, H = cv.W, cv.H; sc = cv.s
    lw, lh = cv.lw, cv.lh
    lit, reg = cv.composite(self._light(t, spec), spec.get("elev", 0.5))
    cap = f32(spec.get("glow_cap", 9.0))
    if not hasattr(self, "_vig"):
        Y, X = np.mgrid[0:H, 0:W].astype(f32)
        self._vig = (1 - 0.35 * (((X - W / 2) / W) ** 2 + ((Y - H / 2) / H) ** 2) * 2)[..., None].astype(f32)
        self._vig4 = np.ascontiguousarray(cv2.resize(self._vig[..., 0], (lw // 4, lh // 4), interpolation=cv2.INTER_AREA)[..., None])
        g = np.random.default_rng(5)
        gs = spec.get("grain", 1.2)
        self._grain = np.ascontiguousarray(np.clip(g.normal(0, gs, (H, W)), -6, 6).astype(f32))
        self._S = None
    if self._S is None or getattr(self, "_Scap", None) != cap:
        self._S = (lit + np.minimum(cv.Et, cap) * f32(0.8)) * self._vig; self._Scap = cap
    elif reg is not None:
        y0, y1, x0, x1 = reg
        self._S[y0:y1, x0:x1] = (lit[y0:y1, x0:x1] + np.minimum(cv.Et[y0:y1, x0:x1], cap) * f32(0.8)) * self._vig[y0:y1, x0:x1]
    S, Et = (self._S, cv.Et) if not self.motion else self._sprites(t, self._S, cv.Et, cap)
    if self.walkers: S, Et = self._walkers(t, S, Et, S is not self._S, cap)
    if self.lights: S, Et = self._lights(t, S, Et, S is not self._S)
    if self.pools: S, Et = self._pools(t, S, Et, S is not self._S)
    if self.flocks: S, Et = self._flocks(t, S, Et, S is not self._S)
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
    im = np.empty((H, W, 3), np.uint8)
    tonemap_bloom(S, np.ascontiguousarray(acc), self._vig, self._grain, im, f32(spec.get("white", 1.2)))
    cam = spec.get("camera")
    if cam:
        k = ease(t / spec["duration"]); a, b = cam
        z = a[0] + (b[0] - a[0]) * k
        cx = (a[1] + (b[1] - a[1]) * k) * W; cy = (a[2] + (b[2] - a[2]) * k) * H
        w, h = W / z, H / z
        x0 = min(max(0, cx - w / 2), W - w); y0 = min(max(0, cy - h / 2), H - h)
        if abs(z - 1) > 1e-4 or abs(x0) > 0.01 or abs(y0) > 0.01:
            M = np.array([[z, 0, -x0 * z], [0, z, -y0 * z]], np.float32)
            im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if self.texts: im = self._type(im, t)
    return im

# ---------------------------------------------------------------- P5: grow the stack without touching planes nobody painted
def _alloc_lazy(self, n, old=None):
    H, W = self.H, self.W
    shapes = dict(Ds=(n, H, W, 3), Cs=(n, H, W, 3), As=(n, H, W), Hs=(n, H, W), Gs=(n, H, W), Ms=(n, H, W), Es=(n, H, W, 3))
    for k, shp in shapes.items():
        v = np.zeros(shp, f32)                       # calloc: pages stay unbacked until written
        if old is not None:
            o = old[k]
            for i in range(len(o)):
                if o[i].any(): v[i] = o[i]           # copying zeros would back every page with RAM
            old[k] = None; del o                     # free the old stack before allocating the next
        setattr(self, k, v)
    for i, L in enumerate(self.layers):
        L.__dict__.update(D=self.Ds[i], C=self.Cs[i], A=self.As[i], Hh=self.Hs[i], G=self.Gs[i], metal=self.Ms[i], E=self.Es[i])
    b = self.layers[0]
    self.D, self.C, self.A, self.Hh, self.G, self.metal, self.E = b.D, b.C, b.A, b.Hh, b.G, b.metal, b.E

def add_layer_lazy(self, name, opacity=1.0):
    if name in self.names(): return self.layer(name)
    old = {k: getattr(self, k) for k in ("Ds", "Cs", "As", "Hs", "Gs", "Ms", "Es")}
    for k in old: setattr(self, k, None)
    for L in self.layers:
        for a in ("D", "C", "A", "Hh", "G", "metal", "E"): L.__dict__.pop(a, None)
    self.D = self.C = self.A = self.Hh = self.G = self.metal = self.E = None
    self.layers.append(CM.Layer(self, name, opacity))
    self._alloc(len(self.layers), old)
    self.mark_all()
    return self.layers[-1]

# fades also write D / metal of every sheet: skip planes that are still all-zero (0 * r == 0, identical)
def _apply_fades_lazy(self, t):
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
                for arr, rr in ((L.A, r), (L.D, r3), (L.Hh, r), (L.G, r), (L.metal, r)):
                    v = arr[sl]
                    if v.any(): v *= rr
            if "light" in F["what"]:
                v = L.E[sl]
                if v.any(): v *= r3
        for L in sheets:
            if L.moving: L.mark(y0, y1, x0, x1)
        cv.mark(y0, y1, x0, x1); cv.touched()


# ---------------------------------------------------------------- P4: lit_region with a prebuilt height map and per-layer plane flags
@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def lit_region2(y0, y1, x0, x1, paper, Ds, Cs, As, Hs, tooth, Gs, Ms, Es, ops, hasD, hasH, hasM, hasE, hbuf, lx, ly, lz, out, Et):
    """same maths as fast.lit_region; (1) the summed height of the region (+1 px border) is built once
    instead of 4x per pixel; (2) planes a layer never wrote (flags) and zero-opacity layers are skipped."""
    n, H, W = As.shape
    ya0 = max(0, y0 - 1); yb1 = min(H, y1 + 1); xa0 = max(0, x0 - 1); xb1 = min(W, x1 + 1)
    for y in prange(ya0, yb1):
        for x in range(xa0, xb1):
            h = tooth[y, x] * 0.12
            for i in range(n):
                if hasH[i] and ops[i] != 0.0:
                    h += Hs[i, y, x] * ops[i]
            hbuf[y - ya0, x - xa0] = h
    hx_, hy_, hz_ = lx, ly, lz + 1.0
    hn = np.sqrt(hx_ * hx_ + hy_ * hy_ + hz_ * hz_); hx_ /= hn; hy_ /= hn; hz_ /= hn
    base_s = 1.0 - 1.1 * lz
    for y in prange(y0, y1):
        ya = max(0, y - 1); yb = min(H - 1, y + 1)
        for x in range(x0, x1):
            xa = max(0, x - 1); xb = min(W - 1, x + 1)
            gx = (hbuf[y - ya0, xb - xa0] - hbuf[y - ya0, xa - xa0]) / (xb - xa)
            gy = (hbuf[yb - ya0, x - xa0] - hbuf[ya - ya0, x - xa0]) / (yb - ya)
            nx = -gx * 1.4; ny = -gy * 1.4
            inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
            nx *= inv; ny *= inv; nz = inv
            ndl = nx * lx + ny * ly + nz * lz
            shade = base_s + 1.1 * ndl
            c0 = paper[y, x, 0]; c1 = paper[y, x, 1]; c2 = paper[y, x, 2]
            g = 0.0; mt = 0.0; e0 = 0.0; e1 = 0.0; e2 = 0.0
            for i in range(n):
                o = ops[i]
                if o <= 0.0: continue
                if hasD[i]:
                    c0 *= np.exp(-Ds[i, y, x, 0] * o); c1 *= np.exp(-Ds[i, y, x, 1] * o); c2 *= np.exp(-Ds[i, y, x, 2] * o)
                a = As[i, y, x] * o
                if a > 0.0:
                    c0 = c0 * (1 - a) + Cs[i, y, x, 0] * a; c1 = c1 * (1 - a) + Cs[i, y, x, 1] * a; c2 = c2 * (1 - a) + Cs[i, y, x, 2] * a
                    if i > 0:
                        e0 *= 1 - a; e1 *= 1 - a; e2 *= 1 - a
                g += Gs[i, y, x] * o
                if hasM[i]: mt = max(mt, Ms[i, y, x] * o)
                if hasE[i]:
                    e0 += Es[i, y, x, 0] * o; e1 += Es[i, y, x, 1] * o; e2 += Es[i, y, x, 2] * o
            Et[y, x, 0] = e0; Et[y, x, 1] = e1; Et[y, x, 2] = e2
            out[y, x, 0] = c0 * shade; out[y, x, 1] = c1 * shade; out[y, x, 2] = c2 * shade
            if g > 0.02 or mt > 0.01:
                g = min(g, 1.0)
                ndh = nx * hx_ + ny * hy_ + nz * hz_
                ndh = min(1.0, max(0.0, ndh))
                n2 = ndh * ndh; n4 = n2 * n2; n8 = n4 * n4; n16 = n8 * n8; n64 = n16 * n16 * n16 * n16
                sp = n64 * (0.35 * g) + n16 * (1.6 * mt)
                cl = min(1.0, max(0.0, ndl))
                for c in range(3):
                    gc = 1.0 if c == 0 else (0.78 if c == 1 else 0.42)
                    wc = 1.0 if c == 0 else (0.97 if c == 1 else 0.9)
                    v = out[y, x, c] * (1 - 0.55 * mt)
                    v += gc * 0.45 * mt * ((0.6 + 0.8 * cl) * shade)
                    v += sp * (wc * (1 - mt) + gc * mt)
                    out[y, x, c] = v


PLANES = ("D", "H", "M", "E")
def _flags(cv):
    n = len(cv.layers)
    f = getattr(cv, "_has", None)
    if f is None or f.shape[1] != n: f = cv._has = np.zeros((4, n), np.bool_)
    return f
_KIND_WRITES = {0: ("H",), 1: (), 2: ("E",), 3: ("E",), 4: ("D",)}
def _wrap_lay(fn, body_arg):
    def w(kind, *a):
        r = fn(kind, *a)
        C = a[body_arg[0]]                      # the target sheet's C plane (a view into cv.Cs)
        for cv in list(_CANVASES):
            hit = False
            for i, L in enumerate(cv.layers):
                if L.__dict__.get("C") is C:
                    f = _flags(cv)
                    for p in _KIND_WRITES[kind]: f[PLANES.index(p), i] = True
                    if kind in (1, 2) and a[body_arg[1]] > 0: f[1, i] = True
                    hit = True; break
            if hit: break
        else:
            raise RuntimeError("lay target not found")
        return r
    return w
import weakref
_CANVASES = weakref.WeakSet()
_CV = [None]
_oinit = CM.Canvas.__init__
def _init(self, *a, **k):
    _oinit(self, *a, **k); _CANVASES.add(self)
CM.Canvas.__init__ = _init
def composite_flags(self, light_angle, light_elev=0.55):
    _CV[0] = self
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
    f = _flags(self)
    if getattr(self, "_hbuf", None) is None: self._hbuf = np.empty((self.H + 2, self.W + 2), f32)
    lit_region2(*reg, self.paper, self.Ds, self.Cs, self.As, self.Hs, self.tooth, self.Gs, self.Ms, self.Es, ops,
                f[0], f[1], f[2], f[3], self._hbuf, lx, ly, lz, self._lit, self.Et)
    return self._lit, reg

def apply(flags):
    if 'lit' in flags:
        CM.Canvas.composite = composite_flags
        PM.fast = type('F', (), {})()
        for k in dir(fast):
            if not k.startswith('__'): setattr(PM.fast, k, getattr(fast, k))
        # lay_ribbon(kind, i0, i1, cx, cy, rr, load, br, streak, soft, M, HB, my0, mx0, C, ..., p_op, p_body,...) ; C at a[13], p_body at a[22]
        PM.fast.lay_ribbon = _wrap_lay(fast.lay_ribbon, (13, 23))
        # lay_dabs(kind, k0, k1, cx, cy, du, bm, bh, bR, load, flow, C, ..., p_op, p_body) ; C at a[10], p_body at a[20]
        PM.fast.lay_dabs = _wrap_lay(fast.lay_dabs, (10, 20))
        _orig_dep = CM.Canvas._deposit
        def _dep(self, *a, **k):
            _flags(self)[0, 0] = True; return _orig_dep(self, *a, **k)
        CM.Canvas._deposit = _dep
    if "type" in flags: PM.Painter._type = _type_union
    if "bloom" in flags: PM.Painter.frame = frame_fused
    if "sprite" in flags: PM.Painter._sprites = _sprites_fused
    if "alloc" in flags:
        CM.Canvas._alloc = _alloc_lazy; CM.Canvas.add_layer = add_layer_lazy; PM.Painter._apply_fades = _apply_fades_lazy
