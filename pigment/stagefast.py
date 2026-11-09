"""
pigment.stagefast (v6.2): the shadow-theatre screen without full-frame numpy passes.

Stage.render used ~10 full-frame float passes per frame (a ones() keep buffer, L * keep, the hole-light field,
max(out - 0.9, 0), two resizes, the up-sampled lamp bloom) plus a full-frame uint16 screen blend: ~0.55 s per
frame at 2560x1440. Here:
  * each puppet multiplies the lit cloth only inside its own box (same product, same order);
  * hole light is bloomed only over the boxes of puppets with lit holes (8-px aligned crop, padded past the blur);
  * the lamp bloom is one fused numba pass (8x8 area average of max(out - 0.9, 0)), and its bilinear
    up-sampling is fused into the tonemap; the full-frame screen blend is one numba pass.
Output matches the numpy path to within 1-2 levels (float order); goldens unchanged. PIGMENT_ACCEL=0 keeps the old path.
"""
import math
import numpy as np
import cv2
from numba import njit, prange

f32 = np.float32


@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def down8_over(X, thr, out):
    """out[j, i] = mean over the 8x8 block of max(X - thr, 0) (== cv2 INTER_AREA when divisible)"""
    h, w = out.shape[0], out.shape[1]
    for j in prange(h):
        for i in range(w):
            a0 = 0.0; a1 = 0.0; a2 = 0.0
            for yy in range(j * 8, j * 8 + 8):
                for xx in range(i * 8, i * 8 + 8):
                    v = X[yy, xx, 0] - thr
                    if v > 0: a0 += v
                    v = X[yy, xx, 1] - thr
                    if v > 0: a1 += v
                    v = X[yy, xx, 2] - thr
                    if v > 0: a2 += v
            out[j, i, 0] = a0 / 64.0; out[j, i, 1] = a1 / 64.0; out[j, i, 2] = a2 / 64.0


@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def tonemap_up(X, small, k, grain, out, white):
    """X + k * bilinear_upsample(small) (cv2 INTER_LINEAR geometry), then pigment's tonemap + grain -> uint8"""
    H, W = grain.shape; h, w = small.shape[0], small.shape[1]
    sy = h / H; sx = w / W
    for y in prange(H):
        fy = (y + 0.5) * sy - 0.5
        if fy < 0: fy = 0.0
        iy = int(math.floor(fy)); wy = fy - iy
        y0 = min(iy, h - 1); y1 = min(iy + 1, h - 1)
        for x in range(W):
            fx = (x + 0.5) * sx - 0.5
            if fx < 0: fx = 0.0
            ix = int(math.floor(fx)); wx = fx - ix
            x0 = min(ix, w - 1); x1 = min(ix + 1, w - 1)
            r = X[y, x, 0] + k * ((small[y0, x0, 0] * (1 - wx) + small[y0, x1, 0] * wx) * (1 - wy) + (small[y1, x0, 0] * (1 - wx) + small[y1, x1, 0] * wx) * wy)
            g = X[y, x, 1] + k * ((small[y0, x0, 1] * (1 - wx) + small[y0, x1, 1] * wx) * (1 - wy) + (small[y1, x0, 1] * (1 - wx) + small[y1, x1, 1] * wx) * wy)
            b = X[y, x, 2] + k * ((small[y0, x0, 2] * (1 - wx) + small[y0, x1, 2] * wx) * (1 - wy) + (small[y1, x0, 2] * (1 - wx) + small[y1, x1, 2] * wx) * wy)
            m = max(r, max(g, b))
            if m > 0.8:
                mm = 0.8 + 0.2 * (1.0 - np.exp(-(m - 0.8) / 0.2))
                kk = mm / m
                r *= kk; g *= kk; b *= kk
                if m > 1.0:
                    ww = (m - 1.0) / (m - 1.0 + white)
                    r += (mm - r) * ww; g += (mm - g) * ww; b += (mm - b) * ww
            gr = grain[y, x]
            out[y, x, 0] = min(255, max(0, int(r * 255.0 + gr + 0.5)))
            out[y, x, 1] = min(255, max(0, int(g * 255.0 + gr + 0.5)))
            out[y, x, 2] = min(255, max(0, int(b * 255.0 + gr + 0.5)))


@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def screen_u8(im, st, o, out):
    """the full-frame stage: out = screen(im, st * o) on uint8, exactly as the numpy uint16 version"""
    H, W = im.shape[0], im.shape[1]
    for y in prange(H):
        for x in range(W):
            for c in range(3):
                b = st[y, x, c]
                if o < 1.0: b = int(np.float32(b) * np.float32(o))
                a = im[y, x, c]
                out[y, x, c] = 255 - ((255 - a) * (255 - b) + 127) // 255


def render(self, t):
    """fast Stage.render: linear RGB of the lit screen (h, w, 3)"""
    lv = self.lamp(t)
    if not hasattr(self, "_L0"): self._L0 = (self.base[..., None] * self.col).astype(f32)
    out = getattr(self, "_buf", None)
    if out is None: out = self._buf = np.empty_like(self._L0)
    np.multiply(self._L0, f32(lv), out=out)
    holes = []                                            # (box, E) of puppets whose holes are lit
    for pup in self.puppets:
        r = self._puppet(pup, t)
        if r is None: continue
        (Y0, Y1, X0, X1), D, Eh = r
        out[Y0:Y1, X0:X1] *= (1 - D)
        dm = None
        for k, (bx, E) in enumerate(holes):                # later hides cover earlier hole light where they overlap
            a0, a1, b0, b1 = max(Y0, bx[0]), min(Y1, bx[1]), max(X0, bx[2]), min(X1, bx[3])
            if a0 < a1 and b0 < b1:
                if dm is None: dm = D.max(-1)
                E[a0 - bx[0]:a1 - bx[0], b0 - bx[2]:b1 - bx[2]] *= (1 - dm[a0 - Y0:a1 - Y0, b0 - X0:b1 - X0])
        if Eh.any(): holes.append(((Y0, Y1, X0, X1), Eh.copy()))
    if holes:
        s = self.s; pad = int(64 * s)
        y0 = max(0, (min(b[0] for b, _ in holes) - pad) // 8 * 8); y1 = min(self.h, -(-(max(b[1] for b, _ in holes) + pad) // 8) * 8)
        x0 = max(0, (min(b[2] for b, _ in holes) - pad) // 8 * 8); x1 = min(self.w, -(-(max(b[3] for b, _ in holes) + pad) // 8) * 8)
        E = np.zeros((y1 - y0, x1 - x0), f32)
        for (Y0, Y1, X0, X1), Eh in holes:
            sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0))
            E[sl] = np.maximum(E[sl], Eh)
        L = self._L0[y0:y1, x0:x1] * f32(lv)
        hl = E[..., None] * L * f32(1.3)
        hh, ww = y1 - y0, x1 - x0; w2, h2 = ww // 2, hh // 2
        h2_ = cv2.resize(hl, (w2, h2), interpolation=cv2.INTER_AREA)
        b1 = cv2.GaussianBlur(h2_, (0, 0), 1.0 * s)
        h8 = cv2.resize(h2_, (max(1, ww // 8), max(1, hh // 8)), interpolation=cv2.INTER_AREA)
        b2 = cv2.resize(cv2.GaussianBlur(h8, (0, 0), 1.75 * s), (w2, h2), interpolation=cv2.INTER_LINEAR)
        out[y0:y1, x0:x1] += hl + cv2.resize(b1 * f32(0.9) + b2 * f32(2.0), (ww, hh), interpolation=cv2.INTER_LINEAR)
    return out


def image(self, t, white=1.2):
    X = render(self, t)
    if self.h % 8 or self.w % 8:                          # odd sizes: the original numpy bloom
        sm = cv2.resize(np.maximum(X - 0.9, 0), (max(1, self.w // 8), max(1, self.h // 8)), interpolation=cv2.INTER_AREA)
        X = X + cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3), (self.w, self.h), interpolation=cv2.INTER_LINEAR) * f32(0.6)
        im = np.empty((self.h, self.w, 3), np.uint8)
        from . import fast
        fast.tonemap(np.ascontiguousarray(X, dtype=f32), self.grain, im, f32(white)); return im
    sm = getattr(self, "_sm", None)
    if sm is None: sm = self._sm = np.empty((self.h // 8, self.w // 8, 3), f32)
    down8_over(X, f32(0.9), sm)
    bl = np.ascontiguousarray(cv2.GaussianBlur(sm, (0, 0), 3))
    im = np.empty((self.h, self.w, 3), np.uint8)
    tonemap_up(X, bl, f32(0.6), self.grain, im, f32(white))
    return im


def full_frame(self, painter, opacity=lambda t: 1.0):
    def fn(im, t, cam):
        o = float(opacity(t))
        st = self.image(t)
        if (st.shape[0], st.shape[1]) != im.shape[:2]: st = cv2.resize(st, (im.shape[1], im.shape[0]))
        out = np.empty_like(im)
        screen_u8(np.ascontiguousarray(im), st, o, out)
        return out
    painter.overlay(fn); return fn


def install(Stage):
    Stage.render = render; Stage.image = image; Stage.full_frame = full_frame
