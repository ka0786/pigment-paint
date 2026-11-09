import math
"""
pigment.fast — compiled dab kernels (numba). A stroke's dabs for one frame are laid in a single call
instead of one Python call per dab. Same maths as the Python media in tools.py, so results match.

kinds: 0 Oil  1 Gouache  2 Luminous  3 Light  4 Ink
"""
import numpy as np
try:
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:                                   # engine still runs (slower) without numba
    HAVE_NUMBA = False
    def njit(*a, **k):
        def d(f): return f
        return d if not (a and callable(a[0])) else a[0]
    prange = range

f32 = np.float32


@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _samp(Bk, u, ly, lx, S):
    """bilinear read of stamp u at a fractional position: dabs land at their exact sub-pixel centre"""
    iy = int(np.floor(ly)); ix = int(np.floor(lx)); fy = ly - iy; fx = lx - ix
    v = 0.0
    if 0 <= iy < S:
        if 0 <= ix < S: v += Bk[u, iy, ix] * (1 - fy) * (1 - fx)
        if 0 <= ix + 1 < S: v += Bk[u, iy, ix + 1] * (1 - fy) * fx
    if 0 <= iy + 1 < S:
        if 0 <= ix < S: v += Bk[u, iy + 1, ix] * fy * (1 - fx)
        if 0 <= ix + 1 < S: v += Bk[u, iy + 1, ix + 1] * fy * fx
    return v


@njit(cache=True, fastmath=True, nogil=True)
def lay_dabs(kind, k0, k1, cx, cy, du, bank_m, bank_h, bank_R, load, flow,
             C, A, Hh, G, E, D, tooth, color, K, p_op, p_body, p_pick, p_gloss, p_glow, p_str, drybrush):
    """lay dabs k0..k1-1 of one stroke. Returns dirty box (y0, y1, x0, x1) or y0 = -1 if nothing landed."""
    H, W = A.shape
    SB = bank_m.shape[1]
    by0, by1, bx0, bx1 = H, -1, W, -1
    for k in range(k0, k1):
        u = du[k]; R = bank_R[u]
        fxk = cx[k]; fyk = cy[k]
        ox = R - fxk; oy = R - fyk                     # pixel x -> stamp coord x + ox
        cx0 = max(0, int(np.floor(fxk - R))); cy0 = max(0, int(np.floor(fyk - R)))
        cx1 = min(W, int(np.floor(fxk + R)) + 2); cy1 = min(H, int(np.floor(fyk + R)) + 2)
        if cx0 >= cx1 or cy0 >= cy1:
            continue
        ld = load[k]; fl = flow[k]
        if kind == 0:
            amul = min(1.0, p_op * (0.4 + 0.6 * ld))
            hb = p_body * (0.5 + 0.5 * ld)
        elif kind == 1:
            amul = p_op * (0.35 + 0.65 * ld)
            # _opaque skips a dab that lays nothing visible
            anyv = False
            for y in range(cy0, cy1):
                for x in range(cx0, cx1):
                    m = _samp(bank_m, u, y + oy, x + ox, SB)
                    if drybrush > 0:
                        g = (tooth[y, x] - (1 - ld) * drybrush) / 0.15
                        m *= min(1.0, max(0.0, g))
                    if min(1.0, max(0.0, m * amul)) > 0.01:
                        anyv = True; break
                if anyv: break
            if not anyv: continue
        elif kind == 2:
            amul = p_op * 1.4
            anyv = False
            for y in range(cy0, cy1):
                for x in range(cx0, cx1):
                    m = _samp(bank_m, u, y + oy, x + ox, SB)
                    if drybrush > 0:
                        g = (tooth[y, x] - (1 - ld) * drybrush) / 0.15
                        m *= min(1.0, max(0.0, g))
                    if min(1.0, max(0.0, m * amul)) > 0.01:
                        anyv = True; break
                if anyv: break
            # the glow still lands even when the core is too faint
        for y in range(cy0, cy1):
            for x in range(cx0, cx1):
                m = _samp(bank_m, u, y + oy, x + ox, SB)
                if m <= 0.0: continue
                if drybrush > 0:
                    g = (tooth[y, x] - (1 - ld) * drybrush) / 0.15
                    m *= min(1.0, max(0.0, g))
                    if m <= 0.0: continue
                if kind == 0:
                    a = m * amul; Aa = A[y, x]
                    for c in range(3):
                        cc = C[y, x, c]
                        if p_pick > 0:
                            C[y, x, c] = cc + (color[c] + (cc - color[c]) * (Aa * p_pick) - cc) * a
                        else:
                            C[y, x, c] = cc + (color[c] - cc) * a
                    A[y, x] = Aa + (1 - Aa) * a
                    Hh[y, x] += (_samp(bank_h, u, y + oy, x + ox, SB) * hb - 0.5 * Hh[y, x]) * (a * fl)
                    G[y, x] += (0.85 - G[y, x]) * a
                elif kind == 1 or kind == 2:
                    a = min(1.0, max(0.0, m * amul))
                    if kind == 2 or anyv:
                        if (kind == 1) or anyv:
                            for c in range(3):
                                C[y, x, c] += (color[c] - C[y, x, c]) * a
                            A[y, x] = A[y, x] + (1 - A[y, x]) * a
                            if p_body > 0:
                                Hh[y, x] += a * _samp(bank_h, u, y + oy, x + ox, SB) * p_body * fl
                            G[y, x] += (p_gloss - G[y, x]) * a
                    if kind == 2:
                        s = m * p_glow * fl
                        for c in range(3): E[y, x, c] += s * color[c]
                elif kind == 3:
                    s = m * p_str * ld * fl
                    for c in range(3): E[y, x, c] += s * color[c]
                else:
                    s = m * p_str * ld * fl
                    for c in range(3): D[y, x, c] += s * K[c]
        by0 = min(by0, cy0); by1 = max(by1, cy1); bx0 = min(bx0, cx0); bx1 = max(bx1, cx1)
    if by1 < 0:
        return -1, 0, 0, 0
    return by0, by1, bx0, bx1


@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _height(Hs, tooth, ops, y, x):
    h = tooth[y, x] * 0.12
    for i in range(Hs.shape[0]):
        h += Hs[i, y, x] * ops[i]
    return h


@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def lit_region(y0, y1, x0, x1, paper, Ds, Cs, As, Hs, tooth, Gs, Ms, Es, ops, lx, ly, lz, out, Et):
    """colour + raking light (+ gloss / gold specular) for one rectangle, through the layer stack
    (bottom to top: transparent media darken, opaque paint covers, each scaled by the layer's opacity).
    Also writes the stack's emitted light into Et. Normals use central differences like np.gradient."""
    n, H, W = As.shape
    hx_, hy_, hz_ = lx, ly, lz + 1.0
    hn = np.sqrt(hx_ * hx_ + hy_ * hy_ + hz_ * hz_); hx_ /= hn; hy_ /= hn; hz_ /= hn
    base_s = 1.0 - 1.1 * lz
    for y in prange(y0, y1):
        ya = max(0, y - 1); yb = min(H - 1, y + 1)
        for x in range(x0, x1):
            xa = max(0, x - 1); xb = min(W - 1, x + 1)
            gx = (_height(Hs, tooth, ops, y, xb) - _height(Hs, tooth, ops, y, xa)) / (xb - xa)
            gy = (_height(Hs, tooth, ops, yb, x) - _height(Hs, tooth, ops, ya, x)) / (yb - ya)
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
                c0 *= np.exp(-Ds[i, y, x, 0] * o); c1 *= np.exp(-Ds[i, y, x, 1] * o); c2 *= np.exp(-Ds[i, y, x, 2] * o)
                a = As[i, y, x] * o
                if a > 0.0:
                    c0 = c0 * (1 - a) + Cs[i, y, x, 0] * a; c1 = c1 * (1 - a) + Cs[i, y, x, 1] * a; c2 = c2 * (1 - a) + Cs[i, y, x, 2] * a
                    if i > 0:                       # opaque paint on an upper sheet hides the glow beneath
                        e0 *= 1 - a; e1 *= 1 - a; e2 *= 1 - a
                g += Gs[i, y, x] * o; mt = max(mt, Ms[i, y, x] * o)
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


@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def tonemap(X, grain, out, white):
    """hue-preserving filmic shoulder on the brightest channel; light past 1.0 goes white-hot
    (its core desaturates toward white while the halo keeps its colour). Adds static grain, writes uint8."""
    H, W = grain.shape
    for y in prange(H):
        for x in range(W):
            r = X[y, x, 0]; g = X[y, x, 1]; b = X[y, x, 2]
            m = max(r, max(g, b))
            if m > 0.8:
                mm = 0.8 + 0.2 * (1.0 - np.exp(-(m - 0.8) / 0.2))
                k = mm / m
                r *= k; g *= k; b *= k
                if m > 1.0:
                    w = (m - 1.0) / (m - 1.0 + white)
                    r += (mm - r) * w; g += (mm - g) * w; b += (mm - b) * w
            gr = grain[y, x]
            out[y, x, 0] = min(255, max(0, int(r * 255.0 + gr + 0.5)))
            out[y, x, 1] = min(255, max(0, int(g * 255.0 + gr + 0.5)))
            out[y, x, 2] = min(255, max(0, int(b * 255.0 + gr + 0.5)))


@njit(cache=True, fastmath=True, nogil=True, parallel=True)
def tonemap_cam(X, grain, out, white, z, x0, y0):
    """v4.4: tonemap fused with the camera crop+zoom. Each output pixel samples the float frame at
    (x/z + x0, y/z + y0) bilinearly (edges reflected like the old uint8 warp), then tonemaps and adds grain at
    the output pixel, so grain is never interpolated and the full-frame uint8 warp disappears."""
    H, W = grain.shape
    iz = 1.0 / z
    for y in prange(H):
        v = (y + 0.0) * iz + y0
        iv = int(math.floor(v)); fv = v - iv
        va = min(max(iv, 0), H - 1); vb = min(max(iv + 1, 0), H - 1)
        for x in range(W):
            u = (x + 0.0) * iz + x0
            iu = int(math.floor(u)); fu = u - iu
            ua = min(max(iu, 0), W - 1); ub = min(max(iu + 1, 0), W - 1)
            w00 = (1 - fu) * (1 - fv); w01 = fu * (1 - fv); w10 = (1 - fu) * fv; w11 = fu * fv
            r = X[va, ua, 0] * w00 + X[va, ub, 0] * w01 + X[vb, ua, 0] * w10 + X[vb, ub, 0] * w11
            g = X[va, ua, 1] * w00 + X[va, ub, 1] * w01 + X[vb, ua, 1] * w10 + X[vb, ub, 1] * w11
            b = X[va, ua, 2] * w00 + X[va, ub, 2] * w01 + X[vb, ua, 2] * w10 + X[vb, ub, 2] * w11
            m = max(r, max(g, b))
            if m > 0.8:
                mm = 0.8 + 0.2 * (1.0 - np.exp(-(m - 0.8) / 0.2))
                k = mm / m
                r *= k; g *= k; b *= k
                if m > 1.0:
                    w = (m - 1.0) / (m - 1.0 + white)
                    r += (mm - r) * w; g += (mm - g) * w; b += (mm - b) * w
            gr = grain[y, x]
            out[y, x, 0] = min(255, max(0, int(r * 255.0 + gr + 0.5)))
            out[y, x, 1] = min(255, max(0, int(g * 255.0 + gr + 0.5)))
            out[y, x, 2] = min(255, max(0, int(b * 255.0 + gr + 0.5)))


# ---------------------------------------------------------------- v3.1: ribbons + pigment mixing
@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _ks(r):
    r = min(1.0, max(0.004, r))
    return (1.0 - r) * (1.0 - r) / (2.0 * r)


@njit(cache=True, fastmath=True, nogil=True, inline="always")
def _km_mix(c0, c1, w):
    """Kubelka-Munk (single-constant, per channel) mix of reflectances: blue + yellow -> green, not grey"""
    k = _ks(c0) * (1.0 - w) + _ks(c1) * w
    return 1.0 + k - np.sqrt(k * k + 2.0 * k)


@njit(cache=True, fastmath=True, nogil=True)
def lay_ribbon(kind, i0, i1, cx, cy, rr, load, bristle, streak, soft, M, HB, my0, mx0,
               C, A, Hh, G, E, D, tooth, color, K, p_op, p_body, p_pick, p_gloss, p_glow, p_str, drybrush, km, add_gain):
    """paint segments i0..i1-1 of a stroke as ONE continuous ribbon: each pixel finds its place across
    the brush (v) and its bristle, so streaks run the stroke's whole length. M is the stroke's own
    coverage so far: a pixel only receives the increase, so joints never bead or double up."""
    H, W = A.shape
    nb = bristle.shape[0]
    by0, by1, bx0, bx1 = H, -1, W, -1
    for i in range(i0, i1):
        x0 = cx[i]; y0 = cy[i]; x1 = cx[i + 1]; y1 = cy[i + 1]
        r0 = rr[i]; r1 = rr[i + 1]; l0 = load[i]; l1 = load[i + 1]
        R = max(r0, r1) + 2.0
        X0 = max(0, int(np.floor(min(x0, x1) - R))); X1 = min(W, int(np.floor(max(x0, x1) + R)) + 2)
        Y0 = max(0, int(np.floor(min(y0, y1) - R))); Y1 = min(H, int(np.floor(max(y0, y1) + R)) + 2)
        if X0 >= X1 or Y0 >= Y1: continue
        dx = x1 - x0; dy = y1 - y0; L2 = dx * dx + dy * dy
        Ln = np.sqrt(L2) + 1e-9
        for y in range(Y0, Y1):
            for x in range(X0, X1):
                px = x - x0; py = y - y0
                t = 0.0 if L2 < 1e-9 else min(1.0, max(0.0, (px * dx + py * dy) / L2))
                ex = px - t * dx; ey = py - t * dy
                dist = np.sqrt(ex * ex + ey * ey)
                r = r0 + (r1 - r0) * t
                e = max(soft * r, 1.0)
                base = (r - dist) / e
                if base <= 0.0: continue
                base = min(1.0, base)
                v = (dx * py - dy * px) / Ln / max(r, 0.5)            # -1..1 across the brush
                f = (min(1.0, max(-1.0, v)) + 1.0) * 0.5 * (nb - 1)
                j = int(f); fr = f - j
                tex = bristle[j] if j >= nb - 1 else bristle[j] * (1 - fr) + bristle[j + 1] * fr
                m = base * (1.0 - streak + streak * tex)
                ld = l0 + (l1 - l0) * t
                if drybrush > 0:
                    g = (0.55 * tooth[y, x] + 0.45 * tex - (1 - ld) * drybrush) / 0.15
                    m *= min(1.0, max(0.0, g))
                ly = y - my0; lx = x - mx0
                if ly < 0 or lx < 0 or ly >= M.shape[0] or lx >= M.shape[1]: continue
                hm = np.sqrt(max(0.0, 1.0 - v * v)) * (0.75 + 0.25 * tex)   # domed bead of paint, same for every segment
                ag = add_gain * np.sqrt(max(0.0, 1.0 - v * v))      # how many dabs of the old chain sat here
                if kind <= 2:
                    if kind == 0:
                        amul = min(1.0, p_op * (0.4 + 0.6 * ld))
                    elif kind == 1:
                        amul = p_op * (0.35 + 0.65 * ld)
                    else:
                        amul = min(1.0, p_op * 1.4)
                    a1 = min(0.999, amul * m)
                    m = 1.0 - (1.0 - a1) ** max(1.0, ag)             # the stroke's own final coverage here
                mo = M[ly, lx]
                if m <= mo + 1e-4: continue
                M[ly, lx] = m
                dm = m - mo
                if mo <= 0.0:                                   # first touch: remember what lay here before
                    HB[0, ly, lx] = Hh[y, x]; HB[1, ly, lx] = G[y, x]; HB[2, ly, lx] = A[y, x]
                if kind <= 2:
                    w = min(1.0, max(0.0, dm / max(1e-4, 1.0 - mo)))
                    Aa = A[y, x]; A0 = HB[2, ly, lx]               # paint that was here before this stroke
                    for c in range(3):
                        cc = C[y, x, c]
                        tg = color[c]
                        if kind == 0 and p_pick > 0:
                            tg = color[c] + (cc - color[c]) * (A0 * p_pick)
                        lv = cc + (tg - cc) * w
                        if km and kind != 2 and A0 > 0.0:
                            C[y, x, c] = lv + (_km_mix(cc, tg, w) - lv) * A0
                        else:
                            C[y, x, c] = lv
                    A[y, x] = Aa + (1 - Aa) * w
                    if kind == 0:
                        hb = p_body * (0.5 + 0.5 * ld)
                        h0 = HB[0, ly, lx]; g0 = HB[1, ly, lx]
                        Hh[y, x] = h0 + (hm * hb - 0.5 * h0) * m          # set from the final coverage: no seams
                        G[y, x] = g0 + (0.85 - g0) * m
                    else:
                        if p_body > 0: Hh[y, x] += dm * hm * p_body
                        G[y, x] += (p_gloss - G[y, x]) * dm
                    if kind == 2:
                        s = dm / max(0.05, amul) * p_glow * ag
                        for c in range(3): E[y, x, c] += s * color[c]
                elif kind == 3:
                    s = dm * p_str * ld * ag
                    for c in range(3): E[y, x, c] += s * color[c]
                else:
                    s = dm * p_str * ld * ag
                    for c in range(3): D[y, x, c] += s * K[c]
        by0 = min(by0, Y0); by1 = max(by1, Y1); bx0 = min(bx0, X0); bx1 = max(bx1, X1)
    if by1 < 0:
        return -1, 0, 0, 0
    return by0, by1, bx0, bx1


@njit(parallel=True, fastmath=True, cache=True)
def light_apply(S, Y0, X0, shf, A, P, k):
    """v4 point light, fused: S = S*shf + k*(S*A + P) over the light's box (shf: shadow, A: warm gain, P: pool)"""
    h, w = shf.shape
    for y in prange(h):
        for x in range(w):
            s = shf[y, x]
            for c in range(3):
                b = S[Y0 + y, X0 + x, c]
                S[Y0 + y, X0 + x, c] = b * s + k * (b * A[y, x, c] + P[y, x, c])
