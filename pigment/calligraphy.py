"""
Calligraphy from any font (v4): a glyph is rendered, thinned to its skeleton, traced into strokes with a
width from the distance transform, and ordered the way a hand writes it. For Devanagari the headline
(shirorekha) comes last, drawn across the letters in one pull.

    strokes = glyph_strokes("कठोपनिषद्", "NotoSerifDevanagari.ttf", 110, x=640, y=300)
    for path, r in strokes: p.stroke(path, Rigger(r), Luminous(GOLD), ...)
"""
import os, math, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from numba import njit

SS = 4                                # glyphs are traced at 4x their logical size


BULB_K = 0.8          # v6.3: bulb / blob terminal fill radius as a fraction of the ink's inscribed radius


@njit(cache=True)
def _thin(img):
    """Zhang-Suen thinning, in place on a 0/1 uint8 image"""
    H, W = img.shape
    changed = True
    while changed:
        changed = False
        for step in range(2):
            rm = []
            for y in range(1, H - 1):
                for x in range(1, W - 1):
                    if img[y, x] == 0: continue
                    p2 = img[y - 1, x]; p3 = img[y - 1, x + 1]; p4 = img[y, x + 1]; p5 = img[y + 1, x + 1]
                    p6 = img[y + 1, x]; p7 = img[y + 1, x - 1]; p8 = img[y, x - 1]; p9 = img[y - 1, x - 1]
                    B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                    if B < 2 or B > 6: continue
                    A = (p2 == 0 and p3 == 1) + (p3 == 0 and p4 == 1) + (p4 == 0 and p5 == 1) + (p5 == 0 and p6 == 1) + \
                        (p6 == 0 and p7 == 1) + (p7 == 0 and p8 == 1) + (p8 == 0 and p9 == 1) + (p9 == 0 and p2 == 1)
                    if A != 1: continue
                    if step == 0:
                        if p2 * p4 * p6 != 0 or p4 * p6 * p8 != 0: continue
                    else:
                        if p2 * p4 * p8 != 0 or p2 * p6 * p8 != 0: continue
                    rm.append((y, x))
            for y, x in rm: img[y, x] = 0
            if len(rm) > 0: changed = True
    return img


NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _trace(sk):
    """skeleton -> list of pixel paths, split at junctions"""
    H, W = sk.shape
    ys, xs = np.nonzero(sk)
    on = set(zip(ys.tolist(), xs.tolist()))
    deg = {p: sum((p[0] + dy, p[1] + dx) in on for dy, dx in NB) for p in on}
    used = set(); paths = []

    def walk(a, b):
        path = [a, b]; used.add((a, b)); used.add((b, a))
        prev, cur = a, b
        while deg[cur] == 2:
            nxt = [(cur[0] + dy, cur[1] + dx) for dy, dx in NB if (cur[0] + dy, cur[1] + dx) in on and (cur[0] + dy, cur[1] + dx) != prev]
            nxt = [q for q in nxt if (cur, q) not in used]
            if not nxt: break
            q = min(nxt, key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))     # prefer 4-neighbours
            used.add((cur, q)); used.add((q, cur)); prev, cur = cur, q; path.append(cur)
        return path
    starts = [p for p in on if deg[p] != 2]
    for a in sorted(starts, key=lambda p: (p[1], p[0])):
        for dy, dx in NB:
            b = (a[0] + dy, a[1] + dx)
            if b in on and (a, b) not in used:
                paths.append(walk(a, b))
    for a in on:                                    # closed loops with no junction
        for dy, dx in NB:
            b = (a[0] + dy, a[1] + dx)
            if b in on and (a, b) not in used and deg[a] == 2:
                paths.append(walk(a, b))
    return paths


def glyph_strokes(text, font, size, x, y, min_len=10, anchor="mm", headline_last=True):
    """strokes [(path (n,2) logical, radius)] for `text` set in `font` at `size` (logical px), anchored at x, y"""
    fp = font if os.path.isabs(font) else os.path.join(os.path.dirname(__file__), "fonts", font)
    F = ImageFont.truetype(fp, int(size * SS))
    l, t, r, b = F.getbbox(text)
    pad = int(size * SS * 0.2)
    im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=F, fill=255)
    m = (np.asarray(im) > 127).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    sk = _thin(m.copy())
    Hm, Wm = m.shape
    ox = {"l": 0, "m": -Wm / 2, "r": -Wm}[anchor[0]] / SS + x
    oy = {"t": 0, "m": -Hm / 2, "b": -Hm}[anchor[1]] / SS + y
    out = []
    for pth in _trace(sk):
        if len(pth) < min_len * SS / 2: continue
        P = np.array(pth, float)[:, ::-1]                       # (x, y) in traced pixels
        rad = float(np.median([dist[int(q[1]), int(q[0])] for q in P])) / SS
        P = P[::3] if len(P) > 6 else P
        if len(P) >= 5:                                         # light smoothing keeps the hand, loses the pixel stair
            k = np.ones(3) / 3
            P = np.c_[np.convolve(np.pad(P[:, 0], 1, mode="edge"), k, "valid"), np.convolve(np.pad(P[:, 1], 1, mode="edge"), k, "valid")]
        out.append((P / SS + (ox, oy), max(0.6, rad)))
    # writing order: left to right by where each stroke begins; the headline last
    def is_head(s):
        P = s[0]; w = np.ptp(P[:, 0]); h = np.ptp(P[:, 1])
        return w > size * 0.15 and h < size * 0.08 and np.mean(P[:, 1]) < oy + (Hm / SS) * 0.4
    heads = [s for s in out if headline_last and is_head(s)]
    rest = [s for s in out if not (headline_last and is_head(s))]
    rest.sort(key=lambda s: min(s[0][0, 0], s[0][-1, 0]))
    heads.sort(key=lambda s: s[0][:, 0].min())
    return rest + [(h[0] if h[0][0, 0] < h[0][-1, 0] else h[0][::-1], h[1]) for h in heads]


# ------------------------------------------------------------------ v6.2: smooth strokes (no beads)
def _chain(paths, deg):
    """join skeleton segments through junctions, each continuing along the straightest partner: fewer stroke
    ends means fewer round caps piling glow onto one spot (the beads)"""
    P = [np.array(p, float) for p in paths if len(p) >= 2]
    used = [False] * len(P)
    E = []                                                   # per path: (start pt, start dir, end pt, end dir)
    grid = {}
    for i, a in enumerate(P):
        k = min(6, len(a) - 1)
        for e, (pt, dv) in enumerate(((a[0], a[0] - a[k]), (a[-1], a[-1] - a[-1 - k]))):
            E.append(None) if False else None
            grid.setdefault((int(pt[0]) // 3, int(pt[1]) // 3), []).append((i, e, pt, dv))
    out = []
    for i in sorted(range(len(P)), key=lambda i: -len(P[i])):
        if used[i]: continue
        used[i] = True; cur = P[i]
        for side in (1, 0):                                  # grow forward from the end, then backward from the start
            while True:
                tip = cur[-1] if side else cur[0]; k = min(6, len(cur) - 1)
                d0 = (cur[-1] - cur[-1 - k]) if side else (cur[0] - cur[k])
                best, bj, rev = None, None, False
                gx, gy = int(tip[0]) // 3, int(tip[1]) // 3
                for cx in (gx - 1, gx, gx + 1):
                    for cy in (gy - 1, gy, gy + 1):
                        for j, e, pt, dv in grid.get((cx, cy), ()):
                            if used[j] or abs(pt[0] - tip[0]) > 2.5 or abs(pt[1] - tip[1]) > 2.5: continue
                            c = -float(np.dot(d0, dv)) / (math.hypot(*d0) * math.hypot(*dv) + 1e-9)
                            if c > 0.55 and (best is None or c > best): best, bj, rev = c, j, e == 1
                if bj is None: break
                used[bj] = True; seg = P[bj][::-1] if rev else P[bj]
                cur = np.vstack([cur, seg[1:]]) if side else np.vstack([seg[::-1][:-1], cur])
        out.append(cur)
    return out


def _resample(P, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if d[-1] < step: return P
    s = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])]


def _gauss1d(a, sigma):
    if len(a) < 5 or sigma <= 0: return a
    r = int(3 * sigma); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.pad(a, ((r, r),) + ((0, 0),) * (a.ndim - 1), mode="reflect" if len(a) > r else "edge")
    if a.ndim == 1: return np.convolve(pad, k, "valid")
    return np.stack([np.convolve(pad[:, c], k, "valid") for c in range(a.shape[1])], 1)


def glyph_strokes_smooth(text, font, size, x, y, min_len=3, anchor="mm", headline_last=True, smooth=1.0, restore=True):
    """v6.2: [(path (n,2) logical, radii (n,) logical, free_ends (start, end))] — skeleton segments chained through
    junctions, resampled by arc length and Gaussian-smoothed (no pixel stair), with the width the letter really has
    at each point (distance transform), and stroke ends that meet another stroke pulled back so caps do not pile up."""
    fp = font if os.path.isabs(font) else os.path.join(os.path.dirname(__file__), "fonts", font)
    F = ImageFont.truetype(fp, int(size * SS))
    l, t, r, b = F.getbbox(text)
    pad = int(size * SS * 0.2)
    im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=F, fill=255)
    m = (np.asarray(im) > 127).astype(np.uint8)
    dist = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), SS * 0.5)
    sk = _thin(m.copy())
    Hm, Wm = m.shape
    ox = {"l": 0, "m": -Wm / 2, "r": -Wm}[anchor[0]] / SS + x
    oy = {"t": 0, "m": -Hm / 2, "b": -Hm}[anchor[1]] / SS + y
    ys, xs = np.nonzero(sk); on = set(zip(ys.tolist(), xs.tolist()))
    deg = {p: sum((p[0] + dy, p[1] + dx) in on for dy, dx in NB) for p in on}
    junction = np.zeros_like(sk)
    for (yy, xx), d in deg.items():
        if d > 2: junction[yy, xx] = 1
    junction = cv2.dilate(junction, np.ones((5, 5), np.uint8))
    paths = [np.array(pth, float)[:, ::-1] for pth in _trace(sk)]
    out, dropped = [], []
    for P in _chain(paths, deg):
        if len(P) < max(3, min_len * SS / 2): continue
        P = _resample(P, 0.75 * SS)
        # v6.3: the smoothing scales with the letter size: a fixed 2.2 px sigma shrank the small loops of a 64 px line
        # (the curl of भ, the bowl of व) into hooks, so 26% of the letter went unpainted
        ks = min(1.0, max(0.2, size / 140.0)) if restore else 1.0
        P = _gauss1d(P, 2.2 * SS * smooth * ks) if len(P) > 6 else P
        rr = np.array([dist[min(Hm - 1, int(q[1])), min(Wm - 1, int(q[0]))] for q in P])
        rr = _gauss1d(rr, 3.0 * SS * ks)
        free = []
        for e in (0, -1):                                   # an end on a junction is pulled back under the stroke it meets
            q = P[e]; jn = junction[min(Hm - 1, int(q[1])), min(Wm - 1, int(q[0]))] > 0
            free.append(not jn)
            if jn and len(P) > 8:
                cut = rr[e] * 0.5; d = np.r_[0, np.cumsum(np.hypot(*np.diff(P if e == 0 else P[::-1], axis=0).T))]
                k = int(np.searchsorted(d, cut))
                if 0 < k < len(P) - 4:
                    P, rr = (P[k:], rr[k:]) if e == 0 else (P[:len(P) - k], rr[:len(rr) - k])
        L = float(np.hypot(*np.diff(P, axis=0).T).sum()) / SS
        if L < (1.0 if free[0] != free[1] else 0.7) * float(rr.max()) / SS:   # spurs and junction bridges: neighbours' caps cover them
            dropped.append((P, rr, tuple(free))); continue
        out.append((P / SS + (ox, oy), np.maximum(0.6, rr / SS), tuple(free)))
    # v6.3: a short, thick segment is not always a spur: the bulb terminal of भ (and the knot of झ, the tail of ऋ) is one,
    # and dropping it turned भ into प. Put back any dropped segment whose ink nobody else covers.
    if restore:
        cov = np.zeros_like(m)
        def ink(mask, P, rr):
            for a, b, r_ in zip(P[:-1], P[1:], rr[1:]):
                cv2.line(mask, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, max(1, int(2 * r_ * 0.95)))
            cv2.circle(mask, (int(P[0][0]), int(P[0][1])), max(1, int(rr[0] * 0.95)), 1, -1)
            cv2.circle(mask, (int(P[-1][0]), int(P[-1][1])), max(1, int(rr[-1] * 0.95)), 1, -1)
        for P2, rr2, _ in out: ink(cov, (P2 - (ox, oy)) * SS, rr2 * SS)
        for P, rr, fr in sorted(dropped, key=lambda d: -float(d[1].max())):
            own = np.zeros_like(m); ink(own, P, rr); own &= m
            area = int(own.sum()); new_ink = int((own & (1 - cov)).sum())
            if area > 0 and new_ink > 0.35 * area and new_ink > (0.12 * size * SS) ** 2:
                if len(P) < 3 or float(np.hypot(*(P[-1] - P[0]))) < rr.max() * 0.8:   # a blob: give the brush a short pull through it
                    c = P.mean(0); d = (P[-1] - P[0]) if len(P) > 1 else np.array([1.0, 0.0])
                    d = d / (np.hypot(*d) + 1e-9) * rr.max() * 0.45
                    P = np.array([c - d, c, c + d]); rr = np.full(3, float(rr.max()) * BULB_K)
                out.append((P / SS + (ox, oy), np.maximum(0.6, rr / SS), fr)); ink(cov, P, rr)
        # bulbs and teardrop terminals sit off the skeleton (Zhang-Suen leaves a blob only a short stub), so their ink
        # stays bare even with every segment kept: fill each sizeable uncovered piece with one short pull of the brush
        raw = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        bare = (m & (1 - cv2.dilate(cov, np.ones((3, 3), np.uint8)))).astype(np.uint8)
        bare = cv2.morphologyEx(bare, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(bare)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < (0.1 * size * SS) ** 2: continue
            ys_, xs_ = np.nonzero(lab == k); pts = np.c_[xs_, ys_].astype(float)
            dk = raw[ys_, xs_]; c = pts[np.argmax(dk)]
            # v6.3: the brush's radius is the bulb's inscribed radius less the luminous bloom it gains on screen; at full
            # radius (and a pull reaching the ends) the bulbs of न / म / भ read as heavy beads next to the strokes
            R = float(dk.max()) * BULB_K
            ev = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))[1][:, -1] if len(pts) > 3 else np.array([1.0, 0.0])
            L_ = max(R * 0.3, 0.5 * float(np.ptp(pts @ ev)) - R)
            P = np.array([c - ev * L_, c, c + ev * L_]); rr = np.full(3, R)
            out.append((P / SS + (ox, oy), np.maximum(0.6, rr / SS), (True, True))); ink(cov, P, rr)
    def is_head(s):
        P = s[0]; w = np.ptp(P[:, 0]); h = np.ptp(P[:, 1])
        return w > size * 0.15 and h < size * 0.08 and np.mean(P[:, 1]) < oy + (Hm / SS) * 0.4
    heads = [s for s in out if headline_last and is_head(s)]
    rest = [s for s in out if not (headline_last and is_head(s))]
    rest.sort(key=lambda s: min(s[0][0, 0], s[0][-1, 0]))
    heads.sort(key=lambda s: s[0][:, 0].min())
    fix = lambda h: h if h[0][0, 0] < h[0][-1, 0] else (h[0][::-1], h[1][::-1], h[2][::-1])
    return rest + [fix(h) for h in heads]
