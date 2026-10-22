"""
Calligraphy from any font (v4): a glyph is rendered, thinned to its skeleton, traced into strokes with a
width from the distance transform, and ordered the way a hand writes it. For Devanagari the headline
(shirorekha) comes last, drawn across the letters in one pull.

    strokes = glyph_strokes("कठोपनिषद्", "NotoSerifDevanagari.ttf", 110, x=640, y=300)
    for path, r in strokes: p.stroke(path, Rigger(r), Luminous(GOLD), ...)
"""
import os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from numba import njit

SS = 4                                # glyphs are traced at 4x their logical size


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
