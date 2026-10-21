"""
pigment.rules — generators that turn intent into paths.

  catmull, bezier            smooth curves through control points
  bands                      gestural wash strokes covering a region (how a sky is laid in)
  flow_strokes               strokes that follow a vector field (painterly skies, water, hair)
  space_colonization         organic tree growth toward a crown envelope -> limbs with radii
  fill_region                hatch a mask with strokes along a direction (block-in, sign painting)
  contours                   outline paths of a mask
  scatter                    points in a disc / ellipse
  text_mask                  glyph mask for lettering
"""
import math
import numpy as np
from scipy import ndimage as ndi
import contourpy
from PIL import Image, ImageDraw, ImageFont


def catmull(ctrl, per=10, closed=False):
    c = np.asarray(ctrl, float)
    if closed: c = np.vstack([c[-1:], c, c[:2]])
    out = []
    rng = range(1, len(c) - 2) if closed else range(len(c) - 1)
    for i in rng:
        p0, p1, p2, p3 = c[max(0, i - 1)], c[i], c[i + 1], c[min(len(c) - 1, i + 2)]
        for u in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    out.append(c[-2] if closed else c[-1])
    return np.array(out)


def bezier(p0, p1, p2, n=30):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0, float) + 2 * (1 - t) * t * np.asarray(p1, float) + t ** 2 * np.asarray(p2, float)


def bands(x0, x1, y0, y1, n, rng, sway=0.04, alternate=True):
    """horizontal gestural sweeps, like laying a wash top to bottom"""
    out = []
    for i in range(n):
        y = y0 + (y1 - y0) * (i + 0.5) / n + rng.normal(0, (y1 - y0) / n * 0.15)
        xs = np.linspace(x0 + rng.normal(0, 12), x1 + rng.normal(0, 12), 8)
        ys = y + np.cumsum(rng.normal(0, (y1 - y0) * sway / 3, 8))
        pts = catmull(np.c_[xs, ys], 8)
        if alternate and i % 2: pts = pts[::-1]
        out.append(pts)
    return out


def flow_strokes(field, seeds, length, step=3.0):
    out = []
    for x, y in seeds:
        pts = [(x, y)]
        for _ in range(int(length / step)):
            a = field(x, y); x += math.cos(a) * step; y += math.sin(a) * step
            pts.append((x, y))
        out.append(np.array(pts))
    return out


def space_colonization(root, attractors, step=9.0, influence=70.0, kill=14.0, iters=160, trunk_len=0, up=(0, -1), sway=0.0, flare=0.0):
    """Runions et al. 2007. Returns nodes (N,2), parent (N,), radius (N,)."""
    nodes = [np.array(root, float)]; parent = [-1]
    # straight trunk first
    p = np.array(root, float); u = np.array(up, float)
    nt = int(trunk_len / step)
    for i in range(nt):
        a = sway * math.sin(i / max(1, nt) * math.pi * 1.6)
        d = np.array([u[0] * math.cos(a) - u[1] * math.sin(a), u[0] * math.sin(a) + u[1] * math.cos(a)])
        p = p + d * step; nodes.append(p.copy()); parent.append(len(nodes) - 2)
    att = np.array(attractors, float)
    for _ in range(iters):
        if len(att) == 0: break
        N = np.array(nodes)
        d = np.linalg.norm(att[:, None, :] - N[None, :, :], axis=2)
        nearest = d.argmin(1); nd = d[np.arange(len(att)), nearest]
        act = nd < influence
        if not act.any(): break
        grow = {}
        for ai in np.where(act)[0]:
            ni = nearest[ai]; v = att[ai] - N[ni]; v /= (np.linalg.norm(v) + 1e-9)
            grow.setdefault(ni, []).append(v)
        for ni, vs in grow.items():
            v = np.mean(vs, 0) + np.array(up) * 0.08
            v /= (np.linalg.norm(v) + 1e-9)
            nodes.append(N[ni] + v * step); parent.append(ni)
        N = np.array(nodes)
        d = np.linalg.norm(att[:, None, :] - N[None, :, :], axis=2).min(1)
        att = att[d > kill]
    N = np.array(nodes); P = np.array(parent)
    # pipe model: r^2.4 = sum of children
    rad = np.full(len(N), 0.9)
    for i in range(len(N) - 1, 0, -1):
        if P[i] >= 0: rad[P[i]] = (rad[P[i]] ** 2.4 + rad[i] ** 2.4) ** (1 / 2.4)
    if flare:   # root flare: trunk widens toward the ground
        dist = np.linalg.norm(N - N[0], axis=1)
        rad *= 1 + flare * np.exp(-dist / (trunk_len * 0.18 + 1))
    return N, P, rad


def limbs(N, P, rad):
    """split the node tree into continuous limbs: each limb follows its thickest child,
    so a painter can lay a whole limb in one gesture. Returns list of (pts, radii, depth)."""
    kids = {}
    for i, p in enumerate(P):
        if p >= 0: kids.setdefault(p, []).append(i)
    out = []
    stack = [(0, 0)]
    while stack:
        start, depth = stack.pop()
        chain = [start] if P[start] < 0 else [P[start], start]
        cur = start
        while cur in kids:
            ks = sorted(kids[cur], key=lambda k: -rad[k])
            for k in ks[1:]: stack.append((k, depth + 1))
            cur = ks[0]; chain.append(cur)
        if len(chain) >= 2:
            out.append((N[chain], rad[chain], depth))
    return out


def tips(N, P):
    has_kid = np.zeros(len(N), bool); has_kid[P[P >= 0]] = True
    return np.where(~has_kid)[0]


def fill_region(mask, spacing, angle, rng, min_len=3, jitter=0.6, offset=(0, 0)):
    """hatch strokes across a boolean mask (H,W) along `angle`; returns list of paths"""
    H, W = mask.shape
    ca, sa = math.cos(angle), math.sin(angle)
    diag = math.hypot(H, W)
    out = []
    for k in np.arange(-diag / 2, diag / 2, spacing):
        k2 = k + rng.normal(0, spacing * 0.2)
        s = np.arange(-diag / 2, diag / 2, 1.0)
        xs = W / 2 + ca * s - sa * k2; ys = H / 2 + sa * s + ca * k2
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        inside = np.zeros_like(ok)
        inside[ok] = mask[ys[ok].astype(int), xs[ok].astype(int)]
        if not inside.any(): continue
        edges = np.diff(np.r_[0, inside.astype(int), 0])
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if b - a < min_len: continue
            pts = np.c_[xs[a:b], ys[a:b]] + np.array(offset)
            pts = pts + rng.normal(0, jitter, 2)
            out.append(pts[:: max(1, len(pts) // 12)] if len(pts) > 12 else pts)
    return out


def contours(mask, level=0.5, min_pts=6):
    gen = contourpy.contour_generator(z=mask.astype(float))
    return [l for l in gen.lines(level) if len(l) >= min_pts]


def poly_mask(W, H, pts):
    m = Image.new("L", (W, H)); ImageDraw.Draw(m).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(m) > 127


def text_mask(W, H, text, xy, size, font="/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", anchor="lm"):
    m = Image.new("L", (W, H)); d = ImageDraw.Draw(m)
    d.text(xy, text, font=ImageFont.truetype(font, size), fill=255, anchor=anchor)
    return np.asarray(m, np.float32) / 255


def scatter(cx, cy, rx, ry, n, rng):
    a = rng.uniform(0, 2 * math.pi, n); r = np.sqrt(rng.uniform(0, 1, n))
    return np.c_[cx + np.cos(a) * r * rx, cy + np.sin(a) * r * ry]


def handwriting(text, x, y, height, font="scripts", rng=None, jitter=0.0, slant=0.0, smooth=4):
    """Single-line (centreline) lettering from Hershey stroke fonts, in writing order.
    Returns a list of strokes (each an (n,2) array). x,y = left end of the baseline; anchor 'lm' if y is mid."""
    from HersheyFonts import HersheyFonts
    hf = HersheyFonts(); hf.load_default_font(font); hf.normalize_rendering(height)
    out = []
    for s in hf.strokes_for_text(text):
        a = np.array(s, float)
        if len(a) < 2: continue
        sx = x + a[:, 0] + slant * a[:, 1]
        sy = y - a[:, 1]
        pts = np.c_[sx, sy]
        if rng is not None and jitter: pts = pts + rng.normal(0, jitter, 2)
        if smooth and len(pts) > 2: pts = catmull(pts, smooth)
        out.append(pts)
    return out


def text_width(text, height, font="scripts"):
    from HersheyFonts import HersheyFonts
    hf = HersheyFonts(); hf.load_default_font(font); hf.normalize_rendering(height)
    xs = [p[0] for s in hf.strokes_for_text(text) for p in s]
    return (max(xs) - min(xs)) if xs else 0.0
