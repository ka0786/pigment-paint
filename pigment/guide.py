"""
pigment.guide — paint FROM a reference image, the way a painter works from a photo.

plan_from_image() looks at the reference coarse to fine (Hertzmann 1998, with a structure-tensor
direction field). For each brush size it:
  1. blurs the reference to what that brush can resolve,
  2. finds where the painting so far is still wrong (a cheap planning canvas tracks this),
  3. lays a curved stroke there that follows the forms (along edges, never across them) and stops
     when the colour under it changes.
Big brushes block in, small brushes only go where detail lives. The plan is just strokes
(path, radius, colour), so any brush and medium in the arsenal can perform it.
"""
import math
import numpy as np
import cv2

f32 = np.float32


def load_reference(path, W, H):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    s = max(W / w, H / h)                      # cover, then centre-crop
    im = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (im.shape[0] - H) // 2, (im.shape[1] - W) // 2
    return im[y0:y0 + H, x0:x0 + W].astype(f32) / 255


def direction_field(img, sigma):
    """tangent angle along image structure (minor eigenvector of the smoothed structure tensor)"""
    lum = img @ np.array([0.3, 0.59, 0.11], f32)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma); jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    grad_angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return grad_angle + math.pi / 2, coherence


def plan_from_image(ref, radii=(24, 12, 6, 3), thresholds=(0.0, 0.06, 0.05, 0.045), max_steps=(6, 10, 12, 14),
                    min_steps=1, ground=None, rng=None, default_angle=0.0):
    rng = rng or np.random.default_rng(0)
    H, W = ref.shape[:2]
    canvas = np.empty_like(ref); canvas[:] = ref.mean((0, 1)) if ground is None else np.array(ground, f32)
    layers = []
    for R, th, ms in zip(radii, thresholds, max_steps):
        refb = cv2.GaussianBlur(ref, (0, 0), max(0.8, R * 0.5))
        theta, coh = direction_field(refb, max(1.5, R * 1.2))
        theta = np.where(coh > 0.08, theta, default_angle + (theta - default_angle) * coh / 0.08)
        diff = np.linalg.norm(canvas - refb, axis=2)
        strokes = []
        g = max(1, int(R))
        cells = [(y, x) for y in range(0, H, g) for x in range(0, W, g)]
        rng.shuffle(cells)
        for (y, x) in cells:
            patch = diff[y:y + g, x:x + g]
            if patch.mean() <= th: continue
            iy, ix = np.unravel_index(patch.argmax(), patch.shape)
            py, px = float(y + iy), float(x + ix)
            col = refb[int(py), int(px)].copy()
            pts = [(px, py)]; dx = dy = 0.0
            for i in range(ms):
                a = theta[int(py), int(px)]; ndx, ndy = math.cos(a), math.sin(a)
                if ndx * dx + ndy * dy < 0: ndx, ndy = -ndx, -ndy        # keep heading the same way
                if i: ndx, ndy = 0.65 * ndx + 0.35 * dx, 0.65 * ndy + 0.35 * dy   # hand inertia
                n = math.hypot(ndx, ndy) + 1e-9; dx, dy = ndx / n, ndy / n
                nx, ny = px + dx * R * 0.9, py + dy * R * 0.9
                if not (0 <= nx < W - 1 and 0 <= ny < H - 1): break
                # look before stepping: never carry this colour onto a point where it is wrong
                if i + 1 >= min_steps:
                    yi, xi = int(ny), int(nx)
                    if np.abs(refb[yi, xi] - col).sum() > np.abs(canvas[yi, xi] - col).sum(): break
                px, py = nx, ny
                pts.append((px, py))
            if len(pts) < 2: pts.append((pts[0][0] + 0.5, pts[0][1]))
            strokes.append((np.array(pts), float(R), col))
        # paint the plan in a random order so it matches how the hands will cover it
        for k in rng.permutation(len(strokes)):
            pts, r, col = strokes[k]
            cv2.polylines(canvas, [np.round(pts).astype(np.int32)], False, col.tolist(), thickness=max(1, int(round(r * 1.7))), lineType=cv2.LINE_AA)
        layers.append((R, strokes))
    return layers, canvas


def find_lights(ref, scales=((11, 0.15, 14, 1.3), (31, 0.12, 120, 3.5)), min_lum=0.4, contrast=1.8):
    """small bright sources a brush would smear away: stars, fireflies, glints, a candle flame.
    Each scale is (window px, top-hat threshold, max bright-area px, dab radius). Returns
    [(x, y, radius, rgb 0..1, strength)] to be laid with the Light medium after the paint."""
    lum = ref @ np.array([0.3, 0.59, 0.11], f32)
    bg = cv2.GaussianBlur(lum, (0, 0), 6)
    out, taken = [], np.zeros(lum.shape, bool)
    for win, thr, area, rad in scales:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))
        th = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, k)
        mx = cv2.dilate(th, np.ones((win // 2 * 2 + 1 - 2, win // 2 * 2 + 1 - 2), np.uint8))
        pk = (th == mx) & (th > thr) & (lum > min_lum) & (lum > bg * contrast) & ~taken
        h = win // 2
        for y, x in zip(*np.nonzero(pk)):
            w = lum[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1]
            if (w > lum[y, x] * 0.6).sum() > area: continue
            col = ref[y, x] / max(1e-3, float(ref[y, x].max()))
            out.append((float(x), float(y), rad, col.astype(f32), float(min(1.0, th[y, x] * 2.2))))
            taken[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1] = True
    return out
