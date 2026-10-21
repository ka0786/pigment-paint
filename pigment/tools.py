"""
pigment.tools — the arsenal.

BRUSHES are dab shapes with bristle texture, oriented along the stroke:
  Round, Flat, Filbert, Rigger, Fan, Sponge, Knife, Mop (huge soft wash brush)
MEDIA decide what a dab does to the canvas:
  Watercolor  transparent, wet: flows, blooms, dark rims, granulates
  Ink         transparent, dries at once, crisp
  Charcoal    transparent, catches only paper peaks
  Chalk       opaque pale pastel, catches only paper peaks
  Gouache     opaque, matte, thin body
  Oil         opaque, glossy, thick impasto, mixes with wet paint under it
  GoldLeaf    metallic, glints as the light moves
  Light       emits light (glow), the "luminous" medium
"""
import math
import numpy as np

f32 = np.float32
_rng = np.random.default_rng(99)


def _bristles(n=400, spacing=1.3, seed=0):
    r = np.random.default_rng(seed).random(int(n / spacing) + 3)
    return lambda v: np.interp((v + n / 2) / spacing, np.arange(len(r)), r)


class Brush:
    ribbon = True      # painted as one continuous ribbon (v3.1)
    streak = 0.35      # how strongly bristle lines show
    soft = 0.25        # edge softness
    height_streak = 1.0
    def __init__(self, size, seed=None):
        self.size = size
        self.seed = _rng.integers(1 << 30) if seed is None else seed
        self.br = _bristles(seed=self.seed)
        self.cache = {}

    def shape(self, u, v, r):           # override: base mask in local coords (u along, v across)
        d = np.sqrt(u * u + v * v)
        e = max(self.soft * r, 1.0)          # edge never narrower than a pixel: smooth, not stair-stepped
        return np.clip((r - d) / e, 0, 1)

    def stamp(self, r, angle):
        r = max(0.6, r)
        rk = round(r * 4) / 4
        ak = int(round((angle % math.pi) / math.pi * 24)) % 24
        key = (rk, ak)
        if key in self.cache: return self.cache[key]
        R = int(math.ceil(rk * 1.25)) + 1
        y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(f32)
        a = ak / 24 * math.pi
        u = x * math.cos(a) + y * math.sin(a)
        v = -x * math.sin(a) + y * math.cos(a)
        base = self.shape(u, v, rk)
        tex = self.br(v * 1.1)
        m = np.clip(base * (1 - self.streak + self.streak * tex), 0, 1).astype(f32)
        hm = np.clip(base * (0.75 + 0.25 * tex * self.height_streak), 0, 1).astype(f32)
        self.cache[key] = (m, hm, R)
        return self.cache[key]


class Round(Brush):
    streak, soft = 0.3, 0.3

class Rigger(Brush):           # long liner: crisp, thin, for twigs, contours, lettering
    streak, soft = 0.05, 0.45

class Mop(Brush):              # big soft wash brush
    streak, soft = 0.04, 0.6

class Flat(Brush):
    streak, soft = 0.55, 0.15
    def shape(self, u, v, r):
        return np.clip((r * 0.32 - np.abs(u)) / (r * 0.12), 0, 1) * np.clip((r - np.abs(v)) / (r * 0.15), 0, 1)

class Filbert(Brush):
    streak, soft = 0.45, 0.25
    def shape(self, u, v, r):
        d = np.sqrt((u / (0.55 * r)) ** 2 + (v / r) ** 2)
        return np.clip((1 - d) / self.soft, 0, 1)

class Fan(Brush):              # separated bristle tips: grass, foliage texture
    ribbon = False
    streak, soft = 0.0, 0.5
    def shape(self, u, v, r):
        m = np.zeros_like(u)
        for i in range(7):
            vv = (i / 6 - 0.5) * 2 * r
            uu = -0.25 * r * (1 - (vv / r) ** 2)
            d = np.sqrt((u - uu) ** 2 + (v - vv) ** 2) / (0.16 * r + 0.6)
            m = np.maximum(m, np.clip((1 - d) / 0.4, 0, 1))
        return m

class Sponge(Brush):
    ribbon = False
    streak, soft = 0.0, 0.6
    def shape(self, u, v, r):
        d = np.sqrt(u * u + v * v) / r
        holes = _rng.random(u.shape) ** 0.6
        return np.clip((1 - d) / 0.5, 0, 1) * (holes > 0.45)

class Knife(Brush):            # palette knife: hard edges, ridged impasto
    ribbon = False
    streak, soft, height_streak = 0.1, 0.1, 0.0
    def shape(self, u, v, r):
        return np.clip((r * 0.18 - np.abs(u)) / 0.8, 0, 1) * np.clip((r - np.abs(v)) / 1.0, 0, 1)


# ============================================================ media
def density(color):
    """absorbance that turns white paper into `color` at strength 1"""
    c = np.clip(np.array(color, f32) / 255, 0.015, 1)
    return -np.log(c)


class Medium:
    wet = False
    def kern(self):
        """parameters for the compiled dab kernel, or None to use the Python apply()"""
        return None
    def __init__(self, color=(255, 255, 255), **kw):
        self.color = np.array(color, f32) / 255
        self.K = density(color)
        for k, v in kw.items(): setattr(self, k, v)


class Watercolor(Medium):
    wet = True
    water, strength = 1.0, 0.5
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        m = np.clip(m * 1.8, 0, 1)            # water evens the brush mark out
        cv.water[sy, sx] = np.maximum(cv.water[sy, sx], m * self.water * (0.5 + 0.5 * load))
        cv.wet_touch(sy, sx)
        cv.wp[sy, sx] += (m * self.strength * load * flow)[..., None] * self.K


class Ink(Medium):
    strength = 1.0
    def kern(self):
        return (4, 0.0, 0.0, 0.0, 0.0, 0.0, float(self.strength)) if type(self).apply is Ink.apply else None
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        cv.D[sy, sx] += (m * self.strength * load * flow)[..., None] * self.K


def _tooth_gate(cv, sy, sx, m, load, lo=0.3):
    t = cv.tooth[sy, sx]
    gate = np.clip((t - (lo + 0.45 * (1 - load))) / 0.18, 0, 1)
    return m * gate


class Charcoal(Medium):
    strength = 1.2
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        cv.D[sy, sx] += (_tooth_gate(cv, sy, sx, m, load) * self.strength * flow)[..., None] * self.K


def _opaque(cv, sy, sx, a, color, body, hm, gloss, flow=1.0):
    if not np.any(a > 0.01): return
    C, A = cv.C[sy, sx], cv.A[sy, sx]
    C += (color - C) * a[..., None]
    cv.A[sy, sx] = A + (1 - A) * a
    if body:
        cv.Hh[sy, sx] += a * hm * body * flow
        cv.touched()
    cv.G[sy, sx] += (gloss - cv.G[sy, sx]) * a


class Chalk(Medium):
    opacity = 0.7
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        a = _tooth_gate(cv, sy, sx, m, load, lo=0.25) * self.opacity
        _opaque(cv, sy, sx, a, self.color, 0.0, hm, 0.0)


class Gouache(Medium):
    opacity, body = 0.92, 0.25
    def kern(self):
        return (1, float(self.opacity), float(self.body), 0.0, 0.12, 0.0, 0.0) if type(self).apply is Gouache.apply else None
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        a = np.clip(m * self.opacity * (0.35 + 0.65 * load), 0, 1)
        _opaque(cv, sy, sx, a, self.color, self.body, hm, 0.12, flow)


class Oil(Medium):
    opacity, body, pickup = 0.95, 1.1, 0.3
    def kern(self):
        return (0, float(self.opacity), float(self.body), float(self.pickup), 0.85, 0.0, 0.0) if type(self).apply is Oil.apply else None
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        a = m * min(1.0, self.opacity * (0.4 + 0.6 * load))
        C, A, Hh, G = cv.C[sy, sx], cv.A[sy, sx], cv.Hh[sy, sx], cv.G[sy, sx]   # views: edits land in place
        a3 = a[..., None]
        if self.pickup > 0:                                                   # wet-into-wet mixing
            C += (self.color + (C - self.color) * (A[..., None] * self.pickup) - C) * a3
        else:
            C += (self.color - C) * a3
        A += (1 - A) * a
        Hh += (hm * (self.body * (0.5 + 0.5 * load)) - 0.5 * Hh) * (a * flow)   # new paint buries old ridges
        G += (0.85 - G) * a
        cv.touched()


class GoldLeaf(Medium):
    def __init__(self, color=(212, 160, 70), **kw):
        super().__init__(color, **kw)
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        a = np.clip(m * 1.2, 0, 1) * (cv.tooth[sy, sx] * 0.4 + 0.6)
        _opaque(cv, sy, sx, a, self.color, 0.15, hm, 1.0, flow)
        cv.metal[sy, sx] = np.maximum(cv.metal[sy, sx], a)


class Light(Medium):
    intensity = 1.0
    def kern(self):
        return (3, 0.0, 0.0, 0.0, 0.0, 0.0, float(self.intensity)) if type(self).apply is Light.apply else None
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        cv.E[sy, sx] += (m * self.intensity * load * flow)[..., None] * self.color


class Luminous(Medium):
    """the udbhava line: a crisp opaque core that also emits a soft glow"""
    glow, opacity = 0.18, 1.0
    def kern(self):
        return (2, float(self.opacity), 0.0, 0.0, 0.2, float(self.glow), 0.0) if type(self).apply is Luminous.apply else None
    def apply(self, cv, sy, sx, m, hm, load, flow=1.0):
        a = np.clip(m * self.opacity * 1.4, 0, 1)
        _opaque(cv, sy, sx, a, self.color, 0.0, hm, 0.2)
        cv.E[sy, sx] += (m * self.glow * flow)[..., None] * self.color
