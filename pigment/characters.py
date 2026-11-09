"""
pigment.characters (v6.2): characters a scene file defines itself.

A scene's top-level "characters" maps a name to a definition; the name can then be used wherever a built-in is
accepted. Three kinds:

  puppet    a shadow-theatre puppet (pigment.shadow): either a built-in body ("base": "person" | "boy" | "father" |
            "yama") with new dyes / sizes / extra hides, or hides you cut yourself ("parts", each pinned to a parent).
            Use it as stage.puppets[].type. Poses key its part names (radians), like the built-ins.
  figure    a modelled luminous figure (pigment.figures): capsules / ellipses / polygons, optionally pinned to a
            parent part so a pose can bend them. Use it as a figure passage's "preset", or as a walker's "character".
  creature  a luminous line drawing (strokes, optionally grouped around pivots so a pose can turn them). Built-in
            presets: deer, peacock, bird (CREATURES). Use it as a passage item {"type": "creature", "preset": name}.

Local coordinates everywhere: feet / ground point at (0, 0), facing right (+x), y down, logical px at scale 1.
"""
import math
import numpy as np
from . import rules
from .shadow import Hide, catmull, capsule as hcapsule

# ====================================================================== reuse
def resolve(chars, name, _seen=()):
    """a character with its "extends" chain applied: the parent's definition, then this one's keys on top.
    "parts" / "strokes" merge by name (a part with the same name replaces the parent's, new ones are appended),
    "remove" also drops parts the parent added, and "dyes" {part: colour} recolours parts without restating them."""
    d = dict(chars[name])
    par = d.pop("extends", None)
    if par is None:
        out = d
    else:
        if par in _seen or par == name: raise ValueError(f"character {name!r}: 'extends' loops through {par!r}")
        if par not in chars: raise ValueError(f"character {name!r} extends {par!r}, which is not defined")
        base = resolve(chars, par, _seen + (name,))
        out = {**base, **{k: v for k, v in d.items() if k not in ("parts", "strokes", "remove", "dyes")}}
        for key in ("parts", "strokes"):
            if key in base or key in d:
                merged = [dict(x) for x in base.get(key, [])]
                for x in d.get(key, []):
                    idx = [i for i, y in enumerate(merged) if x.get("name") and y.get("name") == x.get("name")]
                    if idx: merged[idx[0]] = dict(x)
                    else: merged.append(dict(x))
                out[key] = merged
        rm = list(d.get("remove", []))
        if rm:
            out["parts"] = [x for x in out.get("parts", []) if x.get("name") not in rm]
            out["remove"] = list(base.get("remove", [])) + rm
        if base.get("dyes") or d.get("dyes"): out["dyes"] = {**base.get("dyes", {}), **d.get("dyes", {})}
    if out.get("dyes"):
        out["parts"] = [dict(x, dye=out["dyes"][x["name"]]) if x.get("name") in out["dyes"] else x for x in out.get("parts", [])]
    return out


def resolve_all(chars):
    return {k: resolve(chars, k) for k in (chars or {})}


# ====================================================================== creature presets (line art)
def _fan(cx, cy, R, a0=-172, a1=-8, n=15):
    """a peacock's open train: quills from the body out to eyes on an arc"""
    out = []
    for a in np.linspace(math.radians(a0), math.radians(a1), n):
        ex, ey = cx + R * math.cos(a), cy + R * math.sin(a)
        mx, my = cx + R * 0.55 * math.cos(a + 0.03), cy + R * 0.55 * math.sin(a + 0.03)
        out.append(dict(path=[[cx, cy], [mx, my], [ex, ey]], smooth=6, only="fan"))
        out.append(dict(circle=[ex, ey, 4.6], accent=True, only="fan"))
        out.append(dict(circle=[ex, ey, 1.6], accent=True, only="fan", size=1.4))
    arc = [[cx + R * 0.82 * math.cos(math.radians(a)), cy + R * 0.82 * math.sin(math.radians(a))] for a in np.linspace(a0, a1, 12)]
    out.append(dict(path=arc, smooth=6, only="fan", size=0.7))
    return out


CREATURES = {
    "deer": dict(
        doc="a stag in profile, ~130 px tall to the antler tips, ~120 px long. poses: stand, graze, alert (groups neck)",
        groups={"neck": [31, -62]}, poses={"stand": {}, "graze": {"neck": 1.15}, "alert": {"neck": -0.18}},
        strokes=[
            dict(path=[[-50, -60], [-30, -66], [0, -64], [22, -64], [32, -70]], smooth=8),                 # back
            dict(path=[[30, -48], [18, -40], [-10, -40], [-35, -42], [-48, -50], [-50, -60]], smooth=8),  # chest, belly, rump
            dict(path=[[-50, -60], [-56, -58], [-53, -52]], smooth=5),                                     # tail
            dict(path=[[22, -42], [25, -24], [23, -12], [25, 0]], smooth=5),                               # legs
            dict(path=[[14, -41], [12, -24], [15, -12], [13, 0]], smooth=5),
            dict(path=[[-36, -44], [-30, -26], [-38, -14], [-36, 0]], smooth=5),
            dict(path=[[-44, -46], [-40, -28], [-46, -14], [-43, 0]], smooth=5),
            dict(path=[[30, -48], [37, -63], [44, -78]], smooth=5, group="neck"),                          # neck front
            dict(path=[[32, -70], [36, -80], [40, -88]], smooth=5, group="neck"),                          # neck back
            dict(path=[[40, -88], [47, -96], [56, -93], [65, -86], [62, -81], [52, -80], [44, -78]], smooth=6, group="neck"),
            dict(path=[[44, -94], [35, -104], [42, -95]], smooth=4, group="neck"),                        # ear
            dict(path=[[46, -96], [44, -112], [38, -124], [30, -130]], smooth=6, group="neck"),            # antlers
            dict(path=[[44, -112], [52, -121]], group="neck"), dict(path=[[40, -121], [42, -132]], group="neck"),
            dict(path=[[49, -96], [51, -110], [57, -122], [65, -126]], smooth=6, group="neck"),
            dict(path=[[51, -110], [61, -114]], group="neck"),
            dict(circle=[53, -89, 1.3], accent=True, group="neck"),                                        # eye
            dict(circle=[-22, -57, 1.1], accent=True), dict(circle=[-9, -55, 1.1], accent=True), dict(circle=[4, -57, 1.1], accent=True),
        ]),
    "peacock": dict(
        doc="a peacock in profile, ~90 px tall; variant closed (train trailing ~140 px behind) or fan (train open, ~100 px radius)",
        groups={"neck": [6, -42]}, poses={"stand": {}, "bow": {"neck": 0.5}},
        variants=["closed", "fan"],
        strokes=_fan(-12, -40, 96) + [
            dict(path=[[10, -40], [0, -46], [-14, -42], [-24, -32], [-20, -24], [-6, -22], [8, -28], [12, -36]], smooth=6, closed=True),
            dict(path=[[4, -42], [6, -58], [8, -72], [14, -78], [20, -74], [16, -68], [12, -56], [12, -40]], smooth=6, group="neck"),
            dict(path=[[19, -76], [26, -73], [19, -72]], group="neck"),
            dict(circle=[16.5, -75, 1.0], accent=True, group="neck"),
            dict(path=[[13, -78], [10, -89]], group="neck"), dict(path=[[14, -79], [14, -91]], group="neck"), dict(path=[[15, -78], [18, -90]], group="neck"),
            dict(circle=[10, -90, 1.5], accent=True, group="neck"), dict(circle=[14, -92, 1.5], accent=True, group="neck"), dict(circle=[18, -91, 1.5], accent=True, group="neck"),
            dict(path=[[-2, -23], [-1, -12], [1, 0]], smooth=4), dict(path=[[-10, -23], [-12, -12], [-10, 0]], smooth=4),
            dict(path=[[-4, 0], [6, 0]]), dict(path=[[-15, 0], [-5, 0]]),
            dict(path=[[-22, -30], [-60, -24], [-100, -14], [-140, -6]], smooth=8, only="closed"),
            dict(path=[[-22, -27], [-60, -18], [-100, -8], [-138, 0]], smooth=8, only="closed"),
            dict(path=[[-20, -34], [-60, -30], [-100, -22], [-136, -14]], smooth=8, only="closed"),
            dict(circle=[-70, -21, 3.2], accent=True, only="closed"), dict(circle=[-100, -13, 3.4], accent=True, only="closed"),
            dict(circle=[-128, -6, 3.4], accent=True, only="closed"),
        ]),
    "bird": dict(
        doc="a small songbird, ~25 px tall perched; variant perched or flying (wings raised)",
        groups={}, poses={"stand": {}}, variants=["perched", "flying"],
        strokes=[
            dict(path=[[10, -14], [4, -20], [-6, -18], [-14, -10], [-22, -6]], smooth=6),
            dict(path=[[10, -14], [8, -8], [0, -5], [-10, -7], [-22, -6]], smooth=6),
            dict(path=[[10, -14], [12, -20], [17, -21], [20, -17], [10, -14]], smooth=5),
            dict(path=[[19, -19], [25, -17], [19, -16]]),
            dict(circle=[15.5, -18.5, 0.8], accent=True),
            dict(path=[[4, -15], [-6, -13], [-14, -9]], smooth=4, only="perched"),
            dict(path=[[0, -5], [1, 0]], only="perched"), dict(path=[[-3, -5], [-3, 0]], only="perched"),
            dict(path=[[2, -17], [-4, -30], [-14, -38]], smooth=5, only="flying"),
            dict(path=[[4, -17], [8, -32], [16, -40]], smooth=5, only="flying"),
        ]),
}


# ---- v6.3 creatures for Gajendra Moksha: elephant, crocodile, lotus, garuda (light)
def _feathers(side, n=9, R=118, a0=-172, a1=-104, sx=10, sy=-50, only=None):
    out = []
    for k, a in enumerate(np.linspace(math.radians(a0), math.radians(a1), n)):
        rr = R * (0.72 + 0.28 * math.sin(math.pi * (k + 0.5) / n))
        ex, ey = sx * side + side * abs(rr * math.cos(a)), sy + rr * math.sin(a)
        mx, my = sx * side + side * abs(rr * 0.5 * math.cos(a + 0.12)), sy + rr * 0.5 * math.sin(a + 0.12) - 6
        d = dict(path=[[sx * side, sy], [mx, my], [ex, ey]], smooth=6, size=0.8)
        tip = dict(circle=[ex, ey, 2.2], accent=True, size=1.2)
        if only: d["only"] = only; tip["only"] = only
        out += [d, tip]
    return out


def _lotus(cx=0.0, by=0.0, s=1.0, only=None, group=None):
    """a lotus bloom whose base sits at (cx, by): a pointed centre petal, two pairs of side petals, two flat outer ones"""
    P = lambda pts: [[cx + x * s, by + y * s] for x, y in pts]
    out = [dict(path=P([[0, 0], [-6, -12], [0, -27], [6, -12], [0, 0]]), smooth=5, accent=True),
           dict(path=P([[-2, 0], [-14, -8], [-15, -22], [-6, -12], [-2, 0]]), smooth=5, accent=True),
           dict(path=P([[2, 0], [14, -8], [15, -22], [6, -12], [2, 0]]), smooth=5, accent=True),
           dict(path=P([[-3, 1], [-22, -2], [-27, -12], [-12, -6], [-3, 1]]), smooth=5),
           dict(path=P([[3, 1], [22, -2], [27, -12], [12, -6], [3, 1]]), smooth=5),
           dict(circle=[cx, by - 9 * s, 1.6 * s], accent=True, size=1.3)]
    for d in out:
        if only: d["only"] = only
        if group: d["group"] = group
    return out


_TRUNK_A = [[110, -112], [115, -84], [113, -56], [107, -30], [110, -14], [119, -9]]
_TRUNK_B = [[99, -106], [102, -80], [100, -54], [95, -30], [99, -16], [107, -12]]
CREATURES.update({
    "elephant": dict(
        doc="v6.3: the elephant king in profile, ~150 px tall, ~230 px long, a jewelled headdress and a caparison edge. "
            "poses: stand, bathe (trunk forward, spraying), raise (trunk lifted), pray (trunk high, head raised), strain "
            "(head down, pulling back); groups head, trunk. variant 'lotus' puts a lotus in the trunk tip (use with raise / pray)",
        groups={"head": [60, -112], "trunk": [104, -112]},
        poses={"stand": {}, "bathe": {"trunk": -0.9}, "raise": {"trunk": -2.1, "head": -0.06}, "pray": {"trunk": -2.6, "head": -0.14},
               "strain": {"head": 0.16, "trunk": 0.35}},
        variants=["plain", "lotus"],
        strokes=[
            dict(path=[[-96, -92], [-72, -128], [-30, -142], [12, -140], [42, -131], [60, -116]], smooth=8),          # back
            dict(path=[[-96, -92], [-101, -68], [-97, -46]], smooth=5),                                                # rump
            dict(path=[[-97, -46], [-93, -20], [-91, 0]], smooth=5), dict(path=[[-70, -50], [-68, -22], [-66, 0]], smooth=5),   # hind leg
            dict(path=[[-93, 0], [-64, 0]], size=0.9),
            dict(path=[[-66, -48], [-40, -42], [0, -42], [24, -46]], smooth=6),                                        # belly
            dict(path=[[24, -46], [24, -20], [22, 0]], smooth=5), dict(path=[[52, -64], [51, -26], [49, 0]], smooth=5),  # front leg
            dict(path=[[20, 0], [51, 0]], size=0.9),
            dict(path=[[-82, -46], [-82, -18], [-80, 0]], smooth=4, size=0.6), dict(path=[[36, -48], [37, -20], [35, 0]], smooth=4, size=0.6),
            dict(path=[[-92, -22], [-82, -25]], size=0.6), dict(path=[[-91, -10], [-82, -12]], size=0.6),
            dict(path=[[23, -22], [49, -24]], size=0.6), dict(path=[[22, -10], [49, -11]], size=0.6),
            dict(path=[[-99, -88], [-108, -68], [-106, -50]], smooth=5), dict(path=[[-106, -50], [-109, -44], [-103, -45]], size=0.7),   # tail
            dict(path=[[-62, -127], [-22, -111], [18, -113], [48, -121]], smooth=6, accent=True, size=0.7),           # caparison edge
            dict(circle=[-20, -112, 2.0], accent=True), dict(circle=[18, -114, 2.0], accent=True),
            dict(path=[[60, -116], [72, -140], [92, -147], [107, -135], [111, -112]], smooth=6, group="head"),         # forehead
            dict(path=[[64, -128], [47, -119], [41, -95], [50, -73], [64, -79], [72, -100]], smooth=6, closed=True, group="head"),   # ear
            dict(path=[[96, -100], [86, -91], [74, -94]], smooth=4, group="head"),
            dict(circle=[92, -123, 1.6], accent=True, group="head"),
            dict(circle=[80, -143, 1.8], accent=True, group="head"), dict(circle=[89, -146, 2.2], accent=True, group="head"),
            dict(circle=[98, -143, 1.8], accent=True, group="head"),
            dict(path=[[99, -101], [116, -95], [127, -102]], smooth=4, accent=True, group="head", size=1.2),           # tusk
            dict(path=_TRUNK_A, smooth=6, group="trunk"), dict(path=_TRUNK_B, smooth=6, group="trunk"),
            dict(path=[[101, -66], [112, -66]], size=0.5, group="trunk"), dict(path=[[99, -46], [110, -45]], size=0.5, group="trunk"),
        ] + [dict(d, only="lotus", group="trunk") for d in _lotus(115, -6, 0.75)]
        + [dict(path=[[112, -8], [114, -2]], only="lotus", group="trunk", size=0.8)]),
    "crocodile": dict(
        doc="v6.3: a crocodile in profile, low in the water, ~40 px tall, ~310 px long (snout +140, tail -170). "
            "poses: rest, bite (jaw open), thrash (tail swung); groups jaw, tail",
        groups={"jaw": [60, -13], "tail": [-80, -14]}, poses={"rest": {}, "bite": {"jaw": 0.34}, "thrash": {"tail": -0.28, "jaw": 0.2}},
        strokes=[
            dict(path=[[58, -22], [96, -23], [128, -17], [138, -12], [128, -10]], smooth=6),                            # upper jaw
            dict(path=[[60, -12], [98, -8], [132, -8]], smooth=5, group="jaw"),                                        # lower jaw
            dict(path=[[80, -12], [84, -16], [88, -12], [92, -16], [96, -12], [100, -16], [104, -12], [108, -15], [112, -11], [116, -14]], accent=True, size=0.7),
            dict(path=[[54, -22], [62, -31], [72, -26]], smooth=4), dict(circle=[65, -27, 1.4], accent=True),
            dict(path=[[58, -22], [20, -29], [-30, -27], [-80, -19]], smooth=7),                                      # back
            dict(path=[[60, -10], [20, -6], [-30, -6], [-80, -7]], smooth=6),                                         # belly
            dict(path=[[-80, -19], [-130, -11], [-172, -4]], smooth=6, group="tail"), dict(path=[[-80, -7], [-130, -4], [-172, -3]], smooth=6, group="tail"),
            dict(path=[[30, -27], [24, -33], [18, -28], [12, -34], [6, -28], [0, -34], [-6, -28], [-12, -33], [-18, -27], [-24, -32], [-30, -27]], accent=True, size=0.6),
            dict(path=[[-84, -19], [-90, -24], [-96, -17], [-104, -22], [-110, -15], [-118, -19], [-124, -13]], accent=True, size=0.6, group="tail"),
            dict(path=[[30, -8], [36, 0], [46, 2]], smooth=4), dict(path=[[-48, -7], [-54, 1], [-45, 3]], smooth=4),
            dict(path=[[10, -18], [-10, -17]], size=0.5), dict(path=[[-30, -16], [-52, -14]], size=0.5),
        ]),
    "lotus": dict(
        doc="v6.3: a lotus, ~30 px tall. variants bloom (flower on a pad), bud (closed, on a stalk), pad (leaf only), "
            "stem (flower on a 60 px stalk, to hold or to rise from the water). color = leaves/stalk, accent = petals",
        groups={}, poses={"stand": {}}, variants=["bloom", "bud", "pad", "stem"],
        strokes=_lotus(0, -2, 1.0, only="bloom") + _lotus(0, -60, 1.0, only="stem")
        + [dict(path=[[-26, 2], [-14, -3], [10, -3], [26, 1], [12, 5], [-12, 5], [-26, 2]], smooth=5, only="bloom", size=0.8),
           dict(path=[[-28, 0], [-14, -5], [12, -5], [28, -1], [14, 5], [-12, 5], [-28, 0]], smooth=5, only="pad"),
           dict(path=[[0, -1], [-9, 3]], only="pad", size=0.6), dict(path=[[0, -1], [10, 3]], only="pad", size=0.6),
           dict(path=[[0, 0], [2, -30], [0, -60]], smooth=5, only="stem", size=0.8),
           dict(path=[[0, 0], [1, -16], [0, -30]], smooth=4, only="bud", size=0.8),
           dict(path=[[0, -30], [-6, -40], [0, -54], [6, -40], [0, -30]], smooth=5, accent=True, only="bud"),
           dict(path=[[-1, -32], [-3, -42], [0, -50]], smooth=4, accent=True, only="bud", size=0.6)]),
    "garuda": dict(
        doc="v6.3: Garuda as light (abstract, respectful): a flame-like body, a crested head with a beak, wings of luminous "
            "feather rays ~230 px across; variants spread (wings level) and rise (wings lifted). Draw it in a light colour "
            "with a bright accent; the Lord himself is shown only as glow above it",
        groups={}, poses={"stand": {}}, variants=["spread", "rise"],
        strokes=[dict(path=[[0, 0], [-7, -26], [-3, -52], [0, -60], [3, -52], [7, -26], [0, 0]], smooth=6, closed=True),
                 dict(circle=[0, -68, 7], size=1.0), dict(path=[[5, -70], [15, -66], [5, -63]], accent=True),
                 dict(circle=[2.5, -69, 1.1], accent=True),
                 dict(path=[[-3, -74], [-7, -86], [0, -80], [4, -90], [5, -76]], smooth=3, accent=True, size=0.8),
                 # tail: a fan of long feather rays with flared tips (the v6.3 first cut, a forked V, read as a fish's tail)
                 ] + [dict(path=[[0.3 * dx, 0], [0.55 * dx, 14], [dx, 30 - 0.12 * abs(dx)], [dx * 1.08 + (2 if dx >= 0 else -2), 35 - 0.12 * abs(dx)]],
                           smooth=4, size=0.75 if dx else 0.85) for dx in (-13, -6.5, 0, 6.5, 13)] + [
                 dict(path=[[-15, 31], [-8, 35], [0, 37], [8, 35], [15, 31]], smooth=4, size=0.55, accent=True)]
        + _feathers(-1, only="spread") + _feathers(1, only="spread")
        + _feathers(-1, a0=-150, a1=-62, only="rise") + _feathers(1, a0=-150, a1=-62, only="rise")),
})


def creature_def(name, chars):
    """a creature definition by name: a scene character (kind creature, may extend a preset) or a preset"""
    if chars and name in chars:
        d = dict(chars[name])
        if d.get("base"):
            b = dict(CREATURES[d["base"]]); extra = d.get("strokes", [])
            b.update({k: v for k, v in d.items() if k not in ("strokes", "base", "kind")})
            b["strokes"] = list(CREATURES[d["base"]]["strokes"]) + list(extra)
            return b
        return d
    return CREATURES[name]


def creature_paths(defn, x, y, scale=1.0, facing=1, pose=None, variant=None):
    """-> [(points (n,2) logical, accent bool, size factor)] placed in the frame"""
    poses = defn.get("poses", {}); groups = defn.get("groups", {})
    ang = dict(poses.get(pose, {})) if isinstance(pose, str) else dict(pose or {})
    vs = defn.get("variants")
    var = variant or (vs[0] if vs else None)
    out = []
    for s in defn["strokes"]:
        if s.get("only") and s["only"] != var: continue
        if "circle" in s:
            cx, cy, r = s["circle"]; a = np.linspace(0, 2 * math.pi, max(10, int(6 + r * 4)))
            pts = np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]
        else:
            pts = np.asarray(s["path"], float)
            if s.get("smooth"): pts = rules.catmull(pts, int(s["smooth"]), closed=bool(s.get("closed", False)))
            elif s.get("closed"): pts = np.vstack([pts, pts[:1]])
        g = s.get("group")
        if g and ang.get(g):
            px, py = groups[g]; a = float(ang[g]); c, sn = math.cos(a), math.sin(a)
            q = pts - (px, py); pts = np.c_[q[:, 0] * c - q[:, 1] * sn, q[:, 0] * sn + q[:, 1] * c] + (px, py)
        pts = np.c_[x + pts[:, 0] * scale * facing, y + pts[:, 1] * scale]
        out.append((pts, bool(s.get("accent", False)), float(s.get("size", 1.0))))
    return out


# ====================================================================== figures (modelled, luminous)
def _chain(parts, pose):
    """part -> 3x3 local->figure transform, through parents (pins in the parent's coordinates)"""
    by = {p["name"]: p for p in parts if p.get("name")}
    M = {}
    def get(n):
        if n in M: return M[n]
        p = by[n]; a = float(pose.get(n, p.get("angle", 0.0)))
        px, py = p.get("pin", [0, 0])
        R = np.array([[math.cos(a), -math.sin(a), px], [math.sin(a), math.cos(a), py], [0, 0, 1.0]])
        M[n] = (get(p["parent"]) if p.get("parent") else np.eye(3)) @ R
        return M[n]
    for n in by: get(n)
    return M


def build_figure(defn, x, gy, s=1.0, facing=1, pose=None):
    """a scene-defined modelled figure -> figures.Figure placed with its feet at (x, gy)"""
    return _build(defn, defn["parts"], x, gy, s, facing, dict(pose or {}))


def _build(defn, allparts, x, gy, s, facing, pose):
    from .figures import Figure
    fig = Figure(); parts = defn["parts"]
    M = _chain(allparts, pose)
    def T(n, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        if n in M: pts = (np.c_[pts, np.ones(len(pts))] @ M[n].T)[:, :2]
        return np.c_[x + pts[:, 0] * s * facing, gy + pts[:, 1] * s]
    for p in parts:
        n = p.get("name"); sh = p.get("shape") or ("capsule" if "a" in p else ("ellipse" if "rx" in p else "poly"))
        if sh == "capsule":
            (a,), (b,) = T(n, p["a"]), T(n, p["b"]); r = p.get("r", [4, 4]); r = r if isinstance(r, list) else [r, r]
            fig.capsule(tuple(a), tuple(b), r[0] * s, r[1] * s)
        elif sh == "ellipse":
            (c,) = T(n, p.get("c", [0, 0])); rot = math.atan2(M[n][1, 0], M[n][0, 0]) if n in M else 0.0
            fig.ellipse(c[0], c[1], p["rx"] * s, p["ry"] * s, (float(p.get("ang", 0.0)) + rot) * facing)
        else:
            pts = np.asarray(p["poly"], float)
            if p.get("smooth"): pts = rules.catmull(pts, int(p["smooth"]), closed=True)
            fig.poly(T(n, pts))
    return fig


def figure_groups(defn, x, gy, s=1.0, facing=1, pose=None):
    """v6.3: a figure character whose parts carry their own "palette" (skin, robe, beard...) is painted as one modelled
    figure per run of parts sharing a palette (back to front), so each region gets its own tone and contour (the robe
    no longer melts into the face as one blob). -> [(palette or None, Figure)], line paths [(pts, line dict)]"""
    from .figures import Figure
    pose = dict(pose or {}); parts = defn["parts"]
    runs = []                                   # consecutive parts with one palette = one region (keeps back-to-front order)
    for prt in parts:
        k = prt.get("palette")
        if runs and json_key(runs[-1][0]) == json_key(k): runs[-1][1].append(prt)
        else: runs.append((k, [prt]))
    out = [(pal, _build(dict(defn, parts=ps), parts, x, gy, s, facing, pose)) for pal, ps in runs]
    return out, figure_lines(defn, x, gy, s, facing, pose)


def json_key(v):
    import json
    return json.dumps(v, sort_keys=True)


def figure_lines(defn, x, gy, s=1.0, facing=1, pose=None):
    """v6.3: a figure character's drawn lines ("lines": [{path, part, smooth, width, color, glow, opacity, closed}]):
    folds of a robe, a sash edge, a hem, the line of a beard. Local coords, moved with their part's pose."""
    M = _chain(defn["parts"], dict(pose or {})); out = []
    for ln in defn.get("lines") or []:
        pts = np.asarray(ln["path"], float)
        if ln.get("smooth"): pts = rules.catmull(pts, int(ln["smooth"]), closed=bool(ln.get("closed", False)))
        n = ln.get("part")
        if n in M: pts = (np.c_[pts, np.ones(len(pts))] @ M[n].T)[:, :2]
        out.append((np.c_[x + pts[:, 0] * s * facing, gy + pts[:, 1] * s], ln))
    return out


def walk_pose(defn, step):
    """a figure character's pose at stride phase step in [-1, 1]: "walk": {"part": [angle at -1, angle at +1]}"""
    out = {}
    for n, (a, b) in (defn.get("walk") or {}).items():
        out[n] = a + (b - a) * (step + 1) / 2
    return out


# ====================================================================== puppets (shadow theatre)
def _poly(d, k):
    if "capsule" in d:
        (x0, y0), (x1, y1), w0, w1 = d["capsule"]; return hcapsule((x0 * k, y0 * k), (x1 * k, y1 * k), w0 * k, w1 * k)
    if "ellipse" in d:
        cx, cy, rx, ry = d["ellipse"]; a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        return np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)] * k
    pts = np.asarray(d["poly"], float) * k
    return catmull(pts, int(d["smooth"])) if d.get("smooth") else pts


BUILTIN_K = {"boy": 1.0, "father": 1.55, "yama": 1.9}


def _copied(ref, k, seed, color, dye=None):
    """a built-in puppet's hide ("boy.head", "father.beard", "yama.crown"), rescaled to this puppet's size"""
    import copy
    from . import puppets as PP
    who, part = ref.split(".", 1)
    src = getattr(PP, who)(lambda t: dict(x=0, y=0)).parts[part]["h"]
    f = k / BUILTIN_K[who]; h = copy.deepcopy(src)
    h.poly = h.poly * f; h.ink *= f; h.seed = seed
    h.regions = [(p * f, c) for p, c in h.regions]
    h.lines = [(p * f, w * f, cl) for p, w, cl in h.lines]
    h.hole_rows = [r if isinstance(r[0], str) else (r[0] * f, r[1] * f, r[2] * f, r[3]) for r in h.hole_rows]
    if dye is not None: h.dye = np.array(color(dye), np.float32) / 255
    return h


def _hide(d, k, seed, color):
    if d.get("copy"): return _copied(d["copy"], k, seed, color, d.get("dye"))
    h = Hide(_poly(d, k), color(d.get("dye", [200, 150, 90])), ink=float(d.get("ink", 1.4)), seed=seed, sweep=tuple(d["sweep"]) if isinstance(d.get("sweep"), list) else d.get("sweep", (0.35, 1.0)))
    for r in d.get("regions", []):
        h.region(_poly(r, k), color(r.get("dye", [180, 40, 30])))
    for ln in d.get("lines", []):
        pts = np.asarray(ln["path"], float) * k
        if ln.get("smooth"): pts = catmull(pts, int(ln["smooth"]), closed=bool(ln.get("closed", False)))
        h.line(pts, float(ln.get("width", 0.8)) * k, bool(ln.get("closed", False)))
    for ho in d.get("holes", []):
        pts = np.asarray(ho["path"], float) * k
        if ho.get("smooth"): pts = catmull(pts, int(ho["smooth"]), closed=bool(ho.get("closed", False)))
        h.holes(pts, float(ho.get("spacing", 4.0)) * k, float(ho.get("r", 0.9)) * k, bool(ho.get("closed", False)))
    return h


PERSON_KEYS = ("size", "legs", "torso", "head", "skin", "dhoti", "border", "beard", "crown", "sweep")


def build_puppet(defn, pose, z=0, color=None, name="puppet"):
    """a scene-defined puppet -> shadow.Puppet"""
    from . import puppets as PP
    from .shadow import Puppet
    color = color or (lambda c: tuple(c))
    base = defn.get("base")
    seed = int(defn.get("seed", 71))
    if base in ("boy", "father", "yama") and not any(k in defn for k in PERSON_KEYS):
        pup = getattr(PP, base)(pose, z=z); k = {"boy": 1.0, "father": 1.55, "yama": 1.9}[base]
    elif base in ("person", "boy", "father", "yama"):
        dflt = {"person": {}, "boy": {}, "father": dict(size=1.55, legs=1.12, torso=1.02, head=0.82, skin=(184, 118, 72), dhoti=(238, 232, 214),
                                                         border=(40, 128, 84), beard=True),
                "yama": dict(size=1.9, torso=1.05, head=0.85, skin=(70, 168, 128), dhoti=(190, 44, 40), border=PP.GOLD, crown=True)}[base]
        a = {**dflt, **{kk: defn[kk] for kk in PERSON_KEYS if kk in defn}}
        k = float(a.get("size", 1.0))
        parts, J = PP.person(k, legs=a.get("legs", 1.0), torso=a.get("torso", 1.0), headk=a.get("head", 1.0),
                             skin=color(a.get("skin", PP.SKIN)), dhoti=color(a.get("dhoti", PP.CREAM)), border=color(a.get("border", PP.RED)),
                             beard=bool(a.get("beard", False)), crown=bool(a.get("crown", False)), seed=seed, sweep=a.get("sweep", 0.6))
        for r in defn.get("remove", []): parts.pop(r, None)
        rods = [tuple(r) for r in defn["rods"]] if defn.get("rods") else [("ffore", (0, 19), 14 * k), ("dhoti", (0, -40), -6 * k)]
        pup = PP.build(name, parts, J, pose, z=z, rods=rods)
    else:
        k = float(defn.get("size", 1.0))
        pup = Puppet(name, pose, z=z, rods=[(r[0], tuple(r[1]), r[2]) for r in defn.get("rods", [])])
    for i, d in enumerate(defn.get("parts", [])):     # extra (or all) hides, each pinned to a parent part
        par = d.get("parent")
        if par is not None and par not in pup.parts:
            raise ValueError(f"part {d.get('name')!r}: parent {par!r} is not defined before it (parts: {list(pup.parts)})")
        at = np.asarray(d.get("pin", [0, 0]), float) * k
        pup.add(d["name"], _hide(d, k, seed + 101 + i, color), par, at)
        o = pup.order; o.remove(d["name"])
        if d.get("behind"): o.insert(0, d["name"])
        elif d.get("before") in o: o.insert(o.index(d["before"]), d["name"])
        elif d.get("after") in o: o.insert(o.index(d["after"]) + 1, d["name"])
        else: o.append(d["name"])
    for n, c in (defn.get("dyes") or {}).items():       # recolour built-in hides too
        if n in pup.parts and not any(d.get("name") == n for d in defn.get("parts", [])):
            pup.parts[n]["h"].dye = np.array(color(c), np.float32) / 255
    if not pup.parts: raise ValueError("a puppet needs a 'base' or at least one part")
    return pup


def puppet_parts(defn):
    """part names a puppet character will have (for validation and the catalog), without cutting hides"""
    base = defn.get("base"); names = []
    if base in ("boy", "father", "person"):
        names = ["bupper", "bfore", "bhand", "dhoti", "feet", "torso", "head", "knot", "fupper", "ffore", "fhand"] + (["beard"] if (defn.get("beard") or (base == "father" and "beard" not in defn)) else [])
        if defn.get("crown"): names.remove("knot")
    elif base == "yama":
        names = ["locks", "bupper", "bfore", "bhand", "dhoti", "feet", "torso", "head", "crown", "staff", "fupper", "ffore", "fhand"]
    names = [n for n in names if n not in defn.get("remove", [])]
    return names + [d.get("name") for d in defn.get("parts", []) if isinstance(d, dict)]


def walk_overlay(walks, base_pose):
    """puppet walk cycles on top of keyed poses: bob, a rock of the body, swinging arms"""
    def f(t):
        P = base_pose(t)
        for w in walks:
            t0, t1 = float(w["t0"]), float(w["t1"])
            if not (t0 < t < t1): continue
            env = min(1.0, (t - t0) / 0.3, (t1 - t) / 0.3)
            ph = 2 * math.pi * (t - t0) / float(w.get("stride", 0.7))
            P["y"] = P.get("y", 0) - float(w.get("bob", 3.0)) * abs(math.sin(ph)) * env
            P["rot"] = P.get("rot", 0.0) + float(w.get("rock", 0.03)) * math.sin(ph) * env
            sw = float(w.get("swing", 0.3)) * math.sin(ph) * env
            for j, sgn in (("fupper", 1), ("bupper", -1)):
                P[j] = P.get(j, 0.0) + sgn * sw
        return P
    return f
