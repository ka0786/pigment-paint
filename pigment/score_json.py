"""
pigment.score_json — run a painting from a JSON scene file.

{
  "canvas":  {"width": 1280, "height": 720, "paper": [236,228,210] | "auto", "seed": 1, "scale": 1 | 2},
  "render":  {"fps": 24, "tail": 3.0, "light": [-2.4,-1.2], "elev": 0.55, "camera": [[1,0.5,0.5],[1.04,0.5,0.5]],
              "encode": "delivery" | "master" | "draft", "out_size": [w,h], "glow_cap": 9.0, "white": 1.2, "grain": 1.2},
  "passages": [ {"name": "...", "start": 1.0 | "after": "...", "gap": 0.0, "hands": 1, "travel": 900, "pause": 0.05,
                 "items": [ <item>, ... ]} ]
}
item types:
  {"type": "stroke", "path": [[x,y],...], "smooth": 8, "brush": "Rigger", "size": 1.2,
   "medium": {"type": "Luminous", "color": [r,g,b], ...medium params}, "speed": 240, "dur": null, "taper": [0.1,0.3], ...}
  {"type": "handwriting", "text": "...", "x": 800, "y": 470, "height": 44, "font": "scripts", "brush": "Rigger", "size": 1.4,
   "medium": {...}, "speed": 240}
  {"type": "photo", "image": "refs/ref_tree.png", "layers": [{"radius": 22, "threshold": 0.0, "max_steps": 5,
   "brush": "Flat", "body": 0.5, "seconds": 7.0, "size": 0.85}, ...], "pickup": 0.1, "overshoot": 0.6,
   "lights": {"strength": 1.0, "twinkle": true} | false}      # one passage per layer, then a light pass
  {"type": "twinkle", "x":..., "y":..., "color": [...], "radius": 2, "t0": 1, "period": 3, "amp": 0.7, "strength": 0.3}
"fades": [ {"after": "<passage>" | "t0": 12.0, "gap": 1.0, "dur": 3.0, "keep": 0.0,
             "passage": "<name or list>" | "rect": [x0,y0,x1,y1] | (whole canvas), "what": ["paint","light"]} ]
   erasure inside one render: paint and glow drain away from the target (keep = what remains).
   add "layer": "<name>" to erase only on that sheet (default: through every sheet).
"layers": [ {"name": "veil", "opacity": 1.0} ]      sheets above the base; a passage paints on one with "layer": "veil"
"opacity": [ {"layer": "veil", "after": "<passage>" | "t0": 9.0, "gap": 0.5, "dur": 2.0, "to": 0.0} ]
   non-destructive: the whole sheet dissolves or returns; sheets under it are untouched.
Coordinates are pixels; values in [0,1] for x/y may be given as fractions with "frac": true.
"""
import json, math, os
import numpy as np
from . import tools, rules, guide
from .canvas import Canvas
from .painter import Painter

STROKE_KEYS = ("taper", "end_p", "load", "dry", "drybrush", "wobble", "speed", "dur", "size", "spacing")


def _medium(spec):
    spec = dict(spec); cls = getattr(tools, spec.pop("type")); col = spec.pop("color", (255, 255, 255))
    return cls(tuple(col), **spec) if cls is not tools.GoldLeaf else cls(**spec)


def _brush(name, size):
    return getattr(tools, name)(size)


def run(path, out=None, previews=None, scene=None):
    """path: the scene file; relative image paths resolve from its folder. scene: the scene as a dict instead
    of reading path (agents send scenes inline; path then only names the folder images resolve from)."""
    base = os.path.dirname(os.path.abspath(path))
    S = scene if scene is not None else json.load(open(path))
    c = S.get("canvas", {}); W, H = c.get("width", 1280), c.get("height", 720)
    paper = c.get("paper", (236, 228, 210))
    if paper == "auto":           # toned ground (imprimatura): the reference's average colour, a touch darker
        img = next(it["image"] for ps in S["passages"] for it in ps.get("items", []) if it["type"] == "photo")
        paper = tuple((guide.load_reference(os.path.join(base, img), W, H).mean((0, 1)) * 255 * 0.85).tolist())
    cv = Canvas(W, H, paper=tuple(paper), seed=c.get("seed", 0), scale=c.get("scale", 1))
    p = Painter(cv, seed=c.get("seed", 0)); rng = p.rng
    for L in S.get("layers", []):
        p.layer(L["name"], L.get("opacity", 1.0))
    last = None
    for ps in S["passages"]:
        photo = [it for it in ps.get("items", []) if it["type"] == "photo"]
        if photo:
            last = _photo(p, photo[0], ps, base, W, H, last); continue
        kw = dict(hands=ps.get("hands", 1), travel=ps.get("travel", 900.0), pause=ps.get("pause", 0.05), layer=ps.get("layer"))
        if "start" in ps: kw["start"] = ps["start"]
        else: kw["after"] = ps.get("after", last); kw["gap"] = ps.get("gap", 0.0)
        with p.passage(ps["name"], **kw):
            for it in ps.get("items", []):
                _item(p, it, W, H, rng, base)
        last = ps["name"]
    fade_end = 0.0
    for f in S.get("fades", []):
        t0 = f["t0"] if "t0" in f else p.ends[f["after"]] + f.get("gap", 0.0)
        p.fade(t0, f.get("dur", 2.0), keep=f.get("keep", 0.0), passage=f.get("passage"), rect=f.get("rect"),
               soft=f.get("soft", 4.0), what=tuple(f.get("what", ("paint", "light"))), layer=f.get("layer", "*"))
        fade_end = max(fade_end, t0 + f.get("dur", 2.0))
    for o in S.get("opacity", []):
        t0 = o["t0"] if "t0" in o else p.ends[o["after"]] + o.get("gap", 0.0)
        p.opacity(o["layer"], t0, o.get("dur", 2.0), o.get("to", 0.0))
        fade_end = max(fade_end, t0 + o.get("dur", 2.0))
    r = S.get("render", {})
    spec = {"duration": max(max(p.ends.values()), fade_end) + r.get("tail", 3.0), "fps": r.get("fps", 24),
            "light": tuple(r.get("light", (-2.4, -1.2))), "elev": r.get("elev", 0.55)}
    if r.get("camera"): spec["camera"] = tuple(tuple(v) for v in r["camera"])
    spec.update({k: r[k] for k in ("encode", "out_size", "glow_cap", "white", "grain", "bloom") if k in r})
    if out: p.render(out, spec, previews=previews)
    return p, spec


def _xy(pts, it, W, H):
    a = np.asarray(pts, float)
    return a * [W, H] if it.get("frac") else a


def _item(p, it, W, H, rng, base):
    t = it["type"]
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in it.items() if k in STROKE_KEYS}
    if t == "stroke":
        pts = _xy(it["path"], it, W, H)
        if it.get("smooth"): pts = rules.catmull(pts, it["smooth"], closed=it.get("closed", False))
        p.stroke(pts, _brush(it.get("brush", "Round"), it.get("size", 2)), _medium(it["medium"]), **kw)
    elif t == "handwriting":
        x, y = (it["x"] * W, it["y"] * H) if it.get("frac") else (it["x"], it["y"])
        br = _brush(it.get("brush", "Rigger"), it.get("size", 1.2))
        for s in rules.handwriting(it["text"], x, y, it.get("height", 40), font=it.get("font", "scripts"),
                                   rng=rng, jitter=it.get("jitter", 0.1), slant=it.get("slant", 0.1)):
            p.stroke(s, br, _medium(it["medium"]), **{"taper": (0.08, 0.25), "end_p": 0.35, "wobble": 0.1, **kw})
    elif t == "twinkle":
        p.twinkle(it["x"], it["y"], it.get("color", (210, 220, 255)), it.get("radius", 2), it.get("t0", 0),
                  it.get("period", 3), it.get("amp", 0.7), it.get("strength", 0.3))


def _overshoot(pts, d):
    """extend both ends by d px so the taper lands outside the planned mark (the plan assumes full width
    from the first point; without this every stroke start leaves a hole, worst along the canvas edge)"""
    pts = np.asarray(pts, float)
    a, b = pts[1] - pts[0], pts[-1] - pts[-2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    a = a / na if na > 1e-6 else np.array([1.0, 0.0]); b = b / nb if nb > 1e-6 else a
    return np.vstack([pts[0] - a * d, pts, pts[-1] + b * d])


def _photo(p, it, ps, base, W, H, last):
    ref = guide.load_reference(os.path.join(base, it["image"]), W, H)
    L = it["layers"]
    layers, _ = guide.plan_from_image(ref, radii=[l["radius"] for l in L], thresholds=[l.get("threshold", 0.08) for l in L],
                                      max_steps=[l.get("max_steps", 10) for l in L], rng=p.rng)
    prev = last
    for spec, (R, strokes) in zip(L, layers):
        br = _brush(spec.get("brush", "Filbert"), R)
        # the plan's marks have round caps (full radius past each end), so reach the cap, then overshoot to taper
        ov, sz = it.get("overshoot", 0.6), spec.get("size", 0.85)
        strokes = [(_overshoot(pts, r * (sz + ov)), r, col) for pts, r, col in strokes]
        durs = [max(0.05, float(np.linalg.norm(np.diff(s[0], axis=0), axis=1).sum()) / (240 + 30 * R)) for s in strokes]
        hands = max(1, int(math.ceil((sum(durs) + 0.02 * len(durs)) / spec.get("seconds", 8.0))))
        name = f"{ps['name']}-r{R}"
        kw = dict(hands=hands, travel=4000.0, pause=0.02)
        if prev is None: kw["start"] = ps.get("start", 1.0)
        else: kw["after"] = prev; kw["gap"] = ps.get("gap", 0.0) if prev == last else spec.get("overlap", -0.6)
        with p.passage(name, **kw):
            for (pts, r, col), d in zip(strokes, durs):
                med = tools.Oil(tuple(np.clip(col * 255, 0, 255)), body=spec.get("body", 0.7), pickup=it.get("pickup", 0.1), opacity=0.97)
                # press-in / lift-off happen inside the overshoot, so the planned mark gets full pressure
                L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
                tp = min(0.45, r * ov / max(L, 1e-3))
                p.stroke(pts, br, med, size=r * sz, dur=d, taper=(tp, tp), end_p=0.3, dry=0.25, wobble=0.25,
                         spacing=it.get("spacing", 0.4))
        prev = name
    lt = it.get("lights", {"strength": 1.0})
    if lt:                               # stars, fireflies, glints: laid in light, after the paint
        lights = guide.find_lights(ref)
        name = f"{ps['name']}-lights"
        with p.passage(name, after=prev, gap=lt.get("gap", 0.4), hands=lt.get("hands", 16), travel=6000.0, pause=0.02):
            for x, y, rad, col, s in lights:
                k = s * lt.get("strength", 1.0)
                p.stroke([(x, y), (x + 0.6, y)], tools.Round(rad), tools.Light(tuple(col * 255), intensity=0.9 * k), dur=0.06,
                         taper=(0.3, 0.3), end_p=0.6, wobble=0.0)
                if rad < 2 and lt.get("twinkle", True):
                    p.twinkle(x, y, tuple(col * 255), 1.5, p.ends.get(prev, 0) + 0.5, period=float(p.rng.uniform(2, 5)), amp=0.6, strength=0.35 * k)
        prev = name
        p.log.append((name, "lights", len(lights)))
    return prev
