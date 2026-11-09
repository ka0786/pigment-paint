"""
pigment.spec (v6.0): one declarative scene spec (JSON or YAML) drives the whole arsenal.

    from pigment import spec
    S = spec.load("scenes/ex_lamp.json")            # dict (JSON, or YAML if pyyaml is installed)
    p, rspec, info = spec.build(S, base=".", scale=1, seed=None)
    p.render("out.mp4", rspec)                      # or previews=[3, 10]

A spec is a superset of the v2 score_json format (scenes/*.json still run unchanged). The reference is
AGENTS.md; the machine-readable contract is pigment/schema/scene.schema.json (`python -m pigment schema`).

Timing: every timed thing takes "t0" (seconds), or "after": "<passage>" (+ "gap") to start when that passage
ends, or "with": "<passage>" (+ "gap") to start when it starts. Things that last take "t1" or "dur".
Coordinates are logical pixels in a 1280x720 frame (origin top-left, y down) whatever the render scale.
Determinism: one "seed" at the top derives every seed the spec does not set itself (see derive_seed);
brush bristle textures are reset per build, so the same spec gives the same picture in any process.
"""
import json, math, os, zlib
import numpy as np
from . import tools, rules, guide, figures, score_json, characters as CH
from .canvas import Canvas
from .painter import Painter

VERSION = "6.3"
PALETTE = {   # the udbhava luminous palette (Nachiketa scores) + a few grounds
    "NIGHT": (13, 15, 34), "GOLD": (242, 198, 112), "WHITE": (246, 244, 236), "EMBER": (255, 168, 72),
    "MOON": (214, 228, 255), "VIOLET": (150, 120, 255), "SKY_TOP": (15, 17, 42), "SKY_LOW": (58, 40, 84),
    "CREAM": (240, 222, 170), "INK": (22, 14, 16), "BLACK": (0, 0, 0), "PAPER": (236, 228, 210),
    "LEAF": (90, 214, 196), "STAR": (236, 240, 255), "DAWN": (255, 190, 130),
}
TEXT_STYLES = {
    "title": dict(size=36, font="NotoSerifDevanagari.ttf", color=PALETTE["GOLD"], glow=0.45, fade=1.0, shade=0.6),
    "title_latin": dict(size=24, font="Cormorant.ttf", color=(245, 238, 222), tracking=7, glow=0.2, fade=1.0, shade=0.6),
    "caption": dict(size=16, font="Cormorant.ttf", color=(200, 210, 235), tracking=4, fade=1.0, shade=0.6),
    "subtitle": dict(size=26, font="EBGaramond-Italic.ttf", color=(238, 232, 220), per_word=0.16, fade=0.5, fade_out=0.6),
    "plain": dict(),
}
FIGURE_PRESETS = ("seated", "standing", "seated_dressed")
FIGURE_PALETTES = {"SKIN": figures.SKIN, "SKIN_LIT": figures.SKIN_LIT, "DHOTI": figures.DHOTI, "SHAWL": figures.SHAWL}
PUPPETS = ("boy", "father", "yama")
POSE_FIELDS = ("x", "y", "scale", "rot", "depth", "opacity", "sx")
JOINTS = ("dhoti", "torso", "head", "knot", "beard", "feet", "bupper", "bfore", "bhand", "fupper", "ffore", "fhand",
          "crown", "locks", "staff")


class SpecError(ValueError):
    pass


# ------------------------------------------------------------------ helpers
def load(src):
    """a path (.json / .yaml / .yml), a JSON string, or a dict -> dict"""
    if isinstance(src, dict): return src
    if isinstance(src, str) and src.lstrip().startswith("{"): return json.loads(src)
    txt = open(src, encoding="utf-8").read()
    if str(src).lower().endswith((".yaml", ".yml")):
        try: import yaml
        except ImportError: raise SpecError("YAML scene needs pyyaml (pip install pyyaml), or write it as JSON")
        return yaml.safe_load(txt)
    return json.loads(txt)


def with_imports(S, base="."):
    """v6.3: a scene's "import": ["../lib/characters.json", ...] merges each library's "characters" under the scene's own
    (the scene wins on a name clash). Library paths are relative to the scene file."""
    imps = S.get("import") if isinstance(S, dict) else None
    if not imps: return S
    chars = {}
    for f in ([imps] if isinstance(imps, str) else imps):
        path = f if os.path.isabs(f) else os.path.join(base, f)
        lib = load(path)
        chars.update(lib.get("characters", lib) if isinstance(lib, dict) else {})
    chars.update(S.get("characters") or {})
    return dict(S, characters=chars)


def scene_cues(S, base="."):
    """v6.3: a standalone scene's own cue map (narration timing or hand-set t) -> ({id: {t, end, dur}}, min duration)"""
    from . import timing as TM
    au = S.get("audio") or {}; cues = [q for q in au.get("narration", []) if isinstance(q, dict) and q.get("id")]
    o = TM.timing_opts(S.get("timing"))
    if o:
        cm, end = TM.plan_scene_cues(cues, au, base, o)
        return cm, (round(end + float(o["tail"]), 3) if cues else None)
    return TM.cue_map_fixed(cues, au, base), None


def is_v6(S):
    return "pigment" in S


def base_seed(S, override=None):
    if override is not None: return int(override)
    return int(S.get("seed", S.get("canvas", {}).get("seed", 0)))


def derive_seed(base, kind, i):
    """stable per-object seed: the same (base seed, kind, index) always gives the same number"""
    return zlib.crc32(f"{base}:{kind}:{i}".encode()) & 0x7FFFFFFF


def color(c):
    if isinstance(c, str):
        if c.startswith("#") and len(c) == 7: return tuple(int(c[k:k + 2], 16) for k in (1, 3, 5))
        if c.upper() in PALETTE: return PALETTE[c.upper()]
        raise SpecError(f"unknown colour {c!r}")
    return tuple(float(v) for v in c)


def medium(m):
    if isinstance(m, str): m = {"type": m}
    m = dict(m); cls = getattr(tools, m.pop("type")); col = color(m.pop("color", (255, 255, 255)))
    return cls(col, **m)


def brush(name, size):
    return getattr(tools, name)(size)


def keyframes(keys, default=1.0):
    """[[t, v], ...] -> f(t), smoothstep between keys, held outside"""
    if keys is None: return lambda t: default
    if isinstance(keys, (int, float)): return lambda t, v=float(keys): v
    K = sorted((float(a), float(b)) for a, b in keys)
    def f(t):
        if t <= K[0][0]: return K[0][1]
        for (a, va), (b, vb) in zip(K, K[1:]):
            if t <= b:
                u = (t - a) / max(1e-9, b - a); u = u * u * (3 - 2 * u)
                return va + (vb - va) * u
        return K[-1][1]
    return f


class Clock:
    """resolves t0 / after / with / gap against passages built so far"""
    def __init__(self, p): self.p = p

    def ref(self, name, what):
        d = self.p.ends if what == "after" else self.p.starts
        if name not in d:
            raise SpecError(f"'{what}': '{name}' is not a passage defined before this point (known: {sorted(d)})")
        return d[name]

    def t0(self, o, key="t0", default=0.0):
        if key in o and o[key] is not None: return float(o[key])
        if "after" in o: return self.ref(o["after"], "after") + float(o.get("gap", 0.0))
        if "with" in o: return self.ref(o["with"], "with") + float(o.get("gap", 0.0))
        return float(default)

    def t1(self, o, t0, default=1e9):
        if o.get("t1") is not None: return float(o["t1"])
        if o.get("dur") is not None: return t0 + float(o["dur"])
        return default


# ------------------------------------------------------------------ the build
def build(S, base=".", scale=None, seed=None, ctx=None):
    """spec dict -> (Painter, render spec dict, info dict). Nothing is rendered.
    ctx (v6.3, from a film): {"cues": {id: {t, end, dur, wav, speaker}} on this scene's clock, "min_duration": s}"""
    from . import timing as TM, acting as AC
    S = with_imports(load(S), base)
    ctx = dict(ctx or {})
    if ctx.get("cues") is None:
        ctx["cues"], md = scene_cues(S, base)
        if md is not None: ctx.setdefault("min_duration", md)
    S = TM.apply_refs(S, ctx["cues"])
    tools._rng = np.random.default_rng(99)        # v6: brush bristles identical in every build (was process-global)
    figures.Figure._n = 0
    B = base_seed(S, seed)
    c = S.get("canvas", {}); r = S.get("render", {})
    W, H = int(c.get("width", 1280)), int(c.get("height", 720))
    if scale is None: scale = int(r.get("scale", 1))
    paper = c.get("paper", (236, 228, 210))
    if paper == "auto":
        img = next(it["image"] for ps in S.get("passages", []) for it in ps.get("items", []) if it.get("type") == "photo")
        paper = tuple((guide.load_reference(os.path.join(base, img), W, H).mean((0, 1)) * 255 * 0.85).tolist())
    cseed = B if seed is not None else int(c.get("seed", B))
    cv = Canvas(W, H, paper=color(paper), seed=cseed, scale=int(scale))
    p = Painter(cv, seed=cseed); clk = Clock(p)
    info = dict(version=S.get("pigment", "legacy"), seed=B, scale=int(scale), width=W, height=H, passages=[], text=[],
                lights=[], events=[], seeds={})
    sd = lambda kind, i, o: int(o["seed"]) if o.get("seed") is not None else info["seeds"].setdefault(f"{kind}[{i}]", derive_seed(B, kind, i))
    end_t = [0.0]
    def upto(t): end_t[0] = max(end_t[0], float(t))

    chars = CH.resolve_all(S.get("characters") or {})       # v6.2: "extends" applied
    p._chars = chars
    for L in S.get("layers", []):
        p.layer(L["name"], L.get("opacity", 1.0), occlude=L.get("occlude"))
    # --- passages (strokes / figures), in order: 'after' can only look back
    last = None
    for i, ps in enumerate(S.get("passages", [])):
        kind = ps.get("kind", "strokes")
        photo = [it for it in ps.get("items", []) if it.get("type") == "photo"]
        n0 = len(p.strokes)
        if photo:
            k0 = set(p.starts)
            last = score_json._photo(p, photo[0], ps, base, W, H, last)
            sub = [k for k in p.starts if k not in k0]        # the photo passage's own name spans its layers
            p.starts[ps["name"]] = min(p.starts[k] for k in sub); p.ends[ps["name"]] = max(p.ends[k] for k in sub)
            p.groups[ps["name"]] = [st for k in sub for st in p.groups[k]]
        elif kind == "figure":
            t0 = clk.t0(ps, "start") if ("start" in ps or "after" in ps or "with" in ps) else p.ends.get(last, 0.0)
            _figure(p, ps, t0, sd("figure", i, ps), chars)
            last = ps["name"]
        else:
            kw = dict(hands=ps.get("hands", 1), travel=ps.get("travel", 900.0), pause=ps.get("pause", 0.05), layer=ps.get("layer"))
            if "start" in ps: kw["start"] = ps["start"]
            elif "with" in ps: kw["start"] = clk.ref(ps["with"], "with") + ps.get("gap", 0.0)
            else:
                ref = ps.get("after", last)
                if ref is None: kw["start"] = 0.0
                else: clk.ref(ref, "after"); kw["after"] = ref; kw["gap"] = ps.get("gap", 0.0)
            pstart = kw["start"] if "start" in kw else p.ends[kw["after"]] + kw["gap"]
            with p.passage(ps["name"], **kw):
                for j, it in enumerate(ps.get("items", [])):
                    _item(p, it, W, H, base, lambda kind, k=j, o=it: sd(kind, f"{i}.{k}", o), pstart, chars)
            last = ps["name"]
        nm = ps["name"]
        info["passages"].append(dict(name=nm, start=round(p.starts[nm], 3), end=round(p.ends[nm], 3),
                                     strokes=len(p.strokes) - n0, layer=ps.get("layer"), kind="photo" if photo else kind))
        if p.ends: upto(max(p.ends.values()))
    # --- fades and layer opacity (v2 semantics)
    for f in S.get("fades", []):
        t0 = clk.t0(f); d = (float(f["t1"]) - t0) if f.get("t1") is not None else f.get("dur", 2.0)   # v6.3: t1 too
        p.fade(t0, d, keep=f.get("keep", 0.0), passage=f.get("passage"), rect=f.get("rect"), soft=f.get("soft", 4.0),
               what=tuple(f.get("what", ("paint", "light"))), layer=f.get("layer", "*"))
        upto(t0 + d); info["events"].append(dict(kind="fade", t0=t0, t1=t0 + d))
    for o in S.get("opacity", []):
        t0 = clk.t0(o); d = (float(o["t1"]) - t0) if o.get("t1") is not None else o.get("dur", 2.0)
        p.opacity(o["layer"], t0, d, o.get("to", 0.0)); upto(t0 + d)
        info["events"].append(dict(kind="opacity", layer=o["layer"], t0=t0, t1=t0 + d))
    for L in S.get("layers", []):                 # moving sheets
        for m in L.get("move", []):
            t0 = clk.t0(m); d = (float(m["t1"]) - t0) if m.get("t1") is not None else m.get("dur", 2.0)
            p.move(L["name"], t0, d, dx=m.get("dx"), dy=m.get("dy"), scale=m.get("scale"), rot=m.get("rot"), pivot=L.get("pivot"))
            upto(t0 + d)
        if L.get("sway"):
            sw = L["sway"]
            p.sway(L["name"], amp=tuple(sw.get("amp", (0.0, 4.0))), period=sw.get("period", 5.0), rot=sw.get("rot", 0.0),
                   phase=sw.get("phase", 0.0), t0=clk.t0(sw))
            if L.get("pivot"): p.motion[L["name"]]["pivot"] = tuple(L["pivot"])
    # --- v6.3: layer gestures (a creature's sheet bows / nods / raises) and speakers (sheets that move with a voice)
    for L in S.get("layers", []):
        for g in AC.layer_moves(L.get("gestures", [])):
            p.move(L["name"], g["t0"], g["dur"], dy=g["dy"], rot=g["rot"], pivot=L.get("pivot"))
            if g["back"]: p.move(L["name"], g["t1"], g["back_dur"], dy=0.0, rot=0.0)
            upto(g["t1"] + g["back_dur"])
    speech = AC.Speech([dict(speaker=c["speaker"], t=c["t"], wav=c["wav"]) for c in (ctx.get("cues") or {}).values()
                        if c.get("speaker") and c.get("wav") and os.path.exists(c["wav"])], fps=r.get("fps", 24))
    p._speech = speech
    for L in S.get("layers", []):
        if L["name"] in speech:
            p.move(L["name"], 0, None, pivot=L.get("pivot"))
            amp = float(L.get("speak", 0.035))
            p.motion[L["name"]]["extra"] = (lambda t, nm=L["name"], a=amp: (0.0, 1.5 * a * 40 * speech(nm, t) * 0.1, a * speech(nm, t)))
    # --- light, water, air
    for i, Lt in enumerate(S.get("lights", [])):
        t0 = clk.t0(Lt); t1 = clk.t1(Lt, t0)
        p.light(Lt["x"], Lt["y"], color(Lt.get("color", "EMBER")), intensity=Lt.get("intensity", 1.0), radius=Lt.get("radius", 160.0),
                t0=t0, t1=t1, fade=Lt.get("fade", 1.0), flicker=Lt.get("flicker", 0.0), casters=Lt.get("casters"),
                ground=Lt.get("ground"), shadow=Lt.get("shadow", 0.75), rake=Lt.get("rake", 0.6), pool=Lt.get("pool", 0.05),
                seed=sd("light", i, Lt))
        if t1 < 1e8: upto(t1 + Lt.get("fade", 1.0))
        info["lights"].append(dict(x=Lt["x"], y=Lt["y"], t0=t0, t1=None if t1 >= 1e8 else t1))
    for P in S.get("pools", []):
        p.pool(P.get("cx", 0), P.get("cy", 0), P.get("rx", 1), P.get("ry", 1), axis=P.get("axis"), strength=P.get("strength", 0.6),
               tint=color(P.get("tint", (150, 160, 210))), ripple=P.get("ripple", 1.6), t0=clk.t0(P), fade=P.get("fade", 2.0), rect=P.get("rect"))
    for i, R in enumerate(S.get("ripples", [])):      # v6.3: rings spreading on water
        t0 = clk.t0(R); t1 = clk.t1(R, t0)
        p.ripple(R["x"], R["y"], t0=t0, t1=t1, every=R.get("every", 1.4), r=R.get("r", 40.0), squash=R.get("squash", 0.26),
                 color=color(R.get("color", (220, 230, 255))), strength=R.get("strength", 0.5), life=R.get("life", 2.6), width=R.get("width", 1.0),
                 n=R.get("n", 1), spread=R.get("spread", 0.0), seed=sd("ripple", i, R))
    for i, A in enumerate(S.get("air", [])):
        t0 = clk.t0(A); t1 = clk.t1(A, t0)
        p.air(A.get("n", 40), color(A.get("color", (255, 214, 160))), t0=t0, t1=t1, region=A.get("region"), vel=tuple(A.get("vel", (0, -6))),
              spread=A.get("spread", 8.0), size=A.get("size", 1.0), strength=A.get("strength", 0.6), seed=sd("air", i, A),
              style=A.get("style", "motes"), length=A.get("length", 18.0), fade=A.get("fade", 2.0))
    for i, T in enumerate(S.get("twinkles", [])):
        t0 = clk.t0(T); t1 = clk.t1(T, t0, None)
        p.twinkle(T["x"], T["y"], color(T.get("color", (210, 220, 255))), T.get("radius", 2), t0, T.get("period", 3.0),
                  T.get("amp", 0.5), T.get("strength", 1.0), t1=t1, fade=T.get("fade", 0.6))
    for i, F in enumerate(S.get("flocks", [])):
        t0 = clk.t0(F); d = F.get("dur", 8.0)
        p.flock(F["path"], t0, d, n=F.get("n", 5), size=F.get("size", 9.0), color=color(F.get("color", (255, 214, 150))),
                style=F.get("style", "light"), strength=F.get("strength", 1.2), flap=F.get("flap", 0.55), spread=F.get("spread", 26.0),
                lag=F.get("lag", 0.35), glide=F.get("glide", 0.3), seed=sd("flock", i, F), fade=F.get("fade", 1.0))
        upto(t0 + d + F.get("lag", 0.35) * F.get("n", 5))
    for i, Wk in enumerate(S.get("walkers", [])):
        t0 = clk.t0(Wk); d = Wk.get("dur", 6.0); _walker(p, Wk, t0, d, sd("walker", i, Wk), chars); upto(t0 + d + Wk.get("hold", 0.0))
        info["events"].append(dict(kind="walker", t0=t0, t1=t0 + d))
    # --- type
    texts = [dict(t, style=t.get("style", "plain")) for t in S.get("text", [])]
    texts += [dict(t, style="subtitle") for t in S.get("subtitles", [])]
    au = S.get("audio") or {}
    if au.get("subtitles"):                       # narration cues double as subtitles
        # v6.3: under narration timing a cue has no hand-set "t": take its planned start / end from the cue map
        plan = ctx.get("cues") or {}
        cues = []
        for q in au.get("narration", []):
            if not q.get("text"): continue
            pq = plan.get(q.get("id")) if q.get("id") is not None else None
            if pq is not None:
                cues.append(dict(text=q["text"], t=float(pq["t"]), end=float(pq["end"]), t1=q.get("t1")))
            elif isinstance(q.get("t"), (int, float)):
                cues.append(dict(text=q["text"], t=float(q["t"]), end=float(q["t"]) + q["dur"] if q.get("dur") else None, t1=q.get("t1")))
        cues.sort(key=lambda q: q["t"])
        for k, q in enumerate(cues):
            t1 = q["t1"] if isinstance(q.get("t1"), (int, float)) else (q["end"] if q.get("end") else (cues[k + 1]["t"] - 0.3 if k + 1 < len(cues) else q["t"] + 4))
            if k + 1 < len(cues): t1 = min(t1, cues[k + 1]["t"] - 0.1)   # one subtitle at a time
            texts.append(dict(text=q["text"], t0=q["t"], t1=max(q["t"] + 0.5, t1), style="subtitle"))
    for T in texts:
        st = dict(TEXT_STYLES.get(T["style"], {}))
        st.update({k: v for k, v in T.items() if k not in ("text", "style", "after", "with", "gap", "dur", "t0", "t1")})
        t0 = clk.t0(T); t1 = clk.t1(T, t0, t0 + 3.0)
        x = st.pop("x", W / 2); y = st.pop("y", H - 38 if T["style"] == "subtitle" else H / 2)
        if "color" in st: st["color"] = color(st["color"])
        p.text(T["text"], x, y, t0, t1, **st)
        upto(t1 + st.get("fade_out", 0.7))
        info["text"].append(dict(text=T["text"], style=T["style"], t0=round(t0, 3), t1=round(t1, 3), x=x, y=y))
    # --- shadow-puppet stage
    if S.get("stage"):
        upto(_stage(p, S["stage"], W, H, cv.s, sd, info, chars))
    # --- render spec
    spec = {"fps": r.get("fps", 24), "light": tuple(r.get("light", (-2.4, -1.2))), "elev": r.get("elev", 0.55)}
    for k in ("glow_cap", "grain", "white", "encode", "out_size"):
        if k in r: spec[k] = r[k]
    if "bloom" in r: spec["bloom"] = tuple(r["bloom"])
    if r.get("camera"): spec["camera"] = tuple(tuple(v) for v in r["camera"])
    spec["duration"] = float(r["duration"]) if r.get("duration") else end_t[0] + r.get("tail", 3.0)
    if ctx.get("min_duration") is not None:     # v6.3 narration timing: the voiced lines set the length (the paint may run longer)
        spec["duration"] = float(ctx["min_duration"])
        if end_t[0] > spec["duration"] + 0.3: info["overrun"] = round(end_t[0] - spec["duration"], 2)
    info["cues"] = ctx.get("cues") or {}
    info["duration"] = spec["duration"]; info["fps"] = spec["fps"]; info["frames"] = int(spec["duration"] * spec["fps"])
    info["audio"] = au or None
    return p, spec, info


# ------------------------------------------------------------------ passage items
STROKE_KEYS = ("taper", "end_p", "load", "dry", "drybrush", "wobble", "speed", "dur", "size", "spacing", "at")


def _xy(pts, it, W, H):
    a = np.asarray(pts, float)
    return a * [W, H] if it.get("frac") else a


def _skw(it):
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in it.items() if k in STROKE_KEYS}
    if it.get("radii") is not None: kw["radii"] = np.asarray(it["radii"], float)
    if it.get("layer"): kw["layer"] = it["layer"]
    return kw


def _repeat(it):
    """v6.2: an item with "repeat": {"n", "about": [cx, cy], "angle": 360, "dx", "dy", "scale"} -> n copies
    (rotated about a point, and/or stepped, and/or scaled): spokes, petals, rays, rows of trees"""
    rp = it["repeat"]; n = int(rp.get("n", 2)); out = []
    ang = math.radians(float(rp.get("angle", 360.0))); full = abs(abs(ang) - 2 * math.pi) < 1e-6
    cx, cy = rp.get("about", (0.0, 0.0))
    for k in range(n):
        a = ang * k / (n if full else max(1, n - 1)) if rp.get("about") is not None else 0.0
        sc = float(rp.get("scale", 1.0)) ** k; dx, dy = float(rp.get("dx", 0.0)) * k, float(rp.get("dy", 0.0)) * k
        c, s_ = math.cos(a), math.sin(a)
        def T(x, y):
            x, y = cx + (x - cx) * sc, cy + (y - cy) * sc
            return [cx + (x - cx) * c - (y - cy) * s_ + dx, cy + (x - cx) * s_ + (y - cy) * c + dy]
        q = {kk: v for kk, v in it.items() if kk != "repeat"}
        if "path" in q: q["path"] = [T(*pt) for pt in q["path"]]
        if "center" in q:
            q["center"] = T(*q["center"]); q["r"] = q["r"] * sc
            if q.get("ry") is not None: q["ry"] = q["ry"] * sc
            if rp.get("about") is not None:
                q["from_deg"] = q.get("from_deg", 0) + math.degrees(a); q["to_deg"] = q.get("to_deg", 360) + math.degrees(a)
        if "x" in q and "y" in q: q["x"], q["y"] = T(q["x"], q["y"])
        if "base" in q: q["base"] = T(*q["base"])
        out.append(q)
    return out


def _item(p, it, W, H, base, sd, pstart=0.0, chars=None):
    if it.get("repeat"):
        for k, q in enumerate(_repeat(it)): _item(p, q, W, H, base, lambda kind, k=k: sd(f"{kind}~{k}"), pstart, chars)
        return
    t = it["type"]
    if t == "wash" and it.get("smooth"):        # v6.2: the smooth sweep (no overlapping rows, no blotches)
        it = dict(it, type="gradient"); t = "gradient"
    if t == "gradient":
        p.fill(it["rect"], [color(c) for c in it["colors"]], dur=it.get("dur", 2.5), curve=it.get("curve", 1.0),
               opacity=it.get("opacity", 1.0), edge=it.get("edge", 60.0), streak=it.get("streak", 0.35),
               direction=it.get("direction", "down"), variation=it.get("variation", 0.0), seed=sd("gradient"), layer=it.get("layer"))
        return
    if t == "water":                             # v6.3: a body of water: an even gradient, then shimmer lines (denser to the horizon)
        x0, y0, x1, y1 = it["rect"]; cols = [color(c) for c in it.get("colors", [[24, 30, 70], [8, 10, 26]])]
        p.fill(it["rect"], cols, dur=it.get("dur", 2.0), curve=it.get("curve", 1.0), edge=it.get("edge", 30.0), streak=0.15,
               direction="down", seed=sd("water"), layer=it.get("layer"))
        g = np.random.default_rng(sd("water_lines")); lc = color(it.get("line_color", [190, 205, 255]))
        T0 = float(it.get("at", pstart)); D = float(it.get("dur", 2.0)); nl = int(it.get("lines", 26))
        for k in range(nl):
            u = g.uniform(0, 1) ** 1.7; y = y0 + 4 + (y1 - y0 - 6) * u; L = (18 + 110 * u) * g.uniform(0.6, 1.2); x = g.uniform(x0, x1 - L)
            p.stroke([(x, y), (x + L * 0.5, y + g.uniform(-0.6, 0.6)), (x + L, y)], tools.Rigger(0.5 + 0.6 * u),
                     tools.Luminous(lc, glow=it.get("glow", 0.06), opacity=it.get("opacity", 0.55) * (0.5 + 0.5 * g.uniform())),
                     speed=it.get("speed", 900), taper=(0.4, 0.4), end_p=0.1, wobble=0.2, at=T0 + D * (0.3 + 0.9 * k / max(1, nl)),
                     **({"layer": it["layer"]} if it.get("layer") else {}))   # shimmer laid in over the sweep, whatever the hands
        return
    if t == "glow":                              # v6.3: a smooth radial light (no banded rings)
        st = p.glow(it["center"], it.get("r", 60), color(it.get("color", "DAWN")), intensity=it.get("intensity", 0.5), ry=it.get("ry"),
                    profile=it.get("profile", "soft"), width=it.get("width"), hole=it.get("hole", 0.0), dur=it.get("dur", 1.5),
                    layer=it.get("layer"), reach=it.get("reach", 2.6))
        if it.get("at") is not None: st.fixed = float(it["at"]); st.t0 = float(it["at"])
        return
    if t == "creature":                          # v6.2: a luminous line creature (preset or scene character)
        d = CH.creature_def(it["preset"], chars)
        sc = it.get("scale", 1.0)
        main = tools.Luminous(color(it.get("color", "GOLD")), glow=it.get("glow", 0.06))
        acc = tools.Luminous(color(it.get("accent", it.get("color", "GOLD"))), glow=it.get("accent_glow", 0.22))
        lw = it.get("size", 1.0) * max(0.6, min(1.6, sc ** 0.5))
        kw = {"layer": it["layer"]} if it.get("layer") else {}
        if it.get("at") is not None: kw["at"] = it["at"]
        for pts, ac, sz in CH.creature_paths(d, it["x"], it["y"], sc, it.get("facing", 1), it.get("pose"), it.get("variant")):
            p.stroke(pts, tools.Rigger(lw * sz), acc if ac else main, speed=it.get("speed", 260), taper=(0.06, 0.12), end_p=0.5,
                     wobble=it.get("wobble", 0.15), **kw)
        return
    if t == "stroke":
        pts = _xy(it["path"], it, W, H)
        if it.get("smooth"): pts = rules.catmull(pts, it["smooth"], closed=it.get("closed", False))
        p.stroke(pts, brush(it.get("brush", "Round"), it.get("size", 2)), medium(it["medium"]), **_skw(it))
    elif t == "circle":
        cx, cy = it["center"]; a0, a1 = math.radians(it.get("from_deg", 0)), math.radians(it.get("to_deg", 360))
        n = int(it.get("n", 48)); ry = it.get("ry", it["r"])
        pts = np.c_[cx + it["r"] * np.cos(np.linspace(a0, a1, n)), cy + ry * np.sin(np.linspace(a0, a1, n))]
        p.stroke(pts, brush(it.get("brush", "Rigger"), it.get("size", 1.2)), medium(it["medium"]),
                 **{"taper": (0.0, 0.0), "end_p": 1.0, **_skw(it)})
    elif t == "handwriting":
        x, y = (it["x"] * W, it["y"] * H) if it.get("frac") else (it["x"], it["y"])
        br = brush(it.get("brush", "Rigger"), it.get("size", 1.2))
        for s in rules.handwriting(it["text"], x, y, it.get("height", 40), font=it.get("font", "scripts"),
                                   rng=p.rng, jitter=it.get("jitter", 0.1), slant=it.get("slant", 0.1)):
            p.stroke(s, br, medium(it["medium"]), **{"taper": (0.08, 0.25), "end_p": 0.35, "wobble": 0.1, **_skw(it)})
    elif t == "twinkle":
        p.twinkle(it["x"], it["y"], color(it.get("color", (210, 220, 255))), it.get("radius", 2), it.get("t0", 0),
                  it.get("period", 3), it.get("amp", 0.7), it.get("strength", 0.3))
    elif t == "wash":            # a graded ground (sky, earth): rows of broad soft strokes, top colour -> bottom colour
        g = np.random.default_rng(sd("wash"))
        x0, y0, x1, y1 = it["rect"]; c0 = np.array(color(it["colors"][0]), float); c1 = np.array(color(it["colors"][-1]), float)
        step = it.get("step", 30); sz = it.get("size", 44); op = it.get("opacity", 0.85); sp = it.get("speed", 3600)
        for y in np.arange(y0, y1 + step * 0.5, step):
            k = min(1.0, max(0.0, (y - y0) / max(1, y1 - y0))) ** it.get("curve", 1.0)
            col = tuple(int(v) for v in c0 + (c1 - c0) * k)
            span = x1 - x0; segs = max(1, int(math.ceil(span / 700)))
            for s in range(segs):
                xa = x0 - 60 + s * span / segs; xb = x0 + (s + 1) * span / segs + 60
                p.stroke([(xa, y), (xb, y + g.uniform(-4, 4))], brush(it.get("brush", "Mop"), sz),
                         tools.Gouache(col, opacity=op, body=0.0), speed=sp, taper=(0.02, 0.02), end_p=1, wobble=it.get("wobble", 1.0))
    elif t == "stars":           # a scatter of luminous dots, some of them breathing
        g = np.random.default_rng(sd("stars"))
        x0, y0, x1, y1 = it.get("region", (0, 0, W, H * 0.6)); col = color(it.get("color", "STAR"))
        r0, r1 = it.get("size", (0.6, 1.6)); every = it.get("twinkle_every", 5); tw0 = it.get("twinkle_t0", 0.0)
        for k in range(int(it.get("n", 60))):
            x, y = g.uniform(x0, x1), g.uniform(y0, y1); rr = g.uniform(r0, r1)
            p.stroke([(x, y), (x + 0.3, y)], tools.Round(rr), tools.Luminous(col, glow=it.get("glow", 0.12) if rr > 1 else 0.04), dur=0.02)
            if every and k % every == 0:
                p.twinkle(x, y, col, 2 + rr, tw0, period=float(g.uniform(2, 5)), amp=0.8, strength=it.get("twinkle_strength", 0.3))
    elif t == "glyphs" and it.get("style", "smooth") == "smooth":   # v6.2: chained, arc-length-smoothed, true width, no beads
        from .calligraphy import glyph_strokes_smooth
        med = medium(it.get("medium", {"type": "Luminous", "color": "GOLD", "glow": 0.07}))
        wt = 1.3 * it.get("weight", 1.0)            # the skeleton's distance is a little under the letter's half-width
        for pa, rr, (f0, f1) in glyph_strokes_smooth(it["text"], it.get("font", "NotoSerifDevanagari.ttf"), it.get("size", 96), it["x"], it["y"],
                                                     min_len=it.get("min_len", 3), anchor=it.get("anchor", "mm"), smooth=it.get("smoothing", 1.0)):
            if len(pa) < 2 or np.ptp(pa, 0).max() < 1.5: continue
            p.stroke(pa, tools.Rigger(float(rr.max() * wt)), med, radii=rr * wt, speed=it.get("speed", 300),
                     taper=(0.0, 0.1 if f1 else 0.0), end_p=0.7 if f1 else 1.0, wobble=0.0)
    elif t == "glyphs":          # calligraphy: a word in a font, written by brush in stroke order (Devanagari headline last)
        from .calligraphy import glyph_strokes
        strokes = glyph_strokes(it["text"], it.get("font", "NotoSerifDevanagari.ttf"), it.get("size", 96), it["x"], it["y"],
                                min_len=it.get("min_len", 3), anchor=it.get("anchor", "mm"))
        chained = []                                     # join fragments the skeleton tracer broke (no beads)
        for path, rr in strokes:
            pa = np.asarray(path, float)
            if chained:
                q, rq = chained[-1]
                if np.hypot(*(pa[0] - q[-1])) < 5: chained[-1] = (np.vstack([q, pa]), max(rr, rq)); continue
                if np.hypot(*(pa[-1] - q[-1])) < 5: chained[-1] = (np.vstack([q, pa[::-1]]), max(rr, rq)); continue
            chained.append((pa, rr))
        med = it.get("medium", {"type": "Luminous", "color": "GOLD", "glow": 0.14})
        for pa, rr in chained:
            if not (len(pa) >= 4 or np.ptp(pa, 0).max() > 4): continue
            if len(pa) >= 7:
                kk = np.ones(5) / 5
                sm = np.c_[np.convolve(np.pad(pa[:, 0], 2, mode="edge"), kk, "valid"), np.convolve(np.pad(pa[:, 1], 2, mode="edge"), kk, "valid")]
                sm[0], sm[-1] = pa[0], pa[-1]; pa = sm
            p.stroke(pa, tools.Rigger(max(1.0, rr * it.get("weight", 1.3))), medium(med), speed=it.get("speed", 300),
                     taper=(0.0, 0.0), end_p=1.0, wobble=0.0)
    elif t == "tree":            # a luminous line tree grown by space colonisation; its strokes carry their own times
        from .trees import LineTree
        tr = LineTree(base=tuple(it.get("base", (640, 640))), crown=tuple(it.get("crown", (640, 300, 440, 230))), seed=sd("tree"),
                      n_att=it.get("n_att", 900), perch=it.get("perch"), roots=it.get("roots", 6))
        T0 = float(it.get("t0", pstart))
        tr.paint(LineTree.painter_put(p), T0, speed=it.get("speed", 80.0), gold=color(it.get("color", "GOLD")),
                 leaf=color(it.get("leaf", "LEAF")), blossom=color(it.get("blossom", (225, 245, 255))), n_leaves=it.get("n_leaves", 700),
                 back_leaves=it.get("back_leaves", 260), blossoms=it.get("blossoms", 46), width=it.get("width", 3.4), glow=it.get("glow", 0.05),
                 twinkle=p.twinkle if it.get("twinkle", True) else None, seed=sd("tree_paint"))
    elif t == "photo":
        raise SpecError("a 'photo' item must be alone in its passage")
    else:
        raise SpecError(f"unknown item type {t!r}")


def _figure(p, ps, t0, seed, chars=None):
    pre = ps.get("preset", "seated"); x, gy = ps["x"], ps["ground"]; s = ps.get("scale", 1.0); f = ps.get("facing", 1)
    light = tuple(ps.get("light", (1.0, 0.15))); layer = ps.get("layer"); speed = ps.get("speed", 700); hands = ps.get("hands", 18)
    cdef = (chars or {}).get(pre)
    pal = ps.get("palette", (cdef or {}).get("palette", "SKIN"))
    pal = {k: color(v) for k, v in (FIGURE_PALETTES[pal] if isinstance(pal, str) else pal).items()}
    n0 = len(p.strokes)
    if cdef is not None and (any(q.get("palette") for q in cdef["parts"]) or cdef.get("lines")):
        # v6.3: parts with their own palettes are modelled region by region, then the drawn lines (folds, hems) go on top
        groups, lines = CH.figure_groups(cdef, x, gy, s, f, ps.get("pose"))
        end = t0; t = t0
        for k, (gp, fig) in enumerate(groups):
            if gp == "SKIN": gp = "SKIN_LIT"        # v6.3: a skin region beside lit cloth is modelled skin, not a silhouette
            gpal = pal if gp is None else {kk: color(v) for kk, v in (FIGURE_PALETTES[gp] if isinstance(gp, str) else gp).items()}
            e = fig.paint(p, t, light=light, palette=gpal, layer=layer, hands=hands, seed=seed + k, speed=speed,
                          line=ps.get("line", True), rim=ps.get("rim", True), line_glow=cdef.get("line_glow", 0.05))
            end = max(end, e); t = max(t + 0.3, e - 0.5)
        if lines:
            nm = ps["name"] + "_lines"
            with p.passage(nm, start=end - 0.3, hands=min(4, len(lines)), layer=layer):
                for pts, ln in lines:
                    lc = color(ln.get("color", pal.get("line", (246, 236, 214)) if isinstance(pal, dict) else (246, 236, 214)))
                    p.stroke(pts, tools.Rigger(float(ln.get("width", 0.8)) * max(0.6, s)), tools.Luminous(lc, glow=ln.get("glow", 0.05), opacity=ln.get("opacity", 0.7)),
                             speed=ln.get("speed", 160), taper=tuple(ln.get("taper", (0.25, 0.4))), end_p=0.3, wobble=0.05)
            end = p.ends[nm]
    elif cdef is not None:                       # v6.2: a figure the scene defines from parts
        fig = CH.build_figure(cdef, x, gy, s, f, ps.get("pose"))
        end = fig.paint(p, t0, light=light, palette=pal, layer=layer, hands=hands, seed=seed, speed=speed,
                        line=ps.get("line", True), rim=ps.get("rim", True))
    elif pre == "seated_dressed":
        end = figures.paint_dressed(p, figures.seated_dressed(x, gy, s, f), t0, light=light, layer=layer, speed=speed, hands=hands, seed=seed)
    else:
        fig = figures.seated(x, gy, s, f) if pre == "seated" else figures.standing(x, gy, s, f, step=ps.get("step", 0.0), arm=ps.get("arm", 0.0),
                                                                                 knee=tuple(ps.get("knee", (0.0, 0.0))))
        end = fig.paint(p, t0, light=light, palette=pal, layer=layer, hands=hands, seed=seed, speed=speed,
                        line=ps.get("line", True), rim=ps.get("rim", True))
    nm = ps["name"]
    p.starts[nm] = t0; p.ends[nm] = end; p.groups[nm] = p.strokes[n0:]


def _walker(p, Wk, t0, dur, seed, chars=None):
    bw, bh = Wk.get("box", (110, 200)); s = Wk.get("scale", 0.7)
    cdef = (chars or {}).get(Wk.get("character")) if Wk.get("character") else None
    pal = Wk.get("palette", (cdef or {}).get("palette", "SKIN"))
    pal = {k: color(v) for k, v in (FIGURE_PALETTES[pal] if isinstance(pal, str) else pal).items()}
    if cdef is not None:                         # v6.2: a scene-defined figure walks; its "walk" table bends the parts
        make = lambda st, ar, f, kn=(0, 0): CH.build_figure(cdef, bw / 2, bh - 6, s, f, CH.walk_pose(cdef, st))
    else:
        make = lambda st, ar, f, kn=(0, 0): figures.standing(bw / 2, bh - 6, s, facing=f, step=st, arm=ar, knee=kn)
    p.walker(make, Wk["path"], t0, dur, poses=Wk.get("poses", 12), cycle=Wk.get("cycle", 1.15), light=tuple(Wk.get("light", (1.0, 0.15))),
             palette=pal, box=(bw, bh), fade=Wk.get("fade", 0.7), bob=Wk.get("bob", 1.4), seed=seed, opacity=Wk.get("opacity", 1.0),
             hold=Wk.get("hold", 0.0))


# ------------------------------------------------------------------ the shadow-puppet stage
def pose_fn(keys, breathe=0.0, ph=0.0):
    """keyframed puppet pose. keys: [{"t": s, "x":.., "y":.., "flip": bool, "<joint>": radians, ...}, ...].
    Numbers ease (smoothstep) from key to key and carry forward; a flip change between two keys is a turn:
    the hide squashes on its rod (sx -> 0) and flips at the midpoint."""
    K = sorted(keys, key=lambda k: k["t"]); full = []; cur = {}
    for k in K:
        cur = {**cur, **{a: b for a, b in k.items() if a not in ("t", "ease")}}; full.append((float(k["t"]), dict(cur), k.get("ease", "smooth")))
    def f(t):
        if t <= full[0][0]: out = dict(full[0][1])
        elif t >= full[-1][0]: out = dict(full[-1][1])
        else:
            for (a, A, _), (b, Bk, ez) in zip(full, full[1:]):
                if t <= b: break
            u = (t - a) / max(1e-9, b - a)
            u = 0.0 if ez == "hold" else (u * u * (3 - 2 * u) if ez == "smooth" else u)
            out = {}
            for k in set(A) | set(Bk):
                if k == "flip": continue
                va, vb = A.get(k, Bk.get(k)), Bk.get(k, A.get(k))
                out[k] = va + (vb - va) * u if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else (vb if u >= 0.5 else va)
            fa, fb = bool(A.get("flip", False)), bool(Bk.get("flip", False))
            out["flip"] = fb if u >= 0.5 else fa
            if fa != fb: out["sx"] = float(out.get("sx", 1.0)) * max(0.05, abs(1 - 2 * u))     # the turn on the rod
        if breathe: out["rot"] = out.get("rot", 0.0) + breathe * math.sin(t * 1.7 + ph)
        return out
    return f


def _walk_keys(keys, walks):
    """v6.2: compile puppet walks into keys: x moves linearly from where the puppet is at t0 to 'to' at t1"""
    K = sorted((dict(k) for k in keys), key=lambda k: k["t"])
    for w in sorted(walks, key=lambda w: w["t0"]):
        if w.get("to") is None: continue
        t0, t1 = float(w["t0"]), float(w["t1"]); x0 = pose_fn(K)(t0)["x"]; to = float(w["to"])
        for k in K:
            if t0 < k["t"] < t1: k["x"] = x0 + (to - x0) * (k["t"] - t0) / (t1 - t0); k["ease"] = "linear"
        K = [k for k in K if k["t"] != t0 or set(k) - {"t", "ease"}]
        K.append({"t": t0, "x": x0, "ease": "linear"}); K.append({"t": t1, "x": to})
        K.sort(key=lambda k: k["t"])
        for k in K:                                  # later keys that do not place the puppet keep it where it arrived
            if k["t"] > t1:
                if "x" in k: break
                k["x"] = to
    return K


def _stage(p, St, W, H, scale, sd, info, chars=None):
    from .shadow import Stage
    from . import puppets as PP
    stage = Stage(W, H, scale=scale, rect=tuple(St["rect"]) if St.get("rect") else None, lamp=tuple(St.get("lamp", (640, 300))),
                  lamp_col=color(St.get("lamp_color", (255, 196, 120))), spread=St.get("spread", 900), ambient=St.get("ambient", 0.10),
                  floor=St.get("floor"), seed=sd("stage", 0, St), vignette=St.get("vignette", 0.75), mask=St.get("mask"),
                  flicker=St.get("flicker", 0.035))
    stage.light_curve = keyframes(St.get("light"), 1.0)
    last = 0.0
    from . import acting as AC
    speech = getattr(p, "_speech", None)
    for i, P in enumerate(St.get("puppets", [])):
        if P.get("gestures"):                        # v6.3: named gestures compiled into keys (and walks)
            k2, w2 = AC.expand_puppet(P, pose_fn); P = dict(P, keys=k2, walk=w2)
            last = max(last, max(float(g["t"]) + float(g.get("dur", AC.DEFAULT_DUR.get(g["g"], 1.6))) for g in P["gestures"]))
        keys = _walk_keys(P["keys"], P["walk"]) if P.get("walk") else P["keys"]
        pf = pose_fn(keys, P.get("breathe", 0.012), ph=float(i))
        if P.get("walk"): pf = CH.walk_overlay(P["walk"], pf)
        who = P.get("name", P["type"])
        if speech is not None and who in speech:   # v6.3: the puppet speaks its lines (jaw flap, else a head nod)
            has_jaw = bool(chars and P["type"] in chars and "jaw" in CH.puppet_parts(chars[P["type"]]))
            pf = AC.speaking_pose(pf, speech, who, has_jaw)
        if chars and P["type"] in chars:             # v6.2: a puppet the scene defines
            pup = CH.build_puppet(chars[P["type"]], pf, z=P.get("z", i), color=color, name=P["type"])
        else:
            pup = getattr(PP, P["type"])(pf, z=P.get("z", i))
        if P.get("walk"): last = max(last, max(float(w["t1"]) for w in P["walk"]))
        last = max(last, max(k["t"] for k in P["keys"]))
        mk = P.get("made")
        if mk:
            stg = mk.get("stagger", 0.42)
            if mk.get("dur") is not None:            # v6.2: the whole making in a set time, whatever the part count
                stg = max(0.02, (float(mk["dur"]) - 4.1) / max(1, len(pup.order) - 1))
            e = pup.made(mk.get("t0", 1.0), stagger=stg); last = max(last, e)
            info["events"].append(dict(kind="puppet_made", puppet=P["type"], t0=mk.get("t0", 1.0), t1=round(e, 3)))
        elif P.get("holes_light_at") is not None:          # no making on screen; only the perforations catch fire
            th = float(P["holes_light_at"])
            for j, n in enumerate(pup.order): pup.reveal[n] = (-9, 0.1, -9, 0.1, -9, 0.1, th + 0.06 * j, 1.4)
            last = max(last, th + 1.4)
        stage.add(pup)
    if St.get("light"): last = max(last, max(float(a) for a, _ in St["light"]))
    op = keyframes(St.get("opacity"), 1.0)
    if St.get("mode", "full") == "window":
        un = St.get("unroll")
        stage.window(p, op, spill=St.get("spill", 0.55), unroll=keyframes(un, 1.0) if un else None)
    else:
        stage.full_frame(p, opacity=op)
    info["events"].append(dict(kind="stage", mode=St.get("mode", "full"), puppets=[q["type"] for q in St.get("puppets", [])]))
    return last
