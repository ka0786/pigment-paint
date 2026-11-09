"""
pigment.catalog (v6.0): a machine-readable list of everything a scene can use, introspected from the code
(brush classes, medium classes and their parameters, figure presets and their signatures, puppets and their
joints, fonts on disk, Hershey fonts, palette, text styles, item types and every spec object's fields).
    python -m pigment catalog [--json]
"""
import inspect
from . import tools, figures, spec as SP, validate as V


def _doc(o):
    d = inspect.getdoc(o) or ""
    return d.split("\n")[0]


def _sig(fn, skip=("self",)):
    out = {}
    for n, p in inspect.signature(fn).parameters.items():
        if n in skip or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL): continue
        d = p.default
        out[n] = None if d is inspect._empty else (list(d) if isinstance(d, tuple) else d)
    return out


def _brush(n):
    c = getattr(tools, n)
    return dict(doc=_doc(c) if c.__doc__ else "", ribbon=c.ribbon, streak=c.streak, soft=c.soft,
                note="continuous ribbon" if c.ribbon else "dab texture (no ribbon)")


_MED_NOTES = {"Luminous": "the udbhava line: opaque core + glow (dark paper)", "Light": "pure emitted light (halos, flames)",
              "Gouache": "opaque matte (grounds, washes, figures)", "Oil": "opaque glossy impasto, wet mixing",
              "Watercolor": "transparent, wet: blooms, granulates (slower)", "Ink": "transparent, crisp",
              "Charcoal": "transparent, catches paper peaks", "Chalk": "opaque pale pastel on paper peaks", "GoldLeaf": "metal that glints"}


def _puppet(n):
    from . import puppets as PP
    pup = getattr(PP, n)(lambda t: dict(x=0, y=0))
    return dict(parts=list(pup.order), z_default=pup.z, rods=[r[0] for r in pup.rods], doc=_doc(getattr(PP, n)))


def _creatures():
    from . import characters as CH
    return {n: dict(doc=d["doc"], poses=sorted(d.get("poses", {})), variants=d.get("variants") or [], groups=sorted(d.get("groups", {})),
                    strokes=len(d["strokes"])) for n, d in CH.CREATURES.items()}


def scene_characters(S):
    """v6.2: the characters a scene defines (after 'extends'), with the parts a pose can key"""
    from . import characters as CH
    out = {}
    for n, d in CH.resolve_all((S or {}).get("characters") or {}).items():
        k = d.get("kind")
        if k == "puppet": out[n] = dict(kind=k, base=d.get("base"), parts=[x for x in CH.puppet_parts(d) if x], doc=d.get("doc", ""))
        elif k == "figure": out[n] = dict(kind=k, parts=[x.get("name") for x in d.get("parts", []) if x.get("name")], walk=sorted(d.get("walk") or {}), doc=d.get("doc", ""))
        else:
            dd = CH.creature_def(n, {n: d})
            out[n] = dict(kind=k, base=d.get("base"), poses=sorted(dd.get("poses", {})), variants=dd.get("variants") or [], doc=d.get("doc", ""))
    return out


def catalog(scene=None):
    from .painter import Painter
    from . import score as SC, film as FM, acting as AC, timing as TM, captions as CP, draft as DR
    extra = {"scene_characters": scene_characters(scene)} if scene else {}
    return {**extra,
        "creatures": _creatures(),
        "character_kinds": {"puppet": "shadow puppet: base person|boy|father|yama + sizes/dyes, or your own hides (parts pinned to parents); use as stage.puppets[].type",
                            "figure": "modelled luminous figure from capsules/ellipses/polys pinned to parents; use as a figure passage's preset or a walker's character",
                            "creature": "luminous line drawing (strokes, groups around pivots, poses, variants); use as {type: creature, preset: name}"},
        "score_parts": dict(SC.DOC),
        "film": {"fields": FM.FIELDS, "sequence_entry": FM.ENTRY},
        "gestures": {"puppet": {k: dict(pose=v, default_dur=AC.DEFAULT_DUR.get(k)) for k, v in AC.GESTURES.items()},
                     "layer": AC.LAYER_GESTURES, "doc": _doc(AC) or ""},
        "timing": {"doc": (TM.__doc__ or "").strip(), "defaults": TM.DEFAULTS, "cue_time": "cue:ID | cue:ID+0.5 | cue:ID.end | cue:ID.end-0.2"},
        "captions": {"doc": (CP.__doc__ or "").strip(), "style": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CP.STYLE.items()}},
        "draft": {"doc": (DR.__doc__ or "").strip(), "settings": sorted(DR.SETTINGS), "subjects": sorted(DR.SUBJECTS), "actions": sorted(DR.ACTIONS),
                  "beats_schema": DR.SCHEMA},
        "languages": {"cue variants": "cue.langs = {code: {text, wav, dur, translit, gloss}}",
                      "render --lang": "mixes and captions that language"},
        "version": SP.VERSION,
        "coordinates": "logical px, 1280x720 frame, origin top-left, y down; render scale multiplies internally",
        "brushes": {n: _brush(n) for n in V.brushes()},
        "media": {n: dict(params=V.medium_params(n), note=_MED_NOTES.get(n, ""), color="[r,g,b] 0..255 | '#rrggbb' | palette name")
                  for n in V.media()},
        "palette": {k: list(v) for k, v in SP.PALETTE.items()},
        "text_styles": {k: {a: (list(b) if isinstance(b, tuple) else b) for a, b in v.items()} for k, v in SP.TEXT_STYLES.items()},
        "fonts": V.fonts(),
        "hershey_fonts": V.hershey_fonts(),
        "figure_presets": {n: dict(params=_sig(getattr(figures, n)), doc=_doc(getattr(figures, n))) for n in SP.FIGURE_PRESETS},
        "figure_palettes": {k: {a: list(b) for a, b in v.items()} for k, v in SP.FIGURE_PALETTES.items()},
        "puppets": {n: _puppet(n) for n in SP.PUPPETS},
        "pose_fields": list(SP.POSE_FIELDS) + ["flip"],
        "item_types": V.ITEM_TYPES,
        "painter_methods": {m: dict(params=_sig(getattr(Painter, m)), doc=_doc(getattr(Painter, m)))
                            for m in ("stroke", "fill", "glow", "ripple", "passage", "text", "light", "pool", "air", "twinkle", "flock", "walker", "fade",
                                      "opacity", "move", "sway", "layer", "overlay")},
        "spec_objects": {name: {k: dict(type=t, default=(list(d) if isinstance(d, tuple) else d), doc=doc) for k, (t, d, doc) in f.items()}
                         for name, f in V.FIELDS.items() if f is not None},
        "required": V.REQUIRED,
        "env": {"SCALE": "render scale (1 draft 1280x720, 2 final 2560x1440)", "PIGMENT_ACCEL": "0 disables numba fast paths",
                "PIGMENT_RANGE": "a:b fraction of the film to encode", "PIGMENT_ENCODE": "delivery|master|draft|intermediate",
                "NUMBA_NUM_THREADS": "threads per worker"},
    }
