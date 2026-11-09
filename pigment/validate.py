"""
pigment.validate (v6.0): the scene contract, its JSON Schema, and a validator that speaks to agents.

FIELDS is the single source of truth: the JSON Schema (pigment/schema/scene.schema.json) is generated from it
(`python -m pigment schema --write`), and validate() walks it to report errors an agent can act on:
  {"level": "error", "path": "passages[2].items[0].brush", "message": "unknown brush 'Riger'",
   "allowed": [...], "did_you_mean": "Rigger"}
plus semantic checks: 'after'/'with' references, layer names, fonts and files, coordinates out of frame,
overlapping subtitles, puppet joints, timing beyond an explicit duration.
Brush, medium, preset and puppet names are introspected from the code, never listed by hand.
"""
import difflib, inspect, json, os
from . import tools, spec as SP, characters as CH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


# ------------------------------------------------------------------ introspection
def brushes():
    return sorted(n for n, c in vars(tools).items() if isinstance(c, type) and issubclass(c, tools.Brush) and c is not tools.Brush)


def media():
    return sorted(n for n, c in vars(tools).items() if isinstance(c, type) and issubclass(c, tools.Medium) and c is not tools.Medium)


def medium_params(name):
    """the tunable class attributes of a medium (and their defaults), read from its class hierarchy"""
    out = {}
    for k in reversed(getattr(tools, name).__mro__):
        for a, v in vars(k).items():
            if not a.startswith("_") and isinstance(v, (int, float)) and not isinstance(v, bool): out[a] = v
    out.pop("wet", None)
    return out


def fonts():
    return sorted(f for f in os.listdir(FONTS) if f.lower().endswith((".ttf", ".otf")))


def hershey_fonts():
    try:
        from HersheyFonts import HersheyFonts
        return sorted(HersheyFonts().default_font_names)
    except Exception:
        return ["scripts", "cursive", "futural", "timesr"]


# ------------------------------------------------------------------ the contract
# type grammar: num int str bool any color xy path rect pair nums keys | enum:a,b | obj:NAME | list:TYPE
# each field: (type, default or None, doc). REQUIRED lists required fields per object.
TIMED = {"t0": ("num", None, "start time (s)"), "after": ("passage", None, "start when this passage ends"),
         "with": ("passage", None, "start when this passage starts"), "gap": ("num", 0.0, "seconds added to after/with (may be negative)")}
LASTS = {"t1": ("num", None, "end time (s)"), "dur": ("num", None, "duration (s), alternative to t1")}
STROKE = {"brush": ("brush", "Round", "brush name"), "size": ("num", 2.0, "brush radius (logical px)"),
          "medium": ("obj:medium", None, "what the brush carries"), "speed": ("num", 240.0, "px per second"),
          "dur": ("num", None, "stroke duration (overrides speed)"), "at": ("num", None, "absolute start time; bypasses the hands"),
          "taper": ("pair", [0.1, 0.3], "pressure ramp in/out (fractions of the stroke)"), "end_p": ("num", 0.2, "pressure at the end"),
          "load": ("num", 1.0, "paint load"), "dry": ("num", 0.3, "how fast the load runs dry"), "drybrush": ("num", 0.0, "skips on paper tooth"),
          "wobble": ("num", 0.5, "hand wobble (px)"), "spacing": ("num", 0.28, "dab spacing"), "radii": ("nums", None, "per-point radii"),
          "layer": ("layer", None, "paint on this sheet (default: the passage's)"), "frac": ("bool", False, "coordinates are 0..1 fractions"),
          "repeat": ("obj:repeat", None, "v6.2: n copies rotated about a point / stepped / scaled (spokes, rays, petals)")}
FIELDS = {
    "scene": {
        "pigment": ("str", SP.VERSION, "spec version; marks a v6 scene"), "title": ("str", None, "free text"),
        "seed": ("int", 0, "master seed: every seed the spec does not set is derived from it"),
        "canvas": ("obj:canvas", None, ""), "render": ("obj:render", None, ""), "layers": ("list:obj:layer", [], "sheets above the base, bottom to top"),
        "passages": ("list:obj:passage", [], "the painting, in order"), "fades": ("list:obj:fade", [], "erasure inside one render"),
        "opacity": ("list:obj:opacity", [], "non-destructive layer dissolves"), "lights": ("list:obj:light", [], "point lights acting on the paint"),
        "pools": ("list:obj:pool", [], "still water reflecting the scene"),
        "ripples": ("list:obj:ripple", [], "v6.3: rings spreading on water (a fish, a struggle, rain on a lake)"), "air": ("list:obj:air", [], "drifting motes / embers"),
        "twinkles": ("list:obj:twinkle", [], "breathing point lights"), "flocks": ("list:obj:flock", [], "birds flying a path"),
        "walkers": ("list:obj:walker", [], "a painted figure walking a path"), "text": ("list:obj:text", [], "titles and captions"),
        "subtitles": ("list:obj:subtitle", [], "subtitles (style 'subtitle', bottom centre)"),
        "stage": ("obj:stage", None, "shadow-puppet theatre"), "audio": ("obj:audio", None, "music + narration cues (muxed after render)"),
        "characters": ("map:character", {}, "v6.2: characters this scene defines (name -> puppet | figure | creature); use the name like a built-in"),
        "notes": ("any", None, "free-form notes, ignored"),
        "import": ("any", None, "v6.3: character library file(s) (relative paths) whose 'characters' this scene can use, e.g. \"../lib/characters.json\""),
        "timing": ("any", None, "v6.3: \"narration\" or {mode: narration, pad, lead, tail, lang}: the voiced lines set the length and the cue times"),
    },
    "canvas": {"width": ("int", 1280, "logical width"), "height": ("int", 720, "logical height"),
               "paper": ("color|auto", [236, 228, 210], "ground colour; 'auto' = from the photo reference"), "seed": ("int", None, "paper tooth seed (default: scene seed)")},
    "render": {"fps": ("int", 24, ""), "duration": ("num", None, "seconds (default: last event + tail)"), "tail": ("num", 3.0, "seconds held after the last event"),
               "scale": ("int", 1, "supersampling: 1 = 1280x720, 2 = 2560x1440 (CLI --scale and env SCALE win)"),
               "light": ("pair", [-2.4, -1.2], "raking light angle (radians) at start and end"), "elev": ("num", 0.55, "light elevation"),
               "glow_cap": ("num", 9.0, "clamp on emitted light (6.0 in the Nachiketa films)"), "grain": ("num", 1.2, "static film grain"),
               "white": ("num", 1.2, "tonemap white point"), "bloom": ("nums", None, "6 bloom pyramid weights"),
               "camera": ("camera", None, "[[zoom, cx, cy], [zoom, cx, cy]] start -> end, cx/cy as 0..1 of the frame"),
               "encode": ("enum:delivery,master,draft,intermediate", "delivery", "x264 preset family"), "out_size": ("pair", None, "resize the encode to [w, h]")},
    "layer": {"name": ("str", None, ""), "opacity": ("num", 1.0, ""),
              "occlude": ("enum:silhouette", None, "v6.2: moving sheets below pass behind this sheet's filled outlines (mist behind line figures)"), "move": ("list:obj:move", [], "keyed moves of the whole sheet"),
              "sway": ("obj:sway", None, "living drift"), "pivot": ("xy", None, "pivot for scale/rot (logical)"),
              "gestures": ("list:obj:gesture", [], "v6.3: the whole sheet acts on cue: bow | nod | raise | turn_head (tilts about 'pivot')"),
              "speak": ("num", 0.035, "v6.3: how far the sheet tilts (radians) with a cue whose 'speaker' is this layer's name")},
    "move": {**TIMED, "dur": ("num", 2.0, ""), "t1": ("num", None, "v6.3: end time instead of dur (e.g. 'cue:c09')"), "dx": ("num", None, "logical px"), "dy": ("num", None, ""), "scale": ("num", None, ""), "rot": ("num", None, "radians")},
    "sway": {**TIMED, "amp": ("pair", [0.0, 4.0], "px"), "period": ("num", 5.0, "s"), "rot": ("num", 0.0, "radians"), "phase": ("num", 0.0, "")},
    "passage": {"name": ("str", None, "unique name; others refer to it"), "kind": ("enum:strokes,figure", "strokes", ""),
                "start": ("num", None, "start time (s)"), "after": ("passage", None, "start when that passage ends (default: the previous one)"),
                "with": ("passage", None, "start with that passage"), "gap": ("num", 0.0, ""),
                "hands": ("int", 1, "strokes painted at once"), "travel": ("num", 900.0, "hand travel speed between strokes (px/s)"),
                "pause": ("num", 0.05, "seconds between strokes"), "layer": ("layer", None, "sheet to paint on (created if missing)"),
                "items": ("list:item", [], "strokes etc. (kind strokes)"),
                # kind figure
                "preset": ("figpreset", "seated", "figure preset (" + ", ".join(SP.FIGURE_PRESETS) + ") or a figure character"),
                "pose": ("any", None, "figure character: {part: angle (radians)}"), "x": ("num", None, "figure: spine/feet x"),
                "ground": ("num", None, "figure: ground line y"), "scale": ("num", 1.0, "figure size (1 = ~110 px seated, ~150 px standing)"),
                "facing": ("enum:1,-1", 1, "1 right, -1 left"), "light": ("pair", [1.0, 0.15], "direction the form is lit from"),
                "palette": ("palette", "SKIN", "SKIN | DHOTI | SHAWL or {shadow, body, lit, rim, line}"), "speed": ("num", 700, "stroke speed"),
                "seed": ("int", None, ""), "step": ("num", 0.0, "standing: stride -1..1"), "arm": ("num", 0.0, "standing: arm swing"),
                "knee": ("pair", [0.0, 0.0], "standing: knee flexion"), "line": ("bool", True, ""), "rim": ("bool", True, "")},
    "item_stroke": {"type": ("const:stroke", None, ""), "path": ("path", None, "[[x, y], ...]"), "smooth": ("int", None, "catmull-rom points per segment"),
                    "closed": ("bool", False, ""), **STROKE},
    "item_circle": {"type": ("const:circle", None, ""), "center": ("xy", None, ""), "r": ("num", None, ""), "ry": ("num", None, "ellipse"),
                    "from_deg": ("num", 0, ""), "to_deg": ("num", 360, ""), "n": ("int", 48, ""), **STROKE},
    "item_handwriting": {"type": ("const:handwriting", None, ""), "text": ("str", None, ""), "x": ("num", None, "baseline left"), "y": ("num", None, ""),
                         "height": ("num", 40, ""), "font": ("hershey", "scripts", "Hershey single-line font"), "jitter": ("num", 0.1, ""),
                         "slant": ("num", 0.1, ""), **STROKE},
    "item_glyphs": {"type": ("const:glyphs", None, ""), "text": ("str", None, "word written by brush, in stroke order"), "font": ("font", "NotoSerifDevanagari.ttf", ""),
                    "size": ("num", 96, "px"), "x": ("num", None, ""), "y": ("num", None, ""), "anchor": ("str", "mm", ""), "min_len": ("num", 3, ""),
                    "weight": ("num", 1.0, "stroke width factor (classic: 1.3)"), "speed": ("num", 300, ""),
                    "medium": ("obj:medium", None, "default Luminous GOLD glow 0.07 (classic 0.14)"),
                    "style": ("enum:smooth,classic", "smooth", "v6.2 smooth: chained strokes, true letter width, no beads; classic = v6.0 tracing"),
                    "smoothing": ("num", 1.0, "smooth: path smoothing strength")},
    "item_wash": {"type": ("const:wash", None, ""), "rect": ("rect", None, "[x0, y0, x1, y1]"), "colors": ("list:color", None, "[top, bottom]"),
                  "step": ("num", 30, "row spacing"), "size": ("num", 44, "brush radius"), "opacity": ("num", 0.85, ""), "speed": ("num", 3600, ""),
                  "curve": ("num", 1.0, "gradient exponent"), "brush": ("brush", "Mop", ""), "wobble": ("num", 1.0, ""), "seed": ("int", None, ""),
                  "smooth": ("bool", False, "v6.2: lay it as one smooth sweep (a 'gradient' item) instead of brush rows: no blotches"),
                  "dur": ("num", 2.5, "smooth: sweep seconds"), "edge": ("num", 60.0, "smooth: soft front width"), "streak": ("num", 0.35, "smooth"),
                  "direction": ("enum:down,up,right,left", "down", "smooth"), "variation": ("num", 0.0, "smooth"), "layer": ("layer", None, "")},
    "item_stars": {"type": ("const:stars", None, ""), "n": ("int", 60, ""), "region": ("rect", None, "default: upper 60% of the frame"),
                   "color": ("color", "STAR", ""), "size": ("pair", [0.6, 1.6], "radius range"), "glow": ("num", 0.12, ""),
                   "twinkle_every": ("int", 5, "every k-th star breathes (0 = none)"), "twinkle_t0": ("num", 0.0, ""),
                   "twinkle_strength": ("num", 0.3, ""), "seed": ("int", None, "")},
    "item_tree": {"type": ("const:tree", None, ""), "base": ("xy", [640, 640], "foot of the trunk"), "crown": ("nums", [640, 300, 440, 230], "[cx, cy, rx, ry]"),
                  "t0": ("num", None, "default: passage start"), "speed": ("num", 80.0, "growth px/s"), "color": ("color", "GOLD", ""),
                  "leaf": ("color", "LEAF", ""), "blossom": ("color", [225, 245, 255], ""), "n_leaves": ("int", 700, ""), "back_leaves": ("int", 260, ""),
                  "blossoms": ("int", 46, ""), "width": ("num", 3.4, ""), "glow": ("num", 0.05, ""), "n_att": ("int", 900, ""),
                  "perch": ("nums", None, "[y, left_x, right_x]"), "roots": ("int", 6, ""), "twinkle": ("bool", True, ""), "seed": ("int", None, "")},
    "item_gradient": {"type": ("const:gradient", None, ""), "rect": ("rect", None, "[x0, y0, x1, y1]"), "colors": ("list:color", None, "colour stops, top to bottom (2 or more)"),
                      "dur": ("num", 2.5, "seconds the sweep takes"), "curve": ("num", 1.0, "gradient exponent (1.7 for the udbhava sky)"),
                      "opacity": ("num", 1.0, ""), "edge": ("num", 60.0, "width of the soft moving front (px)"), "streak": ("num", 0.35, "bristle streaks in the front (0..1)"),
                      "direction": ("enum:down,up,right,left", "down", "the way the sweep travels"), "variation": ("num", 0.0, "very low-frequency breath across the ground (0..1)"),
                      "layer": ("layer", None, ""), "seed": ("int", None, "")},
    "item_creature": {"type": ("const:creature", None, ""), "preset": ("creature", None, "deer | peacock | bird or a creature character"),
                      "x": ("num", None, "feet / ground point x"), "y": ("num", None, "feet / ground point y"), "scale": ("num", 1.0, ""),
                      "facing": ("enum:1,-1", 1, "1 right, -1 left"), "pose": ("any", None, "a pose name of the creature or {group: angle}"),
                      "variant": ("str", None, "peacock: closed | fan; bird: perched | flying"), "color": ("color", "GOLD", "line colour"),
                      "accent": ("color", None, "eyes / spots / eye-feathers (default: color)"), "glow": ("num", 0.06, ""), "accent_glow": ("num", 0.22, ""),
                      "size": ("num", 1.0, "line width factor"), "speed": ("num", 260, "px/s"), "wobble": ("num", 0.15, ""),
                      "layer": ("layer", None, ""), "at": ("num", None, "absolute start time of every stroke"),
                      "repeat": ("obj:repeat", None, "v6.2: copies (a herd, a row of birds)")},
    "item_water": {"type": ("const:water", None, ""), "rect": ("rect", None, "[x0, y0 (water line), x1, y1]"),
                   "colors": ("list:color", [[24, 30, 70], [8, 10, 26]], "near the water line -> near the viewer"),
                   "lines": ("int", 26, "shimmer lines (denser toward the horizon)"), "line_color": ("color", [190, 205, 255], ""),
                   "glow": ("num", 0.06, ""), "opacity": ("num", 0.55, ""), "dur": ("num", 2.0, "s the water sweeps in"), "curve": ("num", 1.0, ""),
                   "edge": ("num", 30.0, ""), "speed": ("num", 900, "shimmer stroke speed"), "layer": ("layer", None, ""), "seed": ("int", None, "")},
    "item_glow": {"type": ("const:glow", None, ""), "center": ("xy", None, ""), "r": ("num", 60, "radius where the light has fallen to about a third"),
                  "ry": ("num", None, "ellipse"), "color": ("color", "DAWN", ""), "intensity": ("num", 0.5, "emitted light at the heart"),
                  "profile": ("enum:soft,gauss,ring", "soft", "soft: bright heart, long tail; gauss; ring: a smooth band at r"),
                  "width": ("num", None, "ring: band width (default 0.35 r)"), "hole": ("num", 0.0, "0..1: dim the heart (a halo behind a head)"),
                  "reach": ("num", 2.6, "x r where the light reaches zero (smoothly)"), "dur": ("num", 1.5, "seconds it swells in"),
                  "layer": ("layer", None, ""), "at": ("num|str", None, "absolute start time (or 'cue:ID+s'); bypasses the hands")},
    "item_twinkle": {"type": ("const:twinkle", None, ""), "x": ("num", None, ""), "y": ("num", None, ""), "color": ("color", [210, 220, 255], ""),
                     "radius": ("num", 2, ""), "t0": ("num", 0, ""), "period": ("num", 3, ""), "amp": ("num", 0.7, ""), "strength": ("num", 0.3, "")},
    "item_photo": {"type": ("const:photo", None, ""), "image": ("file", None, "reference image (relative to the scene)"),
                   "layers": ("list:obj:photo_layer", None, "coarse to fine"), "pickup": ("num", 0.1, ""), "spacing": ("num", 0.4, ""), "overshoot": ("num", 0.6, "radii each mark reaches past its ends"),
                   "lights": ("any", {"strength": 1.0}, "{strength, twinkle, gap, hands} or false")},
    "photo_layer": {"radius": ("num", None, ""), "size": ("num", 0.85, "brush size as a share of the radius"), "threshold": ("num", 0.08, ""), "max_steps": ("int", 10, ""), "brush": ("brush", "Filbert", ""),
                    "body": ("num", 0.7, ""), "seconds": ("num", 8.0, ""), "overlap": ("num", -0.6, "")},
    "medium": {"type": ("medium", None, "medium class"), "color": ("color", [255, 255, 255], "")},   # + per-medium params (checked by class)
    "fade": {**TIMED, "dur": ("num", 2.0, ""), "t1": ("num", None, "v6.3: end time instead of dur"), "keep": ("num", 0.0, "what remains (0 gone .. 1)"), "passage": ("passage|list", None, "target passage(s)"),
             "rect": ("rect", None, "target rectangle"), "soft": ("num", 4.0, ""), "what": ("list:enum:paint,light", ["paint", "light"], ""),
             "layer": ("layer|*", "*", "'*' erases through every sheet")},
    "opacity": {**TIMED, "layer": ("layer", None, ""), "dur": ("num", 2.0, ""), "t1": ("num", None, "v6.3: end time instead of dur"), "to": ("num", 0.0, "")},
    "light": {**TIMED, **LASTS, "x": ("num", None, ""), "y": ("num", None, ""), "color": ("color", "EMBER", ""), "intensity": ("num", 1.0, ""),
              "radius": ("num", 160.0, "falloff px"), "fade": ("num", 1.0, "in/out seconds"), "flicker": ("num", 0.0, "0..1 flame flicker"),
              "casters": ("list:layer", None, "layers that cast shadows"), "ground": ("num", None, "ground line y for pool + shadows"),
              "shadow": ("num", 0.75, ""), "rake": ("num", 0.6, ""), "pool": ("num", 0.05, "light pool on the ground"), "seed": ("int", None, "")},
    "ripple": {**TIMED, **LASTS, "x": ("num", None, "centre x"), "y": ("num", None, "water line y"), "every": ("num", 1.4, "s between rings"),
               "r": ("num", 40.0, "radius a ring grows to"), "squash": ("num", 0.26, "ry / rx (perspective)"), "color": ("color", [220, 230, 255], ""),
               "strength": ("num", 0.5, ""), "life": ("num", 2.6, "s a ring lives"), "width": ("num", 1.0, "line width"),
               "n": ("int", 1, "number of sources (scattered within spread)"), "spread": ("num", 0.0, "px"), "seed": ("int", None, "")},
    "pool": {**TIMED, "rect": ("rect", None, "v6.3: a soft-edged rectangle of water instead of an ellipse (axis = its top)"), "cx": ("num", None, ""), "cy": ("num", None, ""), "rx": ("num", None, ""), "ry": ("num", None, ""), "axis": ("num", None, "mirror line y"),
             "strength": ("num", 0.6, ""), "tint": ("color", [150, 160, 210], ""), "ripple": ("num", 1.6, ""), "fade": ("num", 2.0, "")},
    "air": {**TIMED, **LASTS, "n": ("int", 40, ""), "color": ("color", [255, 214, 160], ""), "region": ("rect", None, ""), "vel": ("pair", [0, -6], "px/s"),
            "spread": ("num", 8.0, ""), "size": ("num", 1.0, "mote size; rain: streak width"), "strength": ("num", 0.6, ""), "seed": ("int", None, ""),
            "style": ("enum:motes,rain,snow", "motes", "v6.2 rain: thin falling streaks (vel e.g. [-30, 520]); v6.3 snow: crisp flakes of varied size and shape that sway and turn (vel e.g. [6, 40]; size scales the flakes)"), "length": ("num", 18.0, "rain streak length (px)"),
            "fade": ("num", 2.0, "rain: fade in/out seconds")},
    "twinkle": {**TIMED, **LASTS, "x": ("num", None, ""), "y": ("num", None, ""), "color": ("color", [210, 220, 255], ""), "radius": ("num", 2, ""),
                "period": ("num", 3.0, ""), "amp": ("num", 0.5, ""), "strength": ("num", 1.0, ""), "fade": ("num", 0.6, "")},
    "flock": {**TIMED, "dur": ("num", 8.0, ""), "path": ("path", None, ""), "n": ("int", 5, ""), "size": ("num", 9.0, "half wingspan"),
              "color": ("color", [255, 214, 150], ""), "style": ("enum:light,ink", "light", ""), "strength": ("num", 1.2, ""), "flap": ("num", 0.55, ""),
              "spread": ("num", 26.0, ""), "lag": ("num", 0.35, ""), "glide": ("num", 0.3, ""), "fade": ("num", 1.0, ""), "seed": ("int", None, "")},
    "walker": {**TIMED, "dur": ("num", 6.0, ""), "path": ("path", None, "feet positions"), "scale": ("num", 0.7, ""), "poses": ("int", 12, ""),
               "cycle": ("num", 1.15, "stride seconds"), "palette": ("palette", "SKIN", ""), "light": ("pair", [1.0, 0.15], ""), "box": ("pair", [110, 200], ""),
               "fade": ("num", 0.7, ""), "bob": ("num", 1.4, ""), "opacity": ("num", 1.0, ""), "seed": ("int", None, ""),
               "character": ("str", None, "v6.2: a figure character (with a 'walk' table) instead of the standing preset"),
               "hold": ("num", 0.0, "v6.2: seconds the walker then stands still at the end of the path (feet together)")},
    "text": {**TIMED, **LASTS, "text": ("str", None, ""), "style": ("enum:" + ",".join(SP.TEXT_STYLES), "plain", "preset: title (Devanagari gold), title_latin, caption, subtitle"),
             "x": ("num", None, "default centre"), "y": ("num", None, ""), "size": ("num", 30, "px"), "font": ("font", "EBGaramond-Italic.ttf", ""),
             "color": ("color", [240, 236, 225], ""), "anchor": ("str", "mm", "l|m|r + t|m|b"), "per_word": ("num", 0.0, "reveal word by word"),
             "fade": ("num", 0.7, ""), "fade_out": ("num", 0.7, ""), "glow": ("num", 0.0, ""), "tracking": ("num", 0, ""), "shade": ("num", 0.0, "dim the art behind")},
    "subtitle": None,      # = text
    "stage": {"mode": ("enum:full,window", "full", "full = the stage is the frame; window = fills 'mask' inside the painting"),
              "lamp": ("xy", [640, 300], "hotspot behind the cloth"), "lamp_color": ("color", [255, 196, 120], ""), "spread": ("num", 900, ""),
              "ambient": ("num", 0.10, ""), "floor": ("num", None, "ledge y"), "vignette": ("num", 0.75, ""), "flicker": ("num", 0.035, ""),
              "rect": ("rect", None, "part of the frame the stage covers"), "mask": ("path", None, "window polygon"), "seed": ("int", None, ""),
              "light": ("keys", None, "[[t, level], ...] lamp level"), "opacity": ("keys", None, "[[t, v], ...]"),
              "unroll": ("keys", None, "window: [[t, 0..1]] the cloth falls/rolls"), "spill": ("num", 0.55, ""),
              "puppets": ("list:obj:puppet", [], "")},
    "puppet": {"type": ("puppettype", None, "boy | father | yama or a puppet character"),
               "walk": ("list:obj:walk", [], "v6.2: walk cycles: [{t0, t1, to (x), stride, bob, swing, rock}]"), "z": ("int", None, "draw order"), "keys": ("list:obj:pose", None, "keyframed poses"),
               "made": ("obj:made", None, "drawn, washed, dyed and punched on screen"), "holes_light_at": ("num", None, "no making; holes catch fire at t"),
               "breathe": ("num", 0.012, "idle sway (radians)"),
               "name": ("str", None, "v6.3: the name a cue's 'speaker' uses (default: the type)"),
               "gestures": ("list:obj:gesture", [], "v6.3: named gestures on cue: bow, point, raise_palm, offer, turn_head, nod, sit, pray, lift, walk")},
    "gesture": {"g": ("enum:bow,point,raise_palm,offer,turn_head,nod,sit,pray,lift,walk,raise", None, "the gesture (see `catalog` -> gestures)"),
                "t": ("num", None, "start (s, or 'cue:ID+s')"), "dur": ("num", None, "seconds (default per gesture)"),
                "amount": ("num", 1.0, "scale of the pose (-1 mirrors it)"), "hold": ("bool", False, "keep the pose at the end (sit holds by default)"),
                "to": ("num", None, "walk: feet x at the end"), "stride": ("num", 0.7, "walk"), "bob": ("num", 3.0, "walk"), "swing": ("num", 0.3, "walk")},
    "walk": {"t0": ("num", None, ""), "t1": ("num", None, ""), "to": ("num", None, "feet x at t1 (omit to walk on the spot)"),
             "stride": ("num", 0.7, "seconds per step"), "bob": ("num", 3.0, "px"), "swing": ("num", 0.3, "arm swing (radians)"), "rock": ("num", 0.03, "body rock (radians)")},
    # v6.2 characters
    "character_puppet": {"kind": ("const:puppet", None, ""), "doc": ("str", None, ""),
                         "extends": ("str", None, "start from another character of this scene (parts merge by name)"),
                         "dyes": ("any", None, "{part: colour} recolour parts without restating them"),
                         "base": ("enum:person,boy,father,yama", None, "start from a built-in jointed body (omit to cut every hide yourself)"),
                         "size": ("num", 1.0, "person: 1 = the boy (~150 px)"), "legs": ("num", 1.0, ""), "torso": ("num", 1.0, ""), "head": ("num", 1.0, ""),
                         "skin": ("color", [198, 128, 76], ""), "dhoti": ("color", [240, 222, 170], "lower garment dye"), "border": ("color", [196, 52, 38], ""),
                         "beard": ("bool", False, ""), "crown": ("bool", False, "a crown instead of the hair knot (add a crown hide)"), "sweep": ("num", 0.6, ""),
                         "remove": ("list:str", [], "built-in parts to leave out"), "parts": ("list:obj:hide", [], "hides pinned to a parent part, in drawing order"),
                         "rods": ("list:any", None, "[[part, [x, y], dx], ...] rods (default: front forearm + body)"), "seed": ("int", 71, "")},
    "hide": {"name": ("str", None, "part name (a pose joint)"), "parent": ("str", None, "part it is pinned to (omit = the root)"),
             "pin": ("xy", [0, 0], "pin position in the parent's coordinates (x size)"), "poly": ("path", None, "outline, local coords (pivot at 0,0)"),
             "copy": ("str", None, "reuse a built-in hide, e.g. 'boy.head', 'father.beard', 'yama.crown' (rescaled; 'dye' may recolour it)"),
             "smooth": ("int", None, "catmull points per segment"), "capsule": ("any", None, "[[x0,y0],[x1,y1],w0,w1] instead of poly"),
             "ellipse": ("nums", None, "[cx, cy, rx, ry] instead of poly"), "dye": ("color", [200, 150, 90], "colour the lamp shows through"),
             "ink": ("num", 1.4, "outline width"), "regions": ("list:obj:hide_region", [], "dyed patches"), "lines": ("list:obj:hide_line", [], "ink lines"),
             "holes": ("list:obj:hide_holes", [], "punched rows"), "behind": ("bool", False, "draw first (behind everything)"),
             "before": ("str", None, "draw just before this part"), "after": ("str", None, "draw just after this part"), "sweep": ("any", None, "dye brush angle")},
    "hide_region": {"poly": ("path", None, ""), "capsule": ("any", None, ""), "ellipse": ("nums", None, ""), "smooth": ("int", None, ""), "dye": ("color", None, "")},
    "hide_line": {"path": ("path", None, ""), "width": ("num", 0.8, ""), "closed": ("bool", False, ""), "smooth": ("int", None, "")},
    "hide_holes": {"path": ("path", None, ""), "spacing": ("num", 4.0, ""), "r": ("num", 0.9, ""), "closed": ("bool", False, ""), "smooth": ("int", None, "")},
    "character_figure": {"kind": ("const:figure", None, ""), "doc": ("str", None, ""),
                         "extends": ("str", None, "start from another character of this scene (parts merge by name)"),
                         "dyes": ("any", None, "{part: colour} recolour parts without restating them"), "parts": ("list:obj:figure_part", None, "body parts, back to front"),
                         "palette": ("palette", "SKIN", "SKIN | DHOTI | SHAWL or {shadow, body, lit, rim, line}"),
                         "walk": ("any", None, "{part: [angle at stride -1, angle at +1]} for walkers"),
                         "lines": ("list:obj:figure_line", [], "v6.3: drawn lines on the figure: robe folds, hems, a sash edge, beard strands"),
                         "line_glow": ("num", 0.05, "v6.3: glow of the per-region contour lines")},
    "figure_part": {"name": ("str", None, "needed to pin other parts to it or pose it"), "shape": ("enum:capsule,ellipse,poly", None, "default: from the fields given"),
                    "a": ("xy", None, "capsule start"), "b": ("xy", None, "capsule end"), "r": ("any", None, "capsule radius or [r0, r1]"),
                    "c": ("xy", None, "ellipse centre"), "rx": ("num", None, ""), "ry": ("num", None, ""), "ang": ("num", 0.0, "ellipse rotation (radians)"),
                    "poly": ("path", None, ""), "smooth": ("int", None, ""), "parent": ("str", None, ""), "pin": ("xy", [0, 0], "in the parent's coordinates"),
                    "angle": ("num", 0.0, "rest angle (radians); a pose overrides it"),
                    "palette": ("palette", None, "v6.3: this part's own palette (SKIN | DHOTI | SHAWL | {shadow, body, lit, rim, line}); parts are modelled per palette, each with its own contour")},
    "figure_line": {"path": ("path", None, "local coords (feet at 0,0, facing right)"), "part": ("str", None, "move with this part's pose"),
                    "smooth": ("int", None, "catmull points per segment"), "closed": ("bool", False, ""), "width": ("num", 0.8, "logical px"),
                    "color": ("color", None, "default: the palette's line colour"), "glow": ("num", 0.05, ""), "opacity": ("num", 0.7, ""),
                    "speed": ("num", 160, "px/s"), "taper": ("pair", [0.25, 0.4], "")},
    "character_creature": {"kind": ("const:creature", None, ""), "doc": ("str", None, ""),
                         "extends": ("str", None, "start from another character of this scene (parts merge by name)"),
                         "dyes": ("any", None, "{part: colour} recolour parts without restating them"), "base": ("enum:" + ",".join(sorted(CH.CREATURES)), None, "extend a preset"),
                           "strokes": ("list:obj:creature_stroke", [], "line drawing, local coords (feet at 0,0, facing right)"),
                           "groups": ("any", {}, "{group: [pivot x, pivot y]}"), "poses": ("any", {}, "{pose: {group: angle}}"), "variants": ("list:str", None, "")},
    "creature_stroke": {"path": ("path", None, ""), "smooth": ("int", None, ""), "closed": ("bool", False, ""), "circle": ("nums", None, "[cx, cy, r] instead of path"),
                        "accent": ("bool", False, "drawn in the accent colour"), "size": ("num", 1.0, ""), "group": ("str", None, ""), "only": ("str", None, "variant it belongs to")},
    "repeat": {"n": ("int", 2, "number of copies (including the original)"), "about": ("xy", None, "rotate the copies about this point"),
               "angle": ("num", 360.0, "total turn in degrees (360: evenly round the circle)"), "dx": ("num", 0.0, "step per copy"),
               "dy": ("num", 0.0, ""), "scale": ("num", 1.0, "scale factor per copy (about 'about')")},
    "made": {"t0": ("num", 1.0, ""), "stagger": ("num", 0.42, "seconds between parts (the making lasts ~4.1 s + stagger x parts)"),
             "dur": ("num", None, "v6.2: total seconds for the making (sets the stagger from the part count; >= ~4.5)")},
    "pose": {"t": ("num", None, "key time"), "ease": ("enum:smooth,linear,hold", "smooth", "into the next key"),
             "x": ("num", None, "feet x"), "y": ("num", None, "feet y"), "scale": ("num", 1.0, ""), "rot": ("num", 0.0, "radians"),
             "flip": ("bool", False, "face left; a change between keys is a turn"), "depth": ("num", 0.0, "0 on the cloth .. 1 at the lamp (soft grey)"),
             "opacity": ("num", 1.0, ""), "sx": ("num", 1.0, "horizontal squash"), **{j: ("num", 0.0, "joint angle (radians)") for j in SP.JOINTS}},
    "audio": {"music": ("file", None, "wav/mp3/m4a under the whole film"), "music_gain": ("num", 1.0, ""), "music_offset": ("num", 0.0, "s"),
              "narration": ("list:obj:cue", [], "cues: 'text' is the line (captions, timing); a 'wav' (your own recording) is mixed in at t"),
              "duck": ("num", 0.6, "how far the music dips under the voice (0..1)"),
              "loudness": ("num", -15.0, "final loudness target in LUFS (0 = leave as is)"),
              "subtitles": ("bool", False, "also show each cue's text as a subtitle"),
              "score": ("any", None, "v6.2: a procedural score {tonic, drone, wind, rain, birds, bells, drops, veena, conch, reverb} (see `catalog` -> score)"),
              "lang": ("str", "en", "v6.3: language of the cues' own 'text' (variants live in each cue's 'langs')"),
              "captions": ("any", None, "v6.3: burned-in captions: true or {style: luminous, size, band: auto|bottom|top, translit: true}; an .srt is always written")},
    "cue": {"t": ("num", None, ""), "text": ("str", None, ""),
            "scene": ("any", None, "v6.2 (film files): 't' counts from this scene's start (index or scene file name)"), "lang": ("str", None, ""), "wav": ("file", None, ""),
            "id": ("str", None, "name of the line's wav"), "max": ("num", None, "s the line may last (default: until the next cue)"),
            "dur": ("num", None, "seconds the line lasts (narration timing reads it; default: the wav's length, else an estimate from the text)"), "t1": ("num", None, ""), "gain": ("num", 1.0, ""),
            "langs": ("any", None, "v6.3: language variants {\"hi\": {text, wav, dur, translit, gloss}, \"sa\": {...}}"),
            "speaker": ("str", None, "v6.3: the character that speaks this line (a stage puppet's name/type or a layer name): it moves with the voice"),
            "translit": ("str", None, "v6.3: transliteration shown in captions (Sanskrit)"), "gloss": ("str", None, "v6.3: meaning shown under it in captions"),
            "pause": ("num", None, "v6.3 narration timing: seconds of air before this line (default timing.pad)"),
            "caption": ("bool", True, "v6.3: false = no caption for this line")},
}
FIELDS["subtitle"] = FIELDS["text"]
ITEM_TYPES = sorted(k[5:] for k in FIELDS if k.startswith("item_"))
CHAR_KINDS = ("puppet", "figure", "creature")
REQUIRED = {"passage": ["name"], "layer": ["name"], "item_stroke": ["type", "path", "medium"], "item_circle": ["type", "center", "r", "medium"],
            "item_handwriting": ["type", "text", "x", "y", "medium"], "item_glyphs": ["type", "text", "x", "y"], "item_wash": ["type", "rect", "colors"],
            "item_stars": ["type"], "item_tree": ["type"], "item_twinkle": ["type", "x", "y"], "item_photo": ["type", "image", "layers"],
            "photo_layer": ["radius"], "medium": ["type"], "opacity": ["layer"], "light": ["x", "y"], "pool": [], "ripple": ["x", "y"], "item_water": ["type", "rect"],
            "twinkle": ["x", "y"], "flock": ["path"], "walker": ["path"], "text": ["text"], "subtitle": ["text"],
            "puppet": ["type", "keys"], "pose": ["t"], "cue": ["text"], "gesture": ["g", "t"],
            "item_gradient": ["type", "rect", "colors"], "item_glow": ["type", "center"], "figure_line": ["path"], "item_creature": ["type", "preset", "x", "y"], "walk": ["t0", "t1"],
            "character_puppet": ["kind"], "character_figure": ["kind", "parts"], "character_creature": ["kind"], "hide": ["name"],
            "hide_region": ["dye"], "hide_line": ["path"], "hide_holes": ["path"], "creature_stroke": []}


# ------------------------------------------------------------------ JSON Schema
def _js(t):
    if "|" in t and not t.startswith(("enum:", "list:", "const:")):
        return {"anyOf": [_js(x) for x in t.split("|")]}
    if t == "num": return {"type": "number"}
    if t == "int": return {"type": "integer"}
    if t in ("str", "passage", "font", "file", "layer"): return {"type": "string"}
    if t == "bool": return {"type": "boolean"}
    if t == "any": return {}
    if t == "auto": return {"const": "auto"}
    if t == "*": return {"const": "*"}
    if t == "list": return {"type": "array", "items": {"type": "string"}}
    if t == "brush": return {"enum": brushes()}
    if t == "medium": return {"enum": media()}
    if t == "hershey": return {"enum": hershey_fonts()}
    if t == "color": return {"anyOf": [{"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 255}, "minItems": 3, "maxItems": 3},
                                       {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}, {"enum": sorted(SP.PALETTE)}]}
    if t in ("xy", "pair"): return {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    if t == "rect": return {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
    if t == "nums": return {"type": "array", "items": {"type": "number"}}
    if t == "path": return {"type": "array", "items": _js("xy"), "minItems": 2}
    if t == "keys": return {"type": "array", "items": _js("pair")}
    if t == "camera": return {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "minItems": 2, "maxItems": 2}
    if t == "palette": return {"anyOf": [{"enum": sorted(SP.FIGURE_PALETTES)}, {"type": "object"}]}
    if t == "item": return {"oneOf": [{"$ref": f"#/$defs/item_{k}"} for k in ITEM_TYPES]}
    if t == "character": return {"oneOf": [{"$ref": f"#/$defs/character_{k}"} for k in CHAR_KINDS]}
    if t.startswith("map:"): return {"type": "object", "additionalProperties": _js(t[4:])}
    if t in ("figpreset", "puppettype", "creature"): return {"type": "string"}
    if t.startswith("const:"): return {"const": t[6:]}
    if t.startswith("enum:"):
        vals = [int(v) if v.lstrip("-").isdigit() else v for v in t[5:].split(",")]
        return {"enum": vals}
    if t.startswith("obj:"): return {"$ref": f"#/$defs/{t[4:]}"}
    if t.startswith("list:"): return {"type": "array", "items": _js(t[5:])}
    raise KeyError(t)


def json_schema():
    defs = {}
    for name, flds in FIELDS.items():
        if name == "scene": continue
        props = {}
        for k, (t, d, doc) in flds.items():
            props[k] = dict(_js(t), **({"description": doc} if doc else {}), **({"default": d} if d is not None else {}))
        o = {"type": "object", "properties": props, "additionalProperties": True if name == "medium" else ({"type": "number"} if name == "pose" else False)}
        if REQUIRED.get(name): o["required"] = REQUIRED[name]
        defs[name] = o
    props = {k: dict(_js(t), **({"description": doc} if doc else {})) for k, (t, d, doc) in FIELDS["scene"].items()}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": "https://pigment.local/scene.schema.json",
            "title": f"pigment scene v{SP.VERSION}", "type": "object", "properties": props, "additionalProperties": False, "$defs": defs}


def write_schema(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema", "scene.schema.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: json.dump(json_schema(), f, indent=1)
    return path


# ------------------------------------------------------------------ the validator
class _V:
    def __init__(self, W, H, base, chars=None):
        self.out, self.W, self.H, self.base = [], W, H, base
        self.chars = chars if isinstance(chars, dict) else {}
        try: rc = CH.resolve_all(self.chars)
        except Exception: rc = self.chars
        self.joints = set()
        for d in rc.values():
            if isinstance(d, dict) and d.get("kind") == "puppet":
                try: self.joints |= {n for n in CH.puppet_parts(d) if isinstance(n, str)}
                except Exception: pass

    def add(self, level, path, msg, **kw):
        self.out.append(dict(level=level, path=path, message=msg, **kw))

    def err(self, path, msg, **kw): self.add("error", path, msg, **kw)
    def warn(self, path, msg, **kw): self.add("warning", path, msg, **kw)

    def name(self, path, v, allowed, what):
        if v in allowed: return True
        dm = difflib.get_close_matches(str(v), [str(a) for a in allowed], 1, 0.5)
        self.err(path, f"unknown {what} {v!r}", allowed=list(allowed), **({"did_you_mean": dm[0]} if dm else {}))
        return False

    def num(self, v): return isinstance(v, (int, float)) and not isinstance(v, bool)

    def check(self, v, t, path):
        """type check one value; returns True if the shape is right"""
        if "|" in t and not t.startswith(("enum:", "list:", "const:")):
            opts = t.split("|")
            if v == "auto" and "auto" in opts or v == "*" and "*" in opts: return True
            if isinstance(v, list) and "list" in opts:
                return all(self.check(x, "passage", f"{path}[{i}]") for i, x in enumerate(v))
            return self.check(v, opts[0], path)
        if t == "any": return True
        if t == "num":
            from . import timing as TM
            if TM.is_ref(v) and path.rsplit(".", 1)[-1].split("[")[0] in TM.TIME_KEYS:     # v6.3: 'cue:ID+0.5'
                if TM.parse_ref(v) is None:
                    self.err(path, f"bad cue time {v!r}: write 'cue:ID', 'cue:ID+0.5', 'cue:ID.end' or 'cue:ID.end-0.2'"); return False
                return True
            if not self.num(v): self.err(path, f"expected a number, got {json.dumps(v)}"); return False
            return True
        if t == "int":
            if not (isinstance(v, int) and not isinstance(v, bool)): self.err(path, f"expected an integer, got {json.dumps(v)}"); return False
            return True
        if t == "bool":
            if not isinstance(v, bool): self.err(path, f"expected true/false, got {json.dumps(v)}"); return False
            return True
        if t in ("str", "passage", "layer"):
            if not isinstance(v, str): self.err(path, f"expected a string, got {json.dumps(v)}"); return False
            return True
        if t == "brush":
            if not isinstance(v, str): self.err(path, f"brush must be a name, got {json.dumps(v)}"); return False
            return self.name(path, v, brushes(), "brush")
        if t == "medium": return self.name(path, v, media(), "medium")
        if t == "hershey": return self.name(path, v, hershey_fonts(), "Hershey font")
        if t == "font":
            if not isinstance(v, str): self.err(path, "font must be a file name"); return False
            if not (os.path.isabs(v) and os.path.exists(v)) and v not in fonts():
                return self.name(path, v, fonts(), "font")
            return True
        if t == "file":
            if not isinstance(v, str): self.err(path, "expected a file path"); return False
            if not os.path.exists(os.path.join(self.base, v)): self.warn(path, f"file not found: {v} (relative to the scene file)")
            return True
        if t == "color":
            if isinstance(v, str):
                if v.startswith("#") and len(v) == 7:
                    try: int(v[1:], 16); return True
                    except ValueError: pass
                if v.upper() in SP.PALETTE: return True
                dm = difflib.get_close_matches(v.upper(), sorted(SP.PALETTE), 1, 0.5)
                self.err(path, f"unknown colour {v!r}: use [r, g, b] 0..255, '#rrggbb' or a palette name", allowed=sorted(SP.PALETTE),
                         **({"did_you_mean": dm[0]} if dm else {}))
                return False
            if not (isinstance(v, list) and len(v) == 3 and all(self.num(x) for x in v)):
                self.err(path, f"colour must be [r, g, b] (0..255), got {json.dumps(v)}"); return False
            if any(x < 0 or x > 255 for x in v): self.err(path, "colour channels must be 0..255"); return False
            if all(x <= 1 for x in v) and any(x > 0 for x in v): self.warn(path, "colour looks like 0..1 floats; pigment colours are 0..255")
            return True
        if t in ("xy", "pair", "rect"):
            n = 4 if t == "rect" else 2
            if not (isinstance(v, list) and len(v) == n and all(self.num(x) for x in v)):
                self.err(path, f"expected {n} numbers, got {json.dumps(v)}"); return False
            return True
        if t == "nums":
            if not (isinstance(v, list) and all(self.num(x) for x in v)): self.err(path, "expected a list of numbers"); return False
            return True
        if t == "path":
            if not (isinstance(v, list) and len(v) >= 2 and all(isinstance(q, list) and len(q) == 2 and all(self.num(x) for x in q) for q in v)):
                self.err(path, "expected a path [[x, y], [x, y], ...] with at least 2 points"); return False
            return True
        if t == "keys":
            if not (isinstance(v, list) and all(isinstance(q, list) and len(q) == 2 and all(self.num(x) for x in q) for q in v)):
                self.err(path, "expected keyframes [[t, value], ...]"); return False
            return True
        if t == "camera":
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(q, list) and len(q) == 3 and all(self.num(x) for x in q) for q in v)):
                self.err(path, "camera is [[zoom, cx, cy], [zoom, cx, cy]] (cx, cy as 0..1)"); return False
            return True
        if t == "palette":
            if isinstance(v, str): return self.name(path, v, sorted(SP.FIGURE_PALETTES), "palette")
            if isinstance(v, dict):
                for k, c in v.items():
                    if k not in ("shadow", "body", "lit", "rim", "line"): self.name(f"{path}.{k}", k, ["shadow", "body", "lit", "rim", "line"], "palette key")
                    else: self.check(c, "color", f"{path}.{k}")
                return True
            self.err(path, "palette must be a name or an object"); return False
        if t.startswith("const:"):
            return v == t[6:] or self.err(path, f"expected {t[6:]!r}") or False
        if t.startswith("enum:"):
            vals = [int(x) if x.lstrip("-").isdigit() else x for x in t[5:].split(",")]
            return self.name(path, v, vals, "value")
        if t == "item": return self.item(v, path)
        if t == "character":
            if isinstance(v, dict) and v.get("kind") in CHAR_KINDS: return self.obj(v, "character_" + v["kind"], path)
            self.name(f"{path}.kind", v.get("kind") if isinstance(v, dict) else v, list(CHAR_KINDS), "character kind"); return False
        if t.startswith("map:"):
            if not isinstance(v, dict): self.err(path, f"expected an object {{name: ...}}, got {json.dumps(v)[:60]}"); return False
            for k, x in v.items(): self.check(x, t[4:], f"{path}.{k}")
            return True
        if t == "figpreset":
            return self.name(path, v, list(SP.FIGURE_PRESETS) + [k for k, d in self.chars.items() if isinstance(d, dict) and d.get("kind") == "figure"], "figure preset")
        if t == "puppettype":
            return self.name(path, v, list(SP.PUPPETS) + [k for k, d in self.chars.items() if isinstance(d, dict) and d.get("kind") == "puppet"], "puppet")
        if t == "creature":
            return self.name(path, v, sorted(CH.CREATURES) + [k for k, d in self.chars.items() if isinstance(d, dict) and d.get("kind") == "creature"], "creature")
        if t.startswith("list:"):
            if not isinstance(v, list): self.err(path, f"expected a list, got {json.dumps(v)[:60]}"); return False
            for i, x in enumerate(v): self.check(x, t[5:], f"{path}[{i}]")
            return True
        if t.startswith("obj:"): return self.obj(v, t[4:], path)
        raise KeyError(t)

    def obj(self, v, name, path):
        if not isinstance(v, dict): self.err(path, f"expected an object ({name}), got {json.dumps(v)[:60]}"); return False
        flds = FIELDS[name]
        for k in REQUIRED.get(name, []):
            if k not in v: self.err(f"{path}.{k}" if path else k, f"missing required field '{k}'")
        if name == "medium":
            if "color" in v: self.check(v["color"], "color", f"{path}.color")
            if "type" in v and self.check(v["type"], "medium", f"{path}.type"):
                ok = medium_params(v["type"])
                for k, x in v.items():
                    if k in ("type",): continue
                    if k == "color": self.check(x, "color", f"{path}.color"); continue
                    if k not in ok: self.name(f"{path}.{k}", k, sorted(ok) + ["color"], f"{v['type']} parameter")
                    else: self.check(x, "num", f"{path}.{k}")
            return True
        for k, x in v.items():
            p = f"{path}.{k}" if path else k
            if k not in flds:
                if name == "pose" and k in self.joints: continue          # a scene puppet's own part (checked per puppet later)
                self.name(p, k, sorted(flds), f"field for {name}"); continue
            if x is None: continue
            self.check(x, flds[k][0], p)
        return True

    def item(self, v, path):
        if isinstance(v, dict) and isinstance(v.get("type"), str) and v["type"] in ITEM_TYPES:
            return self.obj(v, "item_" + v["type"], path)
        self.name(f"{path}.type", v.get("type") if isinstance(v, dict) else v, ITEM_TYPES, "item type"); return False


def validate(S, base=".", strict=False, cue_ids=None):
    """-> {"ok": bool, "errors": [...], "warnings": [...]}. Never raises on a bad spec.
    cue_ids (v6.3): the cue ids a film gives this scene (for 'cue:ID' times); default: the scene's own cues"""
    try:
        S = SP.load(S)
    except Exception as e:
        return dict(ok=False, errors=[dict(level="error", path="", message=f"cannot parse: {e}")], warnings=[])
    imp_err = None
    if isinstance(S, dict) and S.get("import"):
        try: S = SP.with_imports(S, base)
        except Exception as e: imp_err = f"cannot import a character library: {e} (paths are relative to the scene file)"
    c = S.get("canvas", {}) if isinstance(S.get("canvas"), dict) else {}
    W, H = c.get("width", 1280), c.get("height", 720)
    V = _V(W, H, base, S.get("characters") if isinstance(S, dict) else None)
    if not isinstance(S, dict): V.err("", "a scene is a JSON object")
    else:
        V.obj(S, "scene", "")
        if imp_err: V.err("import", imp_err)
        try:
            _cue_refs(S, V, cue_ids)
            _semantics(S, V)
        except Exception as e:                      # malformed values already reported above
            if not any(x["level"] == "error" for x in V.out): V.err("", f"semantic check failed: {type(e).__name__}: {e}")
    errs = [e for e in V.out if e["level"] == "error"]; warns = [e for e in V.out if e["level"] == "warning"]
    return dict(ok=not errs and not (strict and warns), errors=errs, warnings=warns)


def _semantics(S, V):
    W, H, M = V.W, V.H, 60
    def inframe(path, x, y, what="point"):
        if V.num(x) and V.num(y) and not (-M <= x <= W + M and -M <= y <= H + M):
            V.warn(path, f"{what} ({x:.0f}, {y:.0f}) is outside the {W}x{H} frame (logical coordinates, origin top-left)")
    layers = {L.get("name") for L in S.get("layers", [])} | {"base"}
    names, seen = [], set()
    for i, ps in enumerate(S.get("passages", [])):
        p = f"passages[{i}]"
        if ps.get("layer"): layers.add(ps["layer"])
        n = ps.get("name")
        if n in seen: V.err(f"{p}.name", f"duplicate passage name {n!r}")
        for key in ("after", "with"):
            ref = ps.get(key)
            if ref is not None and ref not in seen:
                later = ref in [q.get("name") for q in S["passages"][i + 1:]]
                V.err(f"{p}.{key}", f"passage {ref!r} " + ("is defined later; passages may only refer back" if later else "does not exist"),
                      allowed=sorted(seen), **({"did_you_mean": difflib.get_close_matches(ref, sorted(seen), 1, 0.5)[0]}
                                               if difflib.get_close_matches(ref, sorted(seen), 1, 0.5) else {}))
        if ps.get("kind") == "figure":
            for k in ("x", "ground"):
                if k not in ps: V.err(f"{p}.{k}", f"a figure passage needs '{k}'")
            inframe(p, ps.get("x", 0), ps.get("ground", 0), "figure")
            if ps.get("items"): V.warn(f"{p}.items", "items are ignored in a figure passage")
        items = ps.get("items", [])
        if any(it.get("type") == "photo" for it in items) and len(items) > 1:
            V.err(f"{p}.items", "a 'photo' item must be alone in its passage")
        for j, it in enumerate(items):
            q = f"{p}.items[{j}]"
            for k, pt in enumerate(it.get("path") or []):
                if not it.get("frac") and isinstance(pt, list) and len(pt) == 2:
                    if not (-M <= pt[0] <= W + M and -M <= pt[1] <= H + M):
                        inframe(f"{q}.path[{k}]", pt[0], pt[1]); break
            for a, b in (("x", "y"),):
                if a in it and b in it and not it.get("frac"): inframe(q, it[a], it[b])
            if it.get("type") == "circle" and isinstance(it.get("center"), list): inframe(f"{q}.center", *it["center"])
            if it.get("layer") and it["layer"] not in layers: V.warn(f"{q}.layer", f"layer {it['layer']!r} is not declared in 'layers' (it will be created)")
        seen.add(n); names.append(n)
        for it in items:                            # a photo passage also names one passage per layer, and its lights
            if it.get("type") == "photo":
                for L in it.get("layers") or []:
                    if isinstance(L, dict) and "radius" in L: seen.add(f"{n}-r{L['radius']}"); names.append(f"{n}-r{L['radius']}")
                if it.get("lights", {"strength": 1.0}): seen.add(f"{n}-lights"); names.append(f"{n}-lights")
    allp = set(names)

    def refs(o, path):
        for key in ("after", "with"):
            if o.get(key) is not None and o[key] not in allp:
                dm = difflib.get_close_matches(str(o[key]), sorted(allp), 1, 0.5)
                V.err(f"{path}.{key}", f"passage {o[key]!r} does not exist", allowed=sorted(allp), **({"did_you_mean": dm[0]} if dm else {}))
        if "t1" in o and "t0" in o and V.num(o["t1"]) and V.num(o["t0"]) and o["t1"] <= o["t0"]:
            V.err(f"{path}.t1", f"t1 ({o['t1']}) must be after t0 ({o['t0']})")

    def layer_ok(path, L, allow_star=False):
        if allow_star and L == "*": return
        if L not in layers:
            dm = difflib.get_close_matches(str(L), sorted(layers), 1, 0.5)
            V.err(path, f"layer {L!r} does not exist", allowed=sorted(layers), **({"did_you_mean": dm[0]} if dm else {}))

    for key in ("fades", "opacity", "lights", "pools", "air", "twinkles", "flocks", "walkers", "text", "subtitles"):
        for i, o in enumerate(S.get(key, [])):
            if isinstance(o, dict): refs(o, f"{key}[{i}]")
    for i, f in enumerate(S.get("fades", [])):
        if "layer" in f: layer_ok(f"fades[{i}].layer", f["layer"], True)
        tg = f.get("passage"); tg = tg if isinstance(tg, list) else ([tg] if tg else [])
        for n in tg:
            if n not in allp: V.err(f"fades[{i}].passage", f"passage {n!r} does not exist", allowed=sorted(allp))
        if not ("t0" in f or "after" in f or "with" in f): V.err(f"fades[{i}]", "a fade needs 't0' or 'after'")
    for i, o in enumerate(S.get("opacity", [])):
        if "layer" in o: layer_ok(f"opacity[{i}].layer", o["layer"])
    for i, L in enumerate(S.get("layers", [])):
        for j, m in enumerate(L.get("move", [])): refs(m, f"layers[{i}].move[{j}]")
    for i, Lt in enumerate(S.get("lights", [])):
        inframe(f"lights[{i}]", Lt.get("x", 0), Lt.get("y", 0), "light")
        for c in Lt.get("casters") or []: layer_ok(f"lights[{i}].casters", c)
        if Lt.get("casters") and Lt.get("ground") is None: V.warn(f"lights[{i}].ground", "casters need 'ground' (the ground line y) to throw shadows")
    texts = [(f"text[{i}]", t) for i, t in enumerate(S.get("text", []))] + [(f"subtitles[{i}]", dict(t, style="subtitle")) for i, t in enumerate(S.get("subtitles", []))]
    subs = []
    for path, t in texts:
        if not ("t0" in t or "after" in t or "with" in t): V.err(path, "text needs 't0' (or 'after'/'with')")
        if not ("t1" in t or "dur" in t): V.warn(path, "no 't1' or 'dur': the text holds for 3 s")
        if "x" in t and "y" in t: inframe(path, t["x"], t["y"], "text anchor")
        if t.get("style") == "subtitle" and V.num(t.get("t0")):
            subs.append((t["t0"], t.get("t1", t["t0"] + t.get("dur", 3.0)), t.get("y", H - 38), path, t.get("fade_out", 0.6)))
        st = dict(SP.TEXT_STYLES.get(t.get("style", "plain"), {})); st.update(t)
        if isinstance(st.get("text"), str) and V.num(st.get("size", 30)):
            est = len(st["text"]) * st.get("size", 30) * 0.5 + st.get("tracking", 0) * len(st["text"])
            if est > W * 0.95: V.warn(path, f"text is ~{est:.0f} px wide at size {st.get('size', 30)}: wider than the frame; split it or reduce size")
    subs.sort()
    for a, b in zip(subs, subs[1:]):
        if abs(a[2] - b[2]) < 30 and b[0] < a[1] + a[4]:
            V.warn(b[3], f"subtitle overlaps {a[3]} ({a[0]}-{a[1]} s, fading out until {a[1] + a[4]:.1f} s); start it at >= {a[1] + a[4]:.1f}")
    St = S.get("stage")
    if isinstance(St, dict):
        if St.get("mode") == "window" and not St.get("mask") and not St.get("rect"):
            V.warn("stage", "a window stage usually needs 'rect' and 'mask' (the opening it fills)")
        paper = S.get("canvas", {}).get("paper")
        if St.get("mode", "full") == "full" and isinstance(paper, list) and sum(paper) > 120:
            V.warn("canvas.paper", "full-frame stage: the painting is screen-blended over the cloth; use a black paper [0, 0, 0]")
        for i, P in enumerate(St.get("puppets", [])):
            ks = P.get("keys") or []
            ts = [k.get("t") for k in ks if isinstance(k, dict)]
            if ts and ts != sorted(ts): V.err(f"stage.puppets[{i}].keys", "keys must be in time order")
            if ks and isinstance(ks[0], dict):
                for k in ("x", "y"):
                    if k not in ks[0]: V.err(f"stage.puppets[{i}].keys[0].{k}", f"the first key must set '{k}' (feet position)")
                xs = [k.get("x") for k in ks if isinstance(k, dict) and V.num(k.get("x"))] + [w.get("to") for w in P.get("walk") or [] if isinstance(w, dict) and V.num(w.get("to"))]
                ent = any(-M <= x <= W + M for x in xs)                      # an entrance from the wings is fine
                if V.num(ks[0].get("x")) and V.num(ks[0].get("y")) and not ent: inframe(f"stage.puppets[{i}].keys[0]", ks[0]["x"], ks[0]["y"], "puppet feet")
    au = S.get("audio")
    if isinstance(au, dict):
        cues = au.get("narration") or []
        for a, b in zip(cues, cues[1:]):
            if V.num(a.get("t")) and V.num(b.get("t")) and b["t"] < a["t"]: V.warn("audio.narration", "cues are not in time order")
    _characters(S, V)
    if isinstance(S.get("audio"), dict): _score(S["audio"], V)
    dur = S.get("render", {}).get("duration")
    if V.num(dur):
        for path, t in texts:
            if V.num(t.get("t1")) and t["t1"] > dur: V.warn(f"{path}.t1", f"ends at {t['t1']} s, after render.duration {dur} s")


def _cue_refs(S, V, cue_ids):
    """v6.3: every 'cue:ID' time names a cue this scene can see; narration timing sanity"""
    from . import timing as TM
    au = S.get("audio") if isinstance(S.get("audio"), dict) else {}
    own = [q for q in au.get("narration", []) or [] if isinstance(q, dict)]
    ids = set(cue_ids) if cue_ids is not None else {q.get("id") for q in own if q.get("id")}
    for path, v in TM.refs_in(S):
        r = TM.parse_ref(v)
        if r and r[0] not in ids:
            V.err(path, f"time {v!r}: no cue {r[0]!r} " + ("in the film's cues for this scene" if cue_ids is not None else "in this scene's audio.narration"),
                  allowed=sorted(ids), **_dm(r[0], sorted(ids)))
    narr = TM.timing_opts(S.get("timing")) is not None
    if S.get("timing") is not None and not narr: V.err("timing", "timing must be \"narration\" or {\"mode\": \"narration\", \"pad\", \"lead\", \"tail\", \"lang\"}")
    if narr and V.num((S.get("render") or {}).get("duration")):
        V.warn("render.duration", "ignored under narration timing: the voiced lines set the scene length")
    for i, q in enumerate(own):
        if not narr and q.get("t") is None and cue_ids is None: V.err(f"audio.narration[{i}].t", "missing 't' (or set \"timing\": \"narration\")")
        for lg, v in (q.get("langs") or {}).items() if isinstance(q.get("langs"), dict) else []:
            if not isinstance(v, dict) or not v.get("text"): V.err(f"audio.narration[{i}].langs.{lg}", "a language variant needs 'text'")


def _dm(v, allowed):
    m = difflib.get_close_matches(str(v), [str(a) for a in allowed], 1, 0.5)
    return {"did_you_mean": m[0]} if m else {}


def _characters(S, V):
    """v6.2: scene-defined characters: kinds, part trees, shapes, and every use of them"""
    raw = S.get("characters") or {}
    if not isinstance(raw, dict): return
    chars = {}
    for cn, d in raw.items():
        if not isinstance(d, dict): continue
        par = d.get("extends")
        if par is not None and par not in raw:
            V.err(f"characters.{cn}.extends", f"{par!r} is not a character of this scene", allowed=sorted(raw), **_dm(par, raw)); continue
        if par is not None and isinstance(raw.get(par), dict) and raw[par].get("kind") != d.get("kind"):
            V.err(f"characters.{cn}.extends", f"{cn!r} is a {d.get('kind')} but {par!r} is a {raw[par].get('kind')}")
        try: chars[cn] = CH.resolve(raw, cn)
        except ValueError as e: V.err(f"characters.{cn}.extends", str(e))
    for cn, d in chars.items():
        if not isinstance(d, dict): continue
        path = f"characters.{cn}"
        if cn in SP.PUPPETS or cn in SP.FIGURE_PRESETS or cn in CH.CREATURES:
            V.warn(path, f"character {cn!r} hides the built-in of the same name")
        k = d.get("kind")
        if k == "puppet":
            known = [n for n in CH.puppet_parts(dict(d, parts=[])) if n]
            if not d.get("base") and not d.get("parts"): V.err(path, "a puppet needs a 'base' (person, boy, father, yama) or 'parts'")
            rd = raw.get(cn, {})
            try: parent = CH.resolve(raw, rd["extends"]) if rd.get("extends") else None
            except ValueError: parent = None
            can = [n for n in CH.puppet_parts(dict(d, parts=[], remove=[])) if n] + [x.get("name") for x in (parent or {}).get("parts", []) if isinstance(x, dict)]
            for r in rd.get("remove", []) or []:
                if r not in can: V.err(f"{path}.remove", f"no part {r!r} to remove", allowed=can, **_dm(r, can))
            for i, h in enumerate(d.get("parts", []) or []):
                if not isinstance(h, dict): continue
                q = f"{path}.parts[{i}]"
                if not any(x in h for x in ("poly", "capsule", "ellipse", "copy")): V.err(q, "a hide needs a shape: 'poly', 'capsule', 'ellipse' or 'copy'")
                if isinstance(h.get("copy"), str):
                    who, _, part = h["copy"].partition(".")
                    if who not in SP.PUPPETS: V.err(f"{q}.copy", f"no built-in puppet {who!r}", allowed=list(SP.PUPPETS), **_dm(who, SP.PUPPETS))
                    else:
                        bp = [n for n in CH.puppet_parts({"base": who}) if n]
                        if part not in bp: V.err(f"{q}.copy", f"{who} has no part {part!r}", allowed=bp, **_dm(part, bp))
                par = h.get("parent")
                if par is not None and par not in known:
                    later = par in [x.get("name") for x in d["parts"][i + 1:] if isinstance(x, dict)]
                    V.err(f"{q}.parent", f"parent {par!r} " + ("is defined later: list a part after its parent" if later else "is not a part of this puppet"),
                          allowed=list(known), **_dm(par, known))
                for key in ("before", "after"):
                    if h.get(key) is not None and h[key] not in known: V.err(f"{q}.{key}", f"no part {h[key]!r} to draw {key}", allowed=list(known), **_dm(h[key], known))
                if h.get("name") in known: V.err(f"{q}.name", f"part {h['name']!r} already exists (use 'remove' to replace a built-in part)")
                known.append(h.get("name"))
        elif k == "figure":
            names = []
            for i, fp in enumerate(d.get("parts") or []):
                if not isinstance(fp, dict): continue
                q = f"{path}.parts[{i}]"
                sh = fp.get("shape") or ("capsule" if "a" in fp else ("ellipse" if "rx" in fp else ("poly" if "poly" in fp else None)))
                need = {"capsule": ("a", "b"), "ellipse": ("rx", "ry"), "poly": ("poly",)}.get(sh)
                if need is None: V.err(q, "a figure part needs a shape: capsule (a, b, r), ellipse (c, rx, ry) or poly")
                else:
                    for f in need:
                        if f not in fp: V.err(f"{q}.{f}", f"a {sh} part needs '{f}'")
                if fp.get("parent") is not None and fp["parent"] not in names:
                    V.err(f"{q}.parent", f"parent {fp['parent']!r} is not a part defined before this one", allowed=names, **_dm(fp["parent"], names))
                if fp.get("name"): names.append(fp["name"])
            for j in (d.get("walk") or {}) if isinstance(d.get("walk"), dict) else []:
                if j not in names: V.err(f"{path}.walk.{j}", f"walk names part {j!r}, which this figure does not have", allowed=names, **_dm(j, names))
        elif k == "creature":
            groups = dict(CH.CREATURES[d["base"]]["groups"]) if d.get("base") in CH.CREATURES else {}
            groups.update(d.get("groups") or {})
            if not d.get("base") and not d.get("strokes"): V.err(path, "a creature needs 'strokes' (or a 'base' preset)")
            for i, st in enumerate(d.get("strokes") or []):
                if not isinstance(st, dict): continue
                if "path" not in st and "circle" not in st: V.err(f"{path}.strokes[{i}]", "a creature stroke needs 'path' or 'circle'")
                if st.get("group") and st["group"] not in groups:
                    V.err(f"{path}.strokes[{i}].group", f"group {st['group']!r} has no pivot in 'groups'", allowed=sorted(groups), **_dm(st["group"], groups))
    # uses
    def kind_of(n): return chars.get(n, {}).get("kind") if isinstance(chars.get(n), dict) else None
    for i, ps in enumerate(S.get("passages", [])):
        for j, it in enumerate(ps.get("items", []) or []):
            if isinstance(it, dict) and it.get("type") == "creature" and isinstance(it.get("preset"), str):
                pre = it["preset"]
                try: d = CH.creature_def(pre, {k2: v for k2, v in chars.items() if kind_of(k2) == "creature"})
                except Exception: continue
                q = f"passages[{i}].items[{j}]"
                if isinstance(it.get("pose"), str) and it["pose"] not in d.get("poses", {}):
                    V.err(f"{q}.pose", f"{pre} has no pose {it['pose']!r}", allowed=sorted(d.get("poses", {})), **_dm(it["pose"], d.get("poses", {})))
                if it.get("variant") and it["variant"] not in (d.get("variants") or []):
                    V.err(f"{q}.variant", f"{pre} has no variant {it['variant']!r}", allowed=d.get("variants") or [], **_dm(it["variant"], d.get("variants") or []))
                if isinstance(it.get("pose"), dict):
                    for g in it["pose"]:
                        if g not in d.get("groups", {}): V.err(f"{q}.pose.{g}", f"{pre} has no group {g!r}", allowed=sorted(d.get("groups", {})), **_dm(g, d.get("groups", {})))
    for i, w in enumerate(S.get("walkers", [])):
        c = w.get("character")
        if c is not None and kind_of(c) != "figure":
            figs = [k2 for k2 in chars if kind_of(k2) == "figure"]
            V.err(f"walkers[{i}].character", f"{c!r} is not a figure character", allowed=figs, **_dm(c, figs))
    St = S.get("stage") if isinstance(S.get("stage"), dict) else {}
    for i, P in enumerate(St.get("puppets", []) or []):
        if not isinstance(P, dict) or kind_of(P.get("type")) != "puppet": continue
        parts = [n for n in CH.puppet_parts(chars[P["type"]]) if n]
        ok = set(parts) | set(SP.POSE_FIELDS) | {"t", "ease", "flip"}
        for j, kk in enumerate(P.get("keys") or []):
            for f in kk if isinstance(kk, dict) else []:
                if f not in ok:
                    V.err(f"stage.puppets[{i}].keys[{j}].{f}", f"{P['type']} has no part {f!r}", allowed=sorted(parts), **_dm(f, parts))


def _score(au, V):
    """v6.2: audio.score keys and shapes"""
    from . import score as SC
    sc = au.get("score") if isinstance(au, dict) else None
    if sc is None: return
    if not isinstance(sc, dict): V.err("audio.score", "score must be an object"); return
    for k, v in sc.items():
        if k not in SC.FIELDS: V.err(f"audio.score.{k}", f"unknown score part {k!r}", allowed=list(SC.FIELDS), **_dm(k, SC.FIELDS)); continue
        from . import timing as TM
        if k in ("drone", "wind", "rain", "birds"):
            if isinstance(v, list) and all(isinstance(q, list) and len(q) == 2 and (V.num(q[0]) or TM.parse_ref(q[0])) and V.num(q[1]) for q in v): continue
            V.check(v, "keys", f"audio.score.{k}")
        if k == "tonic":
            try: SC.hz(v)
            except ValueError as e: V.err("audio.score.tonic", str(e))
        if k in ("bells", "drops", "veena", "conch"):
            if not isinstance(v, list): V.err(f"audio.score.{k}", "expected a list of times or {t: ...} objects"); continue
            for i, x in enumerate(v):
                ok_t = lambda t: V.num(t) or TM.parse_ref(t) is not None
                if not (ok_t(x) or (isinstance(x, dict) and ok_t(x.get("t")))): V.err(f"audio.score.{k}[{i}]", "each needs a time: a number, 'cue:ID+s', or {\"t\": ..., ...}")
