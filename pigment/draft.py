"""
pigment.draft (v6.3): a story -> a first film, locally, with no cloud model.

    python -m pigment draft story.txt -o scenes/gajendra/ [--llm-cmd "my-local-model --json"] [--force]

Input: a plain story (one sentence per narration line works best; a first line "# Title" names the film) or a beats
file (JSON, schema below). Output: <dir>/<name>.json (a film with narration timing, captions and a procedural score)
plus one scene file per setting, each painted in the luminous template look from the catalog: skies by the hour,
water / hills / trees by the setting, creatures and figures by keyword, divine light as glow, a Devanagari line as
calligraphy. Every visual is placed on the cue that mentions it ("start": "cue:c03"), so the film retimes itself when
the lines are voiced. The draft validates and renders; it is a starting point for an AI or a human to refine through
the scene files and the CLI.

How the heuristic reads a story: sentences -> beats; each beat gets a setting, time of day, season, subjects (from the
keyword tables below), actions (seize, struggle, leave, pray, arrive, free, dawn...) and a story state carried from beat
to beat (who is present). Beats go into scenes at a change of setting, at a turn ("suddenly", "at last", "and the Lord
came") or after three beats.

--llm-cmd CMD: the story is piped to CMD's stdin; it must print beats JSON on stdout (any local model, or an agent
tool, can do the reading); the result is checked against the schema and then drafted exactly like a beats file.

BEATS SCHEMA (a beats file, or what --llm-cmd prints):
  {"title": "Gajendra Moksha", "lang": "en",
   "beats": [{"text": "There Gajendra came to bathe with his herd.",      # the narration line (required)
              "setting": "lake",            # one of SETTINGS (default: inferred, else the previous beat's)
              "time": "night",              # dawn | day | dusk | night
              "season": null,               # rain | winter | spring | seasons (a sweep through them)
              "subjects": ["elephant", "herd"],          # catalog subjects (see SUBJECTS)
              "actions": ["bathe"],         # see ACTIONS
              "langs": {"hi": {"text": "..."}},          # optional translations (cue variants)
              "lang": "sa", "translit": "...", "gloss": "...",   # optional: a line in another language
              "speaker": null, "new_scene": false}]}
"""
import json, os, random, re, shlex, subprocess, zlib

SETTINGS = {
    "lake": ["lake", "pond", "pool", "lotus", "lotuses", "bathe", "bathing", "waters"],
    "mountain": ["mountain", "peak", "hill", "trikuta", "himalaya", "slopes"],
    "forest": ["forest", "jungle", "woods", "grove"],
    "palace": ["palace", "throne", "court", "king's hall"],
    "river": ["river", "ganga", "stream", "bank"],
    "sky": ["sky", "stars", "heaven", "heavens", "pole star"],
    "sea": ["ocean", "sea", "waves"],
    "village": ["village", "hut", "home"],
}
SUBJECTS = {   # keyword -> subject; each subject has a painter in _paint_subject
    "elephant": ["elephant", "gajendra", "gajaraja", "tusker"], "herd": ["herd", "elephants", "his companions"],
    "crocodile": ["crocodile", "makara", "grahi"], "lotus": ["lotus", "lotuses"], "garuda": ["garuda", "eagle"],
    "lord": ["lord", "vishnu", "narayana", "hari", "god"], "discus": ["discus", "chakra", "sudarshana"], "conch": ["conch", "shankha"],
    "gandharva": ["gandharva", "celestial"], "deer": ["deer", "stag"], "peacock": ["peacock"], "birds": ["bird", "birds"],
    "sage": ["sage", "rishi", "hermit", "narada"], "boy": ["boy", "child", "prince"], "king": ["king", "queen", "emperor"],
    "tree": ["tree", "trees"], "sun": ["sun", "sunrise"], "moon": ["moon"], "stars": ["star", "stars"],
}
ACTIONS = {
    "bathe": ["bathe", "bathing", "bathed", "splash", "play"], "seize": ["seized", "seize", "grabbed", "caught", "gripped", "bit"],
    "struggle": ["struggle", "struggled", "fought", "pulled", "thrash"], "leave": ["left him", "turned away", "abandoned", "went away", "left"],
    "pray": ["prayed", "pray", "prayer", "bowed", "called"], "lift": ["lifted", "raised", "held up"], "arrive": ["came", "arrived", "appeared", "descended"],
    "free": ["freed", "set free", "released", "liberated", "free"], "rise": ["rose", "rises", "ascended"], "dawn": ["dawn", "sunrise", "morning"],
    "years": ["years", "seasons", "thousand"],
}
TIMES = {"dawn": ["dawn", "sunrise", "morning"], "dusk": ["dusk", "evening", "sunset"], "night": ["night", "dark", "moon", "stars"], "day": ["noon", "day"]}
SEASONS = {"seasons": ["seasons", "years"], "rain": ["rain", "monsoon", "storm"], "winter": ["winter", "snow"], "spring": ["spring"]}
TURNS = ["suddenly", "at last", "one day", "then the lord", "and the lord", "finally", "long ago", "and dawn", "but then"]
SKY = {"night": [[10, 12, 32], [24, 22, 58], [58, 40, 84]], "dawn": [[30, 34, 80], [120, 90, 140], [255, 178, 128]],
       "dusk": [[20, 18, 50], [90, 50, 90], [230, 130, 90]], "day": [[40, 60, 120], [90, 120, 180], [180, 190, 220]]}
SCHEMA = {"type": "object", "required": ["beats"], "properties": {"title": {"type": "string"}, "lang": {"type": "string"},
          "beats": {"type": "array", "minItems": 1, "items": {"type": "object", "required": ["text"], "properties": {
              "text": {"type": "string"}, "setting": {"enum": sorted(SETTINGS) + [None]}, "time": {"enum": sorted(SKY) + [None]},
              "season": {"enum": sorted(SEASONS) + [None]}, "subjects": {"type": "array", "items": {"enum": sorted(SUBJECTS)}},
              "actions": {"type": "array", "items": {"enum": sorted(ACTIONS)}}, "langs": {"type": "object"}, "lang": {"type": "string"},
              "translit": {"type": "string"}, "gloss": {"type": "string"}, "speaker": {"type": ["string", "null"]}, "new_scene": {"type": "boolean"}}}}}}


class DraftError(ValueError):
    pass


# ------------------------------------------------------------------ Devanagari -> IAST (captions for Sanskrit lines)
_V = {"अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ऋ": "ṛ", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au"}
_M = {"ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "ṛ", "े": "e", "ै": "ai", "ो": "o", "ौ": "au"}
_C = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
              "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h".split()))


def translit(s):
    """IAST transliteration of Devanagari (enough for mantras: ॐ नमो भगवते -> oṃ namo bhagavate)"""
    out, i = [], 0
    while i < len(s):
        ch = s[i]; nx = s[i + 1] if i + 1 < len(s) else ""
        if ch == "ॐ": out.append("oṃ")
        elif ch in _C:
            out.append(_C[ch])
            if nx == "्": i += 1
            elif nx in _M: out.append(_M[nx]); i += 1
            else: out.append("a")
        elif ch in _V: out.append(_V[ch])
        elif ch == "ं": out.append("ṃ")
        elif ch == "ः": out.append("ḥ")
        elif ch in "।॥": out.append("|")
        else: out.append(ch)
        i += 1
    return re.sub(r"a(?=\s|$)", "a", "".join(out))


# ------------------------------------------------------------------ reading a story
def _has(t, words): return any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t) for w in words)


def sentences(txt):
    txt = re.sub(r"\s+", " ", txt).strip()
    parts = re.split(r"(?<=[.!?।])\s+(?=[A-Z\u0900-\u097F\"'])", txt)
    out = []
    for p in parts:
        p = p.strip()
        if not p: continue
        if out and len(p.split()) <= 3 and not re.search(r"[\u0900-\u097F]", p): out[-1] += " " + p   # tiny fragments join the line before
        else: out.append(p)
    return out


def read_story(path):
    raw = open(path, encoding="utf-8").read()
    if path.lower().endswith(".json") or raw.lstrip().startswith("{"):
        return check_beats(json.loads(raw))
    lines = raw.strip().splitlines(); title = None
    if lines and (lines[0].startswith("#") or (len(lines[0].split()) <= 6 and not lines[0].rstrip().endswith((".", "!", "?")))):
        title = lines[0].lstrip("# ").strip(); lines = lines[1:]
    beats = []
    for para in "\n".join(lines).split("\n"):
        for s in sentences(para): beats.append({"text": s})
    return dict(title=title or os.path.splitext(os.path.basename(path))[0].replace("_", " ").title(), beats=beats)


def check_beats(B):
    try:
        import jsonschema
        jsonschema.validate(B, SCHEMA)
    except ImportError:
        if not isinstance(B, dict) or not isinstance(B.get("beats"), list) or not B["beats"] or not all(isinstance(b, dict) and b.get("text") for b in B["beats"]):
            raise DraftError("beats JSON must be {\"beats\": [{\"text\": ...}, ...]} (see `pigment draft --help` / pigment/draft.py for the schema)")
    except Exception as e:
        raise DraftError(f"beats JSON does not match the schema: {getattr(e, 'message', e)} (at {list(getattr(e, 'absolute_path', []))})")
    return B


def from_llm(cmd, story_path):
    r = subprocess.run(shlex.split(cmd), input=open(story_path, encoding="utf-8").read(), capture_output=True, text=True, timeout=900)
    if r.returncode != 0: raise DraftError(f"--llm-cmd exited {r.returncode}: {r.stderr[-400:]}")
    m = re.search(r"\{.*\}", r.stdout, re.S)
    if not m: raise DraftError(f"--llm-cmd printed no JSON object: {r.stdout[:300]!r}")
    try: return check_beats(json.loads(m.group(0)))
    except json.JSONDecodeError as e: raise DraftError(f"--llm-cmd printed invalid JSON: {e}")


def analyse(B):
    """fill every beat's setting, time, season, subjects, actions; carry the story state"""
    prev_setting, prev_time = None, "night"; present = set()
    for k, b in enumerate(B["beats"]):
        t = b["text"].lower()
        t = re.sub(r"\b(king|queen|lord) of the (\w+)", r"\2", t)     # "king of the elephants" names the elephant, not a king
        deva = bool(re.search(r"[\u0900-\u097F]", b["text"]))
        if deva and not b.get("lang"): b["lang"] = "sa"
        if b.get("lang") == "sa" and not b.get("translit"): b["translit"] = translit(b["text"])
        b.setdefault("setting", next((s for s, w in SETTINGS.items() if _has(t, w)), None) or prev_setting or "lake")
        b.setdefault("time", next((s for s, w in TIMES.items() if _has(t, w)), None) or prev_time)
        b.setdefault("season", next((s for s, w in SEASONS.items() if _has(t, w)), None))
        b.setdefault("subjects", [s for s, w in SUBJECTS.items() if _has(t, w)])
        b.setdefault("actions", [a for a, w in ACTIONS.items() if _has(t, w)])
        if "herd" in b["subjects"] and "elephant" not in b["subjects"] and ("elephant" in present or k == 0): b["subjects"].append("elephant")
        if any(w in t for w in (" he ", "his ", " him")) and "elephant" in present and "elephant" not in b["subjects"]: b["subjects"].append("elephant")
        if "pray" in b["actions"] and "lotus" in b["subjects"]: b["actions"].append("lift")
        if deva: b["actions"].append("mantra")
        # state: who is in the picture when this line is spoken
        if prev_setting and b["setting"] != prev_setting: present.clear()      # a new place: the cast re-enters when it is named
        before = set(present)
        present |= set(s for s in b["subjects"] if s not in ("sun", "moon", "tree", "stars"))
        if "leave" in b["actions"]: present.discard("herd")
        if "free" in b["actions"] and "crocodile" in b["subjects"]: present.discard("crocodile"); present.add("gandharva")
        if "dawn" in b["actions"]: present -= {"lord", "discus", "garuda", "gandharva", "crocodile"}
        b["_before"], b["_after"] = sorted(before), sorted(present)
        prev_setting, prev_time = b["setting"], b["time"]
    return B


def group(B, max_beats=3):
    scenes, cur = [], []
    for b in B["beats"]:
        t = b["text"].lower().strip()
        turn = any(t.startswith(w) or (" " + w) in t[:24] for w in TURNS)
        if cur and (b.get("new_scene") or b["setting"] != cur[-1]["setting"] or len(cur) >= max_beats or (turn and len(cur) >= 2)):
            scenes.append(cur); cur = []
        cur.append(b)
    if cur: scenes.append(cur)
    return scenes


# ------------------------------------------------------------------ painting a scene (luminous template)
GOLD, LEAF, PINK, LIGHT = "GOLD", [120, 200, 170], [255, 170, 200], [236, 240, 255]
HORIZON = 480


def _lum(c, g=0.06, op=None):
    m = {"type": "Luminous", "color": c, "glow": g}
    if op is not None: m["opacity"] = op
    return m


# ---- variety: everything below is drawn from the story's title, so one story always drafts the same way and two
# stories never share a skyline, a layout, a camera move or a key
def _rng(title, k=0): return random.Random(zlib.crc32((title or "").encode("utf-8")) * 31 + k)
ACCENTS = [GOLD, [255, 190, 150], [170, 220, 255], [200, 240, 190], [240, 180, 230]]
TONICS = ["C#3", "D3", "E3", "A2", "B2", "G2"]
GROUND = {"forest": [[18, 36, 30], [5, 10, 8]], "village": [[48, 32, 24], [12, 8, 6]], "palace": [[44, 30, 46], [10, 6, 12]],
          "mountain": [[30, 34, 52], [6, 7, 14]], "sky": [[16, 16, 40], [6, 6, 14]]}
WATER = {"night": [[30, 30, 70], [8, 9, 24]], "dawn": [[120, 90, 120], [20, 18, 40]], "dusk": [[90, 50, 80], [14, 10, 28]], "day": [[60, 90, 140], [12, 20, 44]]}


def _line(path, col, op=0.7, smooth=8, size=0.9):
    it = {"type": "stroke", "path": [[round(x), round(y)] for x, y in path], "brush": "Rigger", "size": size, "medium": _lum(col, 0.04, op), "speed": 900}
    if smooth: it["smooth"] = smooth
    return it


def _ridge(R, lo, hi, n):
    return [[-30 + i * 1340 / (n - 1), HORIZON - (2 if i in (0, n - 1) else R.randint(lo, hi))] for i in range(n)]


def _skyline(setting, R):
    """the far shapes of a place: (items, layer hands)"""
    if setting == "mountain":
        return [_line(_ridge(R, 90, 270, R.randint(7, 10)), [150, 140, 220], smooth=3), _line(_ridge(R, 30, 110, R.randint(6, 9)), [110, 120, 190], 0.5)]
    if setting == "lake": return [_line(_ridge(R, 30, 150, R.randint(6, 10)), [150, 140, 220])]
    if setting == "river": return [_line(_ridge(R, 8, 46, R.randint(5, 8)), [130, 150, 200], 0.6)]
    if setting == "sea": return [_line([[-30, HORIZON], [1310, HORIZON]], [150, 170, 230], 0.5, smooth=0)]
    if setting == "forest":
        n = R.randint(3, 5); xs = sorted(R.sample(range(90, 1200, 110), n))
        return [{"type": "tree", "base": [x, HORIZON + R.randint(20, 44)], "crown": [x + R.randint(-20, 20), R.randint(200, 290), R.randint(90, 170), R.randint(80, 130)],
                 "n_leaves": R.randint(180, 320)} for x in xs]
    if setting == "village":
        out = []
        for x in sorted(R.sample(range(120, 1100, 190), R.randint(2, 4))):
            w, h, r, y = R.randint(90, 150), R.randint(46, 70), R.randint(34, 60), HORIZON + R.randint(6, 26)
            out.append(_line([[x, y], [x, y - h], [x + w / 2, y - h - r], [x + w, y - h], [x + w, y]], [230, 190, 140], 0.75, smooth=0))
            out.append({"type": "glow", "center": [round(x + w / 2), round(y - h / 2)], "r": 12, "profile": "soft", "color": [255, 190, 110], "intensity": 0.35, "dur": 1.5})
        return out
    if setting == "palace":
        x, w, h, y = R.randint(300, 620), R.randint(300, 420), R.randint(110, 160), HORIZON + 14
        dome = [[x + w / 2 + w * 0.28 * c, y - h - w * 0.34 * s_] for c, s_ in ((-1, 0), (-0.86, 0.6), (-0.45, 0.95), (0, 1.12), (0.45, 0.95), (0.86, 0.6), (1, 0))]
        out = [_line([[x, y], [x, y - h]] + dome + [[x + w, y - h], [x + w, y]], [240, 210, 160], 0.8, smooth=0)]
        for i in range(1, 6):
            px = x + w * i / 6
            out.append(_line([[px, y], [px, y - h + 12]], [200, 170, 210], 0.5, smooth=0))
        for tx in (x - R.randint(60, 110), x + w + R.randint(30, 80)):
            out.append(_line([[tx, y], [tx, y - h * 1.3], [tx + 15, y - h * 1.3 - 34], [tx + 30, y - h * 1.3], [tx + 30, y]], [240, 210, 160], 0.7, smooth=0))
        return out
    return []


def _setting_passages(setting, time, k, R=None, RL=None):
    R = R or random.Random(k)
    sky = SKY.get(time, SKY["night"])
    P = [{"name": "sky", "start": 0.0, "items": [{"type": "gradient", "rect": [-40, -30, 1320, HORIZON + 6], "colors": sky, "curve": 1.5, "dur": 1.2}]}]
    if setting in ("lake", "river", "sea"):
        P.append({"name": "water", "start": 0.4, "items": [{"type": "water", "rect": [-40, HORIZON, 1320, 760], "lines": R.randint(22, 38), "dur": 1.0,
                                                            "colors": WATER.get(time, WATER["night"])}]})
    else:
        g = GROUND.get(setting, [[26, 22, 40], [6, 6, 12]])
        if time in ("day", "dawn"): g = [[min(255, int(v * 1.6)) for v in c] for c in g]
        P.append({"name": "earth", "start": 0.4, "items": [{"type": "gradient", "rect": [-40, HORIZON, 1320, 760], "colors": g, "dur": 0.9}]})
    if time in ("night", "dusk") or setting == "sky":
        n = R.randint(180, 260) if setting == "sky" else (R.randint(70, 160) if time == "night" else R.randint(14, 30))
        P.append({"name": "stars", "start": 0.6, "hands": 30, "travel": 9000, "items": [
            {"type": "stars", "n": n, "region": [0, 0, 1280, 440 if setting == "sky" else R.randint(220, 340)], "size": [0.6, 1.6], "twinkle_every": R.randint(5, 9)}]})
    far = _skyline(setting, RL or R)                     # RL: one skyline per place, so a place keeps its hills from scene to scene
    if far: P.append({"name": "far", "start": 0.8, "hands": 2, "layer": "far", "items": far})
    return P


def _subject_items(subj, b, x0, phase, col=GOLD, sky=False, R=None):
    """items for one subject as this beat shows it; phase: 'enter' (drawn on the cue) or 'there' (at the scene start)"""
    acts = b["actions"]; pose = None
    if subj == "elephant":
        pose = "pray" if ("pray" in acts or "mantra" in acts) else ("strain" if ("seize" in acts or "struggle" in acts or "years" in acts) else
                                                                    ("raise" if "lift" in acts else ("bathe" if "bathe" in acts else "stand")))
        var = "lotus" if ("lift" in acts or pose == "pray") else "plain"
        return "gajendra", [{"type": "creature", "preset": "elephant", "x": 430, "y": HORIZON + 26, "scale": 1.15, "pose": pose, "variant": var,
                             "color": GOLD, "accent": PINK}]
    if subj == "herd":
        return "herd", [{"type": "creature", "preset": "elephant", "x": 820, "y": HORIZON + 10, "scale": 0.62, "pose": "bathe", "color": [220, 190, 130],
                         "glow": 0.04, "repeat": {"n": 3, "dx": 150, "dy": -6, "scale": 0.92}}]
    if subj == "crocodile":
        return "makara", [{"type": "creature", "preset": "crocodile", "x": 300, "y": HORIZON + 34, "scale": 0.95, "facing": 1,
                           "pose": "thrash" if "struggle" in acts or "years" in acts else "bite", "color": [140, 200, 170], "accent": [220, 255, 220]}]
    if subj == "lotus":
        return "lotus", [{"type": "creature", "preset": "lotus", "x": 640, "y": 600, "variant": "bloom", "color": LEAF, "accent": PINK,
                          "repeat": {"n": 5, "dx": 160, "dy": 14, "scale": 0.92}},
                         {"type": "creature", "preset": "lotus", "x": 120, "y": 640, "variant": "pad", "color": LEAF, "repeat": {"n": 3, "dx": 210, "dy": -20}}]
    if subj == "lord":
        return "divine", [{"type": "glow", "center": [860, 180], "r": 70, "profile": "soft", "color": [255, 230, 190], "intensity": 0.6, "reach": 3.4, "dur": 2.4},
                          {"type": "glow", "center": [860, 180], "r": 170, "profile": "gauss", "color": [170, 160, 255], "intensity": 0.12, "reach": 2.2, "dur": 3.0}]
    if subj == "discus":
        return "chakra", [{"type": "circle", "center": [860, 180], "r": 34, "brush": "Rigger", "size": 1.2, "medium": _lum(GOLD, 0.12), "speed": 300},
                          {"type": "circle", "center": [860, 180], "r": 6, "brush": "Rigger", "size": 1.0, "medium": _lum("WHITE", 0.25), "speed": 100},
                          {"type": "stroke", "path": [[860, 174], [860, 148]], "brush": "Rigger", "size": 0.8, "medium": _lum(GOLD, 0.1), "speed": 160,
                           "repeat": {"n": 12, "about": [860, 180]}}]
    if subj == "garuda":
        return "garuda", [{"type": "creature", "preset": "garuda", "x": 860, "y": 300, "variant": "spread", "color": LIGHT, "accent": [255, 220, 160], "scale": 0.9}]
    if subj == "gandharva":
        return "gandharva", [{"type": "glow", "center": [300, 330], "r": 40, "ry": 90, "profile": "soft", "color": [210, 230, 255], "intensity": 0.35, "dur": 2.0},
                             {"type": "creature", "preset": "bird", "x": 300, "y": 250, "variant": "flying", "color": LIGHT, "scale": 1.4}]
    if subj in ("deer", "peacock", "birds"):
        pre = {"birds": "bird"}.get(subj, subj)
        if pre == "bird" and sky:
            R = R or random.Random(0)
            return subj, [{"type": "creature", "preset": "bird", "x": x0 + 90 * i + R.randint(-20, 20), "y": R.randint(150, 300), "color": col, "variant": "flying",
                           "scale": R.choice([0.7, 0.85, 1.0])} for i in range(R.randint(2, 4))]
        return subj, [{"type": "creature", "preset": pre, "x": x0, "y": HORIZON + 30, "color": col, "variant": "fan" if pre == "peacock" else None}]
    if subj == "tree":
        return "tree", [{"type": "tree", "base": [x0, HORIZON + 40], "crown": [x0 + 8, HORIZON - 190, 130, 110], "n_leaves": 260}]
    if subj == "stars":
        return "stars", [{"type": "stars", "n": 60, "region": [0, 0, 1280, 300], "size": [0.8, 2.0], "twinkle_every": 4}]
    if subj == "sun":
        return "sun", [{"type": "glow", "center": [x0, HORIZON + 4], "r": 90, "ry": 40, "profile": "soft", "color": [255, 190, 130], "intensity": 0.5, "dur": 4.0}]
    if subj == "moon":
        return "moon", [{"type": "circle", "center": [x0, 120 + (x0 % 5) * 14], "r": 22, "brush": "Round", "size": 1.4, "medium": _lum("MOON", 0.2), "speed": 120}]
    return None, []


def _clean(items):
    return [{k: v for k, v in it.items() if v is not None} for it in items]


FIGURES = {"boy": ("standing", 0.6), "king": ("standing", 0.92), "sage": ("seated_dressed", 0.85)}


def scene_file(k, beats, title, nscenes):
    first = beats[0]; setting, time = first["setting"], first["time"]
    R = _rng(title, k + 1); col = _rng(title).choice(ACCENTS)
    z = R.uniform(1.04, 1.10); m = 0.5 - 0.5 / z
    cam = [[1.0, 0.5, 0.5], [round(z, 3), round(0.5 + m * R.uniform(-0.9, 0.9), 3), round(0.5 + m * R.uniform(0, 0.9), 3)]]
    if R.random() < 0.35: cam.reverse()                    # sometimes open close and pull back
    cast = {"elephant", "herd", "crocodile", "lord", "discus", "garuda", "gandharva"} & set(sum((b["_after"] for b in beats), []))
    slots = [740, 960, 1120] if cast else R.sample([240, 420, 620, 820, 1020], 5)      # Gajendra's own staging keeps the left half
    S = {"pigment": "6.3", "title": f"{title} {k + 1}: " + first["text"][:48], "seed": 40 + k, "canvas": {"paper": "NIGHT"}, "import": "../lib/characters.json",
         "render": {"fps": 24, "light": [-2.4, -1.5], "elev": 0.55, "glow_cap": 6.0, "tail": 1.0,
                    "camera": cam},
         "layers": [{"name": "far"}, {"name": "lines"}], "passages": _setting_passages(setting, time, k, R, _rng(title, zlib.crc32(setting.encode()))), "notes": "drafted by `pigment draft`; refine freely"}
    used_layers = {}
    def layer(nm, pivot=None):
        if nm not in used_layers:
            L = {"name": nm}
            if pivot: L["pivot"] = pivot
            used_layers[nm] = L; S["layers"].append(L)
        return nm
    present = set(first["_before"])
    drawn = set()
    def paint(subj, b, start, tag):
        x0 = slots[len(drawn) % len(slots)]
        if subj in FIGURES:
            pre, sc = FIGURES[subj]
            wet = setting in ("lake", "river", "sea")              # no walking on water: people stand on the far shore
            S["passages"].append({"name": f"{subj}_{tag}", "kind": "figure", "preset": pre, "x": x0, "ground": HORIZON + (8 if wet else 170), "scale": sc * (0.7 if wet else 1), "facing": 1 if x0 < 640 else -1,
                                  "light": [1.0, 0.15], "layer": layer(subj), "start": start, "speed": 900, "hands": 18})
            drawn.add(subj); return
        lay, items = _subject_items(subj, b, x0, "enter", col, setting in ("sky", "sea", "mountain", "river"), R)
        if not items: return
        pivot = {"gajendra": [480, HORIZON - 80], "chakra": [860, 180], "herd": [1000, HORIZON - 40]}.get(lay)
        L = layer(lay, pivot)
        S["passages"].append({"name": f"{lay}_{tag}", "start": start, "hands": 30 if subj in ("elephant", "herd") else 8, "layer": L, "items": _clean(items)})
        drawn.add(subj)
    here = [x for x in present if x in first["_after"] or ("free" in first["actions"] and x == "crocodile")]
    for subj in sorted(here):                          # who is already here when the scene opens (and stays for the first line)
        paint(subj, first, 1.0, "here")
    S.setdefault("ripples", []); S.setdefault("air", []); S.setdefault("fades", [])
    for b in beats:
        cue = f"cue:{b['id']}"
        for subj in b["subjects"]:
            if subj not in drawn and subj in b["_after"] + ["sun", "moon", "lotus", "tree", "stars"]: paint(subj, b, cue, b["id"])
        a = b["actions"]
        if ("seize" in a or "struggle" in a or "years" in a) and "crocodile" in b["_after"]:
            S["ripples"].append({"x": 380, "y": HORIZON + 30, "t0": cue, "every": 0.6, "r": 70, "n": 3, "spread": 60, "strength": 0.55})
        if "bathe" in a:
            S["ripples"].append({"x": 520, "y": HORIZON + 28, "t0": cue, "every": 1.3, "r": 60, "n": 4, "spread": 300, "strength": 0.35})
        if b.get("season") == "seasons" or "years" in a:
            S["passages"].append({"name": f"seasons_{b['id']}", "start": cue, "items": [
                {"type": "gradient", "rect": [-40, -30, 1320, HORIZON + 6], "colors": [[14, 16, 36], [40, 46, 80], [70, 80, 110]], "dur": 2.0, "direction": "right"},
                {"type": "gradient", "rect": [-40, -30, 1320, HORIZON + 6], "colors": [[16, 20, 46], [48, 60, 104], [110, 124, 160]], "dur": 2.0, "direction": "right"},
                {"type": "gradient", "rect": [-40, -30, 1320, HORIZON + 6], "colors": SKY.get(b["time"], SKY["night"]), "dur": 2.0, "direction": "right"}],
                "pause": 0.9})
            S["air"].append({"style": "rain", "n": 200, "region": [-40, -20, 1320, 720], "vel": [-40, 560], "color": [170, 190, 235], "strength": 0.4,
                             "length": 22, "t0": cue, "t1": f"{cue}+3", "fade": 0.8})
            S["air"].append({"style": "snow", "n": 160, "region": [0, 0, 1280, HORIZON], "vel": [6, 34], "size": 2.0, "strength": 0.9, "t0": f"{cue}+3", "t1": f"{cue}+7", "fade": 1.0})
        if b.get("season") == "rain":
            S["air"].append({"style": "rain", "n": R.randint(140, 260), "region": [-40, -20, 1320, 720], "vel": [R.randint(-90, 40), R.randint(480, 600)], "color": [170, 190, 235],
                             "strength": 0.4, "length": 22, "t0": cue, "t1": f"{cue}+6", "fade": 0.8})
            if setting in ("lake", "river", "sea"):
                S["ripples"].append({"x": 640, "y": HORIZON + 120, "t0": cue, "every": 0.5, "r": 40, "n": 8, "spread": 520, "strength": 0.3})
        if b.get("season") == "winter":
            S["air"].append({"style": "snow", "n": R.randint(120, 200), "region": [0, 0, 1280, 720], "vel": [R.randint(-10, 14), 34], "size": 2.0, "strength": 0.9,
                             "t0": cue, "t1": f"{cue}+8", "fade": 1.0})
        if "leave" in a and "herd" in used_layers:
            used_layers["herd"].setdefault("move", []).append({"t0": cue, "dur": 6.0, "dx": 760, "dy": -20})
            S["opacity"] = S.get("opacity", []) + [{"layer": "herd", "t0": f"{cue}+2", "dur": 4.0, "to": 0.0}]
        if "free" in a and "crocodile" in b["subjects"] and "makara" in used_layers:
            S["fades"].append({"t0": cue, "dur": 2.4, "layer": "makara"})
        if "mantra" in a:
            S["passages"].append({"name": f"mantra_{b['id']}", "start": cue, "hands": 2, "layer": layer("sky_text"),
                                  "items": [{"type": "glyphs", "text": b["text"], "x": 640, "y": 110, "size": 60, "speed": 520, "medium": _lum(GOLD, 0.08)}]})
        if "dawn" in a:
            S["passages"].append({"name": f"dawn_{b['id']}", "start": cue, "items": [
                {"type": "gradient", "rect": [-40, -30, 1320, HORIZON + 6], "colors": SKY["dawn"], "curve": 1.4, "dur": 4.0, "direction": "up"}]})
            if "sun" not in drawn: paint("sun", dict(b, actions=a), f"{cue}+1", b["id"] + "sun")
            for nm in ("divine", "chakra", "garuda", "gandharva"):
                if nm in used_layers: S["fades"].append({"t0": cue, "dur": 3.0, "layer": nm})
    if "chakra" in used_layers: used_layers["chakra"]["move"] = [{"t0": 0.5, "dur": 12.0, "rot": 4.0}]
    if any(L["name"] in ("lake",) for L in S["layers"]): pass
    if setting in ("lake", "river", "sea"):
        S["pools"] = [{"rect": [-40, HORIZON + 2, 1320, 760], "strength": 0.45, "t0": 0.6}]
    if k == 0:
        S["text"] = [{"text": title.upper(), "style": "title_latin", "x": 640, "y": 92, "t0": 0.8, "t1": 5.0, "size": 22, "tracking": 8}]
    for key in ("ripples", "air", "fades"):
        if not S[key]: S.pop(key)
    if "sky_text" in used_layers:                       # calligraphy reads best on its own top sheet
        S["layers"] = [L for L in S["layers"] if L["name"] != "sky_text"] + [used_layers["sky_text"]]
    return S


def score_for(beats_all, scenes, title=None):
    R = _rng(title)
    sc = {"tonic": R.choice(TONICS) if title else "C#3", "seed": R.randint(1, 99) if title else 9, "drone": [[0, 0], [1.4, 0.3]], "reverb": 0.24, "fade_out": 3.0, "bells": [{"t": 0.9, "degree": 0, "octave": 2, "gain": 0.2, "decay": 0.5}],
          "drops": [], "conch": []}
    for b in beats_all:
        cue = f"cue:{b['id']}"
        if b["setting"] in ("lake", "river"): sc["drops"].append(cue)
        if b.get("season") == "rain": sc.setdefault("rain", []).extend([[cue, 0.0], [f"{cue}+0.8", 0.4], [f"{cue}+5", 0.35], [f"{cue}+6", 0.0]])
        if b.get("season") == "winter" or b["setting"] in ("sea", "mountain"):
            sc.setdefault("wind", []).extend([[cue, 0.0], [f"{cue}+1", 0.06], [f"{cue}+3", 0.05], [f"{cue}+4", 0.0]])
        if b.get("season") == "spring" or (b["setting"] == "forest" and b["time"] in ("day", "dawn")):
            sc.setdefault("birds", []).extend([[cue, 0.0], [f"{cue}+1", 0.4], [f"{cue}+3", 0.4], [f"{cue}+4", 0.0]])
        if "years" in b["actions"] or b.get("season") == "seasons":
            sc.setdefault("rain", []).extend([[cue, 0.0], [f"{cue}+0.8", 0.45], [f"{cue}+3", 0.4], [f"{cue}+3.8", 0.0]])
            sc.setdefault("wind", []).extend([[f"{cue}+3", 0.0], [f"{cue}+4", 0.06], [f"{cue}+7", 0.05], [f"{cue}+8", 0.0]])
        if "lord" in b["subjects"] or "arrive" in b["actions"] and "lord" in b["_after"]: sc["conch"].append({"t": cue, "dur": 3.6, "gain": 0.28})
        if "mantra" in b["actions"]: sc["bells"].append({"t": cue, "degree": 7, "octave": 1, "gain": 0.18, "decay": 0.5})
        if "dawn" in b["actions"]: sc.setdefault("birds", []).extend([[cue, 0.0], [f"{cue}+1.5", 0.5]])
    for k in ("drops", "conch"):
        if not sc[k]: sc.pop(k)
    return sc


def draft(story, outdir, name=None, llm_cmd=None, force=False, log=print):
    B = from_llm(llm_cmd, story) if llm_cmd else read_story(story)
    title = B.get("title") or "Untitled"
    B = analyse(B)
    for i, b in enumerate(B["beats"]): b["id"] = f"c{i + 1:02d}"
    scenes = group(B)
    outdir = os.path.abspath(outdir); os.makedirs(outdir, exist_ok=True)
    name = name or os.path.basename(os.path.normpath(outdir))
    film_path = os.path.join(outdir, name + ".json")
    if os.path.exists(film_path) and not force: raise DraftError(f"{film_path} exists (use --force to overwrite)")
    lib = os.path.join(os.path.dirname(outdir), "lib", "characters.json")
    seq, files = [], []
    for k, beats in enumerate(scenes):
        fn = f"{k + 1:02d}_{beats[0]['setting']}_{beats[0]['id']}.json"
        S = scene_file(k, beats, title, len(scenes))
        if not os.path.exists(lib): S.pop("import")
        json.dump(S, open(os.path.join(outdir, fn), "w"), indent=1, ensure_ascii=False); files.append(fn)
        seq.append({"scene": fn} if k == 0 else {"scene": fn, "xfade": 1.0})
    cues = []
    for k, beats in enumerate(scenes):
        for b in beats:
            q = {"id": b["id"], "scene": k, "text": b["text"]}
            for f in ("lang", "translit", "gloss", "speaker", "langs"):
                if b.get(f): q[f] = b[f]
            if b.get("lang") == "sa": q["pause"] = 0.7
            cues.append(q)
    F = {"pigment": "6.3", "title": title, "render": {"scale": 2, "encode": "delivery"},
         "timing": {"mode": "narration", "pad": 0.5, "lead": 1.0, "tail": 1.6},
         "sequence": seq,
         "audio": {"lang": B.get("lang", "en"), "loudness": -14.5, "duck": 0.6, "captions": True,
                   "narration": cues, "score": score_for(B["beats"], scenes, title)}}
    json.dump(F, open(film_path, "w"), indent=1, ensure_ascii=False)
    beats_path = os.path.join(outdir, name + ".beats.json")
    json.dump(dict(title=title, lang=B.get("lang", "en"), beats=[{k: v for k, v in b.items() if not k.startswith("_")} for b in B["beats"]]),
              open(beats_path, "w"), indent=1, ensure_ascii=False)
    from . import film as FM
    r = FM.validate(F, outdir)
    log(f"draft: {len(B['beats'])} beats -> {len(scenes)} scenes: " + "; ".join(f"{files[k]} ({', '.join(b['id'] for b in s)})" for k, s in enumerate(scenes)))
    return dict(ok=r["ok"], valid=r["ok"], film=film_path, scenes=[os.path.join(outdir, f) for f in files], beats=len(B["beats"]), cues=len(cues),
                beats_file=beats_path, errors=r["errors"], warnings=r["warnings"],
                plan=[dict(scene=files[k], beats=[dict(id=b["id"], setting=b["setting"], time=b["time"], subjects=b["subjects"], actions=b["actions"]) for b in s])
                      for k, s in enumerate(scenes)])
