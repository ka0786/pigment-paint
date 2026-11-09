"""
pigment.timing (v6.3): narration-driven timing, cue-relative times and language variants of cues.

Narration timing. A film (or a single scene) with  "timing": "narration"  (or {"mode": "narration", "pad": 0.45,
"lead": 0.8, "tail": 1.6, "lang": ["en", "hi"]}) gets its scene lengths and cue times from the voiced lines instead
of hand-set seconds: inside each scene the cues follow one another, each starting `pad` seconds after the previous
line ends (a cue's own "pause" overrides pad; "lead" is the air before the first line of a scene, "tail" the air after
the last). A cue's duration is the longest of its languages listed in timing.lang that have one: the "dur" that
(or the length of its wav), else an estimate from the text (so a draft times and renders before
it is voiced). Timing on every language you will render keeps one picture for all of them (the Hindi mix fits the
same timeline as the English).

Cue-relative times. Any time field in a scene ("start", "at", "t0", "t1", "t" of a pose key, walk t0/t1, made.t0, ...)
may be a string  "cue:c03"  (when c03 starts), "cue:c03+0.5", "cue:c03.end" (when its line ends), "cue:c03.end-0.2".

Language variants. A cue may carry "langs": {"hi": {"text": "..."}, "sa": {...}}; the cue's own
"text" is its base language (audio.lang, default "en"). `render --lang hi` mixes their wavs (if any) and captions in that language. "translit" and "gloss" (on the cue or on a
variant) give a Sanskrit line a transliteration and a gloss in the captions.
"""
import copy, json, os, re, wave

TIME_KEYS = {"start", "at", "t0", "t1", "t"}
CUE_RE = re.compile(r"^cue:([A-Za-z0-9_\-]+)(\.end|\.start)?\s*([+-]\s*[0-9.]+)?$")
DEFAULTS = dict(pad=0.45, lead=0.8, tail=1.6)


def parse_ref(v):
    """'cue:c03.end+0.5' -> ('c03', 'end', 0.5); anything else -> None"""
    if not isinstance(v, str): return None
    m = CUE_RE.match(v.strip())
    if not m: return None
    return m.group(1), (m.group(2) or ".start")[1:], float(m.group(3).replace(" ", "")) if m.group(3) else 0.0


def is_ref(v): return isinstance(v, str) and v.strip().startswith("cue:")


def timing_opts(T):
    """'narration' | {mode, pad, lead, tail, lang} | None -> dict or None"""
    if not T: return None
    if T == "narration": T = {"mode": "narration"}
    if not isinstance(T, dict) or T.get("mode", "narration") != "narration": return None
    o = dict(DEFAULTS); o.update({k: v for k, v in T.items() if k != "mode"})
    if isinstance(o.get("lang"), str): o["lang"] = [o["lang"]]
    return o


def estimate(text, lang="en"):
    """seconds a narrator takes for a line (calm storytelling pace): ~2.5 words/s English, ~11 Devanagari letters/s"""
    if not text: return 0.0
    if re.search(r"[\u0900-\u097F]", text):
        n = len(re.sub(r"[\s\u093E-\u094D\u0951-\u0957\u0962\u0963।,.]", "", text))
        return round(0.5 + n / 9.5, 2)
    w = len(re.findall(r"[A-Za-z']+", text)); commas = text.count(",") + text.count(";") + text.count(".") - 1
    return round(0.4 + w / 2.5 + 0.18 * max(0, commas), 2)


def wav_seconds(path):
    try:
        with wave.open(path) as w: return w.getnframes() / float(w.getframerate())
    except Exception:
        try:
            from scipy.io import wavfile
            sr, x = wavfile.read(path); return len(x) / float(sr)
        except Exception: return None


def base_lang(au): return (au or {}).get("lang", "en")


def variant(q, lang, au=None):
    """the cue as spoken in `lang`: {text, voice, wav, dur, translit, gloss} (falls back to the base fields)"""
    bl = base_lang(au)
    lv = (q.get("langs") or {})
    shared = q.get("lang") not in (None, bl)           # a line in its own language (a Sanskrit mantra) is the same in every version
    if lang is None or lang == bl or lang not in lv:
        if lang not in (None, bl) and lang not in lv and not shared: return None
        return {k: q.get(k) for k in ("text", "voice", "wav", "dur", "translit", "gloss", "backend")}
    v = dict(lv[lang]); out = {k: v.get(k) for k in ("text", "voice", "wav", "dur", "translit", "gloss", "backend")}
    for k in ("translit", "gloss"):
        if out.get(k) is None and q.get(k) is not None: out[k] = q[k]
    return out


def cue_dur(q, au, base, langs=None):
    """(seconds, source) of a cue over the languages that time the film"""
    langs = langs or [base_lang(au)] + sorted((q.get("langs") or {}).keys())
    best, src = 0.0, "none"
    for lg in langs:
        v = variant(q, lg, au)
        if not v or not v.get("text"): continue
        d, s = None, None
        if v.get("dur"): d, s = float(v["dur"]), f"voiced:{lg}"
        elif v.get("wav") and os.path.exists(os.path.join(base, v["wav"])):
            d = wav_seconds(os.path.join(base, v["wav"])); s = f"wav:{lg}"
        if d is None: d, s = estimate(v["text"], lg), f"estimated:{lg}"
        if d > best: best, src = d, s
    return best, src


def plan_scene_cues(cues, au, base, o, min_start=0.0):
    """lay cues of one scene end to end -> {id: {t, end, dur, source}} (scene-local seconds), and the narration end"""
    t = float(o["lead"]) + min_start; out = {}; end = 0.0
    for k, q in enumerate(cues):
        d, src = cue_dur(q, au, base, o.get("lang"))
        if k: t += float(q.get("pause", o["pad"]))
        t = max(t, float(q["after_t"])) if q.get("after_t") is not None else t
        out[q["id"]] = dict(t=round(t, 3), end=round(t + d, 3), dur=round(d, 3), source=src)
        t += d; end = t
    return out, end


def resolve_film(F, base, nscenes):
    """narration timing for a film: -> {scene index: {"cues": {id: {...}}, "min_duration": s}} or None"""
    o = timing_opts(F.get("timing"))
    au = F.get("audio") or {}
    if not o: return None
    from .film import scene_index
    per = {i: [] for i in range(nscenes)}
    for q in au.get("narration", []):
        if q.get("scene") is None: continue
        per[scene_index(F, q["scene"])].append(q)
    out = {}
    for i in range(nscenes):
        seq = (F.get("sequence") or [])
        e = seq[i] if i < len(seq) and isinstance(seq[i], dict) else {}
        oi = dict(o, **{k: e[k] for k in ("lead", "tail") if isinstance(e.get(k), (int, float))})   # v6.3: per-scene lead / tail
        cm, end = plan_scene_cues(per[i], au, base, oi)
        out[i] = dict(cues=cm, min_duration=round(end + float(oi["tail"]), 3) if per[i] else None, opts=oi)
    return out


def cue_map_fixed(cues, au, base, offset=0.0):
    """hand-timed cues (no narration timing): {id: {t, end, dur}} on the clock they are written in, minus offset"""
    out = {}
    for q in cues:
        if q.get("id") is None or not isinstance(q.get("t"), (int, float)): continue
        d, src = cue_dur(q, au, base)
        out[q["id"]] = dict(t=round(float(q["t"]) - offset, 3), end=round(float(q["t"]) - offset + d, 3), dur=round(d, 3), source=src)
    return out


def ref_time(v, cues):
    """a time value: number -> float; 'cue:...' -> seconds from the cue map; raises ValueError with the known ids"""
    if not is_ref(v): return v
    r = parse_ref(v)
    if r is None: raise ValueError(f"bad cue time {v!r}: write 'cue:ID', 'cue:ID+0.5', 'cue:ID.end' or 'cue:ID.end-0.2'")
    cid, which, off = r
    if cid not in (cues or {}):
        import difflib
        dm = difflib.get_close_matches(cid, sorted(cues or {}), 1, 0.5)
        raise ValueError(f"time {v!r}: no cue {cid!r} in this scene (known: {sorted(cues or {})})" + (f"; did you mean {dm[0]!r}?" if dm else ""))
    c = cues[cid]
    return round(float(c["end"] if which == "end" else c["t"]) + off, 4)


def apply_refs(S, cues):
    """a copy of the scene with every 'cue:...' time replaced by seconds (only in time keys)"""
    if not cues and "cue:" not in json.dumps(S, ensure_ascii=False): return S
    S = copy.deepcopy(S)
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in TIME_KEYS and is_ref(v): o[k] = ref_time(v, cues)
                elif k == "keys" and isinstance(v, list) and all(isinstance(x, list) and len(x) == 2 for x in v):
                    o[k] = [[ref_time(a, cues), b] for a, b in v]
                else: walk(v)
        elif isinstance(o, list):
            for x in o: walk(x)
    for k, v in S.items():
        if k not in ("audio", "characters"): walk(v)
    return S


def refs_in(S):
    """every cue reference in a scene: [(path, value)] (for the validator)"""
    out = []
    def walk(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                q = f"{p}.{k}" if p else k
                if k in TIME_KEYS and is_ref(v): out.append((q, v))
                else: walk(v, q)
        elif isinstance(o, list):
            for i, x in enumerate(o): walk(x, f"{p}[{i}]")
    for k, v in (S or {}).items():
        if k not in ("audio", "characters"): walk(v, k)
    return out
