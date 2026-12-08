"""
pigment.film (v6.2): a film made of scenes. A film file lists scene files in order, with a crossfade into each,
and carries the sound for the whole film on the film clock (narration cues, music or a procedural score).

    {"pigment": "6.2", "title": "Dhruva",
     "render": {"scale": 2, "encode": "delivery"},
     "sequence": [{"scene": "01_palace.json"}, {"scene": "02_forest.json", "xfade": 1.0}, ...],
     "audio": {"score": {...}, "narration": [{"t": 3.0, "text": "..."}], "loudness": -14.5}}

Every command takes a film where it takes a scene: validate (each scene too), inspect (scene offsets on the film
clock), preview --at (film seconds; a still inside a crossfade blends both scenes),
render (each scene to <out>_parts/, cached by content, then one crossfade assembly + one encode + the mix).
render --only K renders just scene K (so long films can be split into separate jobs); --assemble-only joins.
"""
import hashlib, json, os, subprocess, sys, shutil, tempfile
import numpy as np

FIELDS = {"pigment": "spec version", "title": "free text", "notes": "ignored", "seed": "passed to scenes that set none (via --seed)",
          "render": "{scale, encode, fps (must match the scenes)}", "sequence": "[{scene, xfade, transition}]", "audio": "music / score / narration on the film clock",
          "timing": "v6.3: \"narration\" or {mode, pad, lead, tail, lang}: scene lengths and cue times come from the voiced lines"}
ENTRY = {"scene": "path of a scene file (relative to the film file)", "xfade": "seconds of crossfade INTO this scene (0 = cut)",
         "transition": "ffmpeg xfade transition (fade, fadeblack, dissolve, ...)",
         "lead": "v6.3 narration timing: this scene's air before its first line (overrides timing.lead)",
         "tail": "v6.3 narration timing: this scene's air after its last line (overrides timing.tail; a closing scene can hold)", "notes": "ignored"}


def is_film(S): return isinstance(S, dict) and "sequence" in S


def _scene_path(base, e): return os.path.join(base, e["scene"])


def scene_ctx(F, base, lang=None):
    """v6.3: what each scene needs from the film: its cues on the scene clock ({id: {t, end, dur, wav, speaker, text}}) and,
    under narration timing, its minimum length -> {scene index: ctx}"""
    from . import timing as TM
    n = len(F["sequence"]); au = F.get("audio") or {}
    plan = TM.resolve_film(F, base, n)
    out = {i: dict(cues={}) for i in range(n)}
    for q in au.get("narration", []):
        if q.get("scene") is None or not q.get("id"): continue
        try: i = scene_index(F, q["scene"])
        except ValueError: continue
        if not 0 <= i < n: continue
        if plan: c = dict(plan[i]["cues"].get(q["id"], {}))
        elif isinstance(q.get("t"), (int, float)):
            d, src = TM.cue_dur(q, au, base); c = dict(t=float(q["t"]), end=round(float(q["t"]) + d, 3), dur=round(d, 3), source=src)
        else: continue
        v = TM.variant(q, lang, au) or {}
        if v.get("wav"): c["wav"] = os.path.abspath(os.path.join(base, v["wav"]))
        if q.get("speaker"): c["speaker"] = q["speaker"]
        c["text"] = v.get("text") or q.get("text")
        out[i]["cues"][q["id"]] = c
    if plan:
        for i in range(n):
            if plan[i]["min_duration"] is not None: out[i]["min_duration"] = plan[i]["min_duration"]
    return out


def _ctx_key(c):
    """the part of a scene's ctx that changes its pictures (speakers' wavs, cue times, length)"""
    return json.dumps({"cues": {k: {kk: v.get(kk) for kk in ("t", "end", "speaker") if kk in v} | ({"wav": v["wav"]} if v.get("speaker") and v.get("wav") else {})
                                for k, v in sorted(c.get("cues", {}).items())}, "min": c.get("min_duration")}, sort_keys=True)


def timeline(F, base, scale=1, seed=None, quiet=True, lang=None):
    """build every scene (nothing rendered) -> {scenes: [...], duration, fps}"""
    from . import spec as SP
    import contextlib, io
    out, t = [], 0.0; fps = None
    ctxs = scene_ctx(F, base, lang)
    for i, e in enumerate(F["sequence"]):
        S = SP.load(_scene_path(base, e))
        with (contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()):
            p, spec, info = SP.build(S, base=os.path.dirname(os.path.abspath(_scene_path(base, e))), scale=scale, seed=seed, ctx=ctxs[i])
        fps = fps or spec["fps"]
        dur = int(spec["duration"] * spec["fps"]) / spec["fps"]          # what the encoder actually writes
        xf = float(e.get("xfade", 0.0)) if i else 0.0
        start = max(0.0, t - xf)
        out.append(dict(index=i, scene=e["scene"], start=round(start, 3), end=round(start + dur, 3), duration=round(dur, 3), xfade=xf, transition=e.get("transition", "fade"),
                        passages=info["passages"], text=info["text"], fps=spec["fps"], cues=ctxs[i]["cues"], ctx=ctxs[i],
                        **({"overrun": info["overrun"]} if info.get("overrun") else {})))
        t = start + dur
        del p
    return dict(scenes=out, duration=round(t, 3), fps=fps)


def validate(F, base, strict=False):
    from . import validate as V, spec as SP
    import difflib
    errs, warns = [], []
    def E(path, msg, **kw): errs.append(dict(level="error", path=path, message=msg, **kw))
    for k in F:
        if k not in FIELDS:
            dm = difflib.get_close_matches(k, list(FIELDS), 1, 0.5)
            E(k, f"unknown field for film {k!r}", allowed=sorted(FIELDS), **({"did_you_mean": dm[0]} if dm else {}))
    seq = F.get("sequence")
    if not isinstance(seq, list) or not seq: E("sequence", "a film needs a non-empty 'sequence' of {\"scene\": \"file.json\"}"); seq = []
    fps = set()
    for i, e in enumerate(seq):
        p = f"sequence[{i}]"
        if not isinstance(e, dict) or "scene" not in e: E(p, "each entry needs 'scene' (a scene file path)"); continue
        for k in e:
            if k not in ENTRY:
                dm = difflib.get_close_matches(k, list(ENTRY), 1, 0.5)
                E(f"{p}.{k}", f"unknown field {k!r}", allowed=sorted(ENTRY), **({"did_you_mean": dm[0]} if dm else {}))
        path = _scene_path(base, e)
        if not os.path.exists(path): E(f"{p}.scene", f"file not found: {e['scene']} (relative to the film file)"); continue
        if is_film(SP.load(path)): E(f"{p}.scene", "films cannot nest: point at scene files"); continue
        ids = set()
        for q in ((F.get("audio") or {}).get("narration") or []) if isinstance(F.get("audio"), dict) else []:
            try:
                if isinstance(q, dict) and q.get("scene") is not None and scene_index(F, q["scene"]) == i and q.get("id"): ids.add(q["id"])
            except (ValueError, TypeError): pass
        ids |= {q.get("id") for q in (SP.load(path).get("audio") or {}).get("narration", []) if isinstance(q, dict) and q.get("id")}
        r = V.validate(path, base=os.path.dirname(os.path.abspath(path)), strict=strict, cue_ids=ids)
        for x in r["errors"]: errs.append(dict(x, path=f"{p}({e['scene']}).{x['path']}" if x["path"] else f"{p}({e['scene']})"))
        for x in r["warnings"]: warns.append(dict(x, path=f"{p}({e['scene']}).{x['path']}" if x["path"] else f"{p}({e['scene']})"))
        fps.add(SP.load(path).get("render", {}).get("fps", 24))
        if i and float(e.get("xfade", 0)) < 0: E(f"{p}.xfade", "xfade must be >= 0")
    if len(fps) > 1: E("sequence", f"all scenes must share one fps (found {sorted(fps)})")
    au = F.get("audio")
    if au is not None:
        v = V._V(1280, 720, base); v.obj(au, "audio", "audio"); V._score(au, v)
        for i, q in enumerate(au.get("narration", []) if isinstance(au.get("narration"), list) else []):
            if isinstance(q, dict) and q.get("scene") is not None:
                try:
                    k = scene_index(F, q["scene"])
                    if not 0 <= k < len(seq): raise ValueError
                except (ValueError, TypeError):
                    names = [os.path.splitext(os.path.basename(e.get("scene", "")))[0] for e in seq if isinstance(e, dict)]
                    E(f"audio.narration[{i}].scene", f"no scene {q['scene']!r} (use an index 0..{len(seq) - 1} or a file name)", allowed=names)
        from . import timing as TM
        narr = TM.timing_opts(F.get("timing")) is not None
        if F.get("timing") is not None and not narr: E("timing", "timing must be \"narration\" or {\"mode\": \"narration\", \"pad\", \"lead\", \"tail\", \"lang\"}")
        seen_ids = set()
        for i, q in enumerate(au.get("narration", []) if isinstance(au.get("narration"), list) else []):
            if not isinstance(q, dict): continue
            if narr and q.get("scene") is None: E(f"audio.narration[{i}].scene", "under narration timing every cue needs 'scene' (its time comes from the lines before it)")
            if not narr and q.get("t") is None: E(f"audio.narration[{i}].t", "missing 't' (or set the film's \"timing\": \"narration\")")
            if narr and q.get("id") is None: E(f"audio.narration[{i}].id", "under narration timing every cue needs an 'id'")
            if q.get("id") in seen_ids: E(f"audio.narration[{i}].id", f"duplicate cue id {q['id']!r}")
            seen_ids.add(q.get("id"))
        for x in v.out: (errs if x["level"] == "error" else warns).append(x)
    return dict(ok=not errs and not (strict and warns), errors=errs, warnings=warns)


def scene_index(F, ref):
    """a cue's "scene": an index, or a scene file name with or without .json"""
    if isinstance(ref, int): return ref
    for i, e in enumerate(F["sequence"]):
        if ref in (e["scene"], os.path.splitext(os.path.basename(e["scene"]))[0]): return i
    raise ValueError(f"no scene {ref!r} in the sequence")


def absolute_audio(F, tl, lang=None, base="."):
    """the film's audio block with every cue on the film clock: a cue may give "scene" (index or file name) and "t"
    relative to that scene's start (v6.2); under narration timing (v6.3) the scene-relative time is the planned one.
    lang (v6.3): each cue's text / wav / dur become that language's variant; cues with no variant in it are dropped."""
    import copy
    from . import timing as TM
    au = copy.deepcopy(F.get("audio") or {}); keep = []
    for q in au.get("narration", []):
        if q.get("scene") is not None:
            k = scene_index(F, q["scene"]); sc = tl["scenes"][k]
            c = (sc.get("cues") or {}).get(q.get("id"))
            local = c["t"] if c else float(q.get("t", 0.0))
            q["t"] = round(sc["start"] + local, 3); q.pop("scene")
            if c: q["dur"] = c["dur"]
        v = TM.variant(q, lang, au)
        if v is None: continue
        for kk in ("text", "wav", "translit", "gloss"):
            if v.get(kk) is not None: q[kk] = v[kk]
            elif kk in ("wav",): q.pop(kk, None)
        if v.get("dur"): q["dur"] = v["dur"]
        elif q.get("wav") and os.path.exists(os.path.join(base, q["wav"])): q["dur"] = TM.wav_seconds(os.path.join(base, q["wav"])) or q.get("dur")
        keep.append(q)
    au["narration"] = keep
    if au.get("score"):                        # v6.3: score times may be 'cue:ID+s' on the film clock
        cm = {}
        for sc_ in tl["scenes"]:
            for cid, c in (sc_.get("cues") or {}).items(): cm[cid] = dict(t=sc_["start"] + c["t"], end=sc_["start"] + c["end"])
        for q in au["narration"]:
            if q.get("id") and q["id"] not in cm: cm[q["id"]] = dict(t=q["t"], end=q["t"] + float(q.get("dur") or 0))
        au["score"] = resolve_score(au["score"], cm)
    return au


def resolve_score(sc, cm):
    from . import timing as TM
    R = lambda v: TM.ref_time(v, cm) if TM.is_ref(v) else v
    out = {}
    for k, v in sc.items():
        if isinstance(v, list):
            vv = []
            for x in v:
                if isinstance(x, list) and len(x) == 2: vv.append([R(x[0]), x[1]])
                elif isinstance(x, dict): vv.append(dict(x, t=R(x.get("t"))))
                else: vv.append(R(x))
            if vv and isinstance(vv[0], list): vv.sort(key=lambda p: p[0])
            out[k] = vv
        else: out[k] = v
    return out


def scene_at(tl, t):
    """[(scene index, local time, weight)] for film time t (two entries inside a crossfade)"""
    S = tl["scenes"]; out = []
    for i, s in enumerate(S):
        if s["start"] - 1e-6 <= t < s["end"] + 1e-6:
            out.append((i, min(max(0.0, t - s["start"]), s["duration"] - 1.0 / s["fps"])))
    if not out: out = [(len(S) - 1, S[-1]["duration"] - 1.0 / S[-1]["fps"])]
    if len(out) == 1: return [(out[0][0], out[0][1], 1.0)]
    (a, ta), (b, tb) = out[0], out[1]
    xf = max(1e-6, S[b]["xfade"]); w = min(1.0, max(0.0, (t - S[b]["start"]) / xf))
    return [(a, ta, 1 - w), (b, tb, w)]


def preview(F, base, times, outdir, scale=1, seed=None, prefix=None, lang=None):
    from . import spec as SP
    import cv2, contextlib, io
    tl = timeline(F, base, scale=1, seed=seed, lang=lang)
    os.makedirs(outdir, exist_ok=True); paths = []
    jobs = {}
    for T in times:
        for i, lt, w in scene_at(tl, T): jobs.setdefault(i, set()).add(round(lt, 3))
    stills = {}
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        for i, ts in jobs.items():
            path = _scene_path(base, F["sequence"][i])
            p, spec, info = SP.build(SP.load(path), base=os.path.dirname(os.path.abspath(path)), scale=scale, seed=seed, ctx=tl["scenes"][i]["ctx"])
            pre = os.path.join(tmp, f"s{i}")
            with contextlib.redirect_stdout(io.StringIO()): p.render(pre, spec, previews=sorted(ts))
            for lt in ts: stills[(i, lt)] = cv2.imread(f"{pre}_{lt:05.1f}.png").astype(np.float32)
            del p
        for T in times:
            acc = None
            for i, lt, w in scene_at(tl, T):
                im = stills[(i, round(lt, 3))] * w; acc = im if acc is None else acc + im
            out = os.path.join(outdir, f"{prefix}_{T:05.1f}.png"); cv2.imwrite(out, np.clip(acc + 0.5, 0, 255).astype(np.uint8)); paths.append(os.path.abspath(out))
    return paths, tl


def _key(path, scale, seed, ctx=None):
    from . import spec as SP
    txt = open(path, "rb").read()
    S = SP.load(path)
    for f in ([S["import"]] if isinstance(S.get("import"), str) else S.get("import") or []):   # v6.3: a library change re-renders users
        fp = os.path.join(os.path.dirname(os.path.abspath(path)), f)
        if os.path.exists(fp): txt += open(fp, "rb").read()
    extra = ("|" + _ctx_key(ctx)) if ctx and (ctx.get("cues") or ctx.get("min_duration")) else ""
    return hashlib.sha1(txt + f"|{scale}|{seed}|{SP.VERSION}{extra}".encode()).hexdigest()


def parts_dir(out): return os.path.splitext(os.path.abspath(out))[0] + "_parts"


def render(F, base, out, scale=2, workers="auto", seed=None, only=None, assemble=True, force=False, encode=None, log=print, no_audio=False,
           lang=None, captions=None):
    """render each scene (cached), then join with crossfades, burn the captions (if on) and mix the film's sound
    -> result dict. lang (v6.3): the language of the mix and the captions (default: the cues' own)."""
    tl = timeline(F, base, scale=1, seed=seed, lang=lang)
    pd = parts_dir(out); os.makedirs(pd, exist_ok=True)
    parts = []
    for i, e in enumerate(F["sequence"]):
        path = os.path.abspath(_scene_path(base, e))
        ctx = tl["scenes"][i]["ctx"]
        part = os.path.join(pd, f"{i:02d}_{os.path.splitext(os.path.basename(e['scene']))[0]}.mp4"); parts.append(part)
        if only is not None and i not in only: continue
        key = _key(path, scale, seed, ctx); kf = part + ".key"
        if not force and os.path.exists(part) and os.path.exists(kf) and open(kf).read() == key:
            log(f"scene {i} {e['scene']}: cached"); continue
        cf = part + ".ctx.json"; json.dump(ctx, open(cf, "w"), indent=1, ensure_ascii=False)
        cmd = [sys.executable, "-m", "pigment", "render", path, part, "--scale", str(scale), "--encode", "intermediate", "--no-audio",
               "--workers", str(workers), "--json", "--ctx", cf] + (["--seed", str(seed)] if seed is not None else [])
        log(f"scene {i} {e['scene']}: rendering ({tl['scenes'][i]['duration']} s)")
        r = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(part):
            raise RuntimeError(f"scene {i} ({e['scene']}) failed: {r.stdout[-800:]} {r.stderr[-1500:]}")
        open(kf, "w").write(key)
    res = dict(parts=parts, timeline=[dict(scene=s["scene"], start=s["start"], end=s["end"]) for s in tl["scenes"]], duration=tl["duration"])
    if not assemble: return res
    missing = [p for p in parts if not os.path.exists(p)]
    if missing: raise RuntimeError(f"missing scene renders: {missing} (render them with --only)")
    enc = encode or F.get("render", {}).get("encode", "delivery")
    au = absolute_audio(F, tl, lang, base)
    from . import captions as CP
    srt = os.path.splitext(os.path.abspath(out))[0] + ".srt"
    res["srt"] = CP.write_srt(au.get("narration", []), srt, lang=lang or TM_base(F))
    cap = captions if captions is not None else (au.get("captions") or False)
    overlays = []
    if cap:
        overlays, res["captions"] = CP.overlays(au.get("narration", []), tl, parts, cap, lang=lang or TM_base(F), workdir=pd + f"/captions_{lang or 'base'}")
    assemble_parts(parts, tl, out, enc, overlays=overlays)
    if au and not no_audio:
        from . import audio
        res["audio"] = audio.mix_spec(au, base, out, tl["duration"])
    res["out"] = os.path.abspath(out)
    return res


def TM_base(F):
    return (F.get("audio") or {}).get("lang", "en")


ENC = {"delivery": ["-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-tune", "film"],
       "master": ["-preset", "slow", "-crf", "14", "-pix_fmt", "yuv444p10le"],
       "draft": ["-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
       "intermediate": ["-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p"]}


def assemble_parts(parts, tl, out, enc="delivery", overlays=()):
    """crossfade the scene renders into one film: one encode (x264, faststart written on local disk, then moved).
    overlays (v6.3): [(png, t0, t1, fade)] full-frame RGBA images (the captions) laid over the film in the same encode"""
    S = tl["scenes"]; cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for p in parts: cmd += ["-i", p]
    fc, last = [], "[0:v]"
    for i in range(1, len(parts)):
        xf = max(1.0 / S[i]["fps"], S[i]["xfade"]); off = S[i]["start"] if S[i]["xfade"] > 0 else S[i]["start"] - xf
        tag = f"[v{i}]"
        fc.append(f"{last}[{i}:v]xfade=transition={S[i].get('transition', 'fade')}:duration={xf:.4f}:offset={max(0, off):.4f}{tag}")
        last = tag
    for k, (png, t0, t1, fd) in enumerate(overlays):
        j = len(parts) + k; d = t1 - t0 + 2 * fd
        cmd += ["-loop", "1", "-framerate", str(S[0]["fps"]), "-t", f"{d:.3f}", "-i", png]
        fc.append(f"[{j}:v]format=rgba,fade=t=in:st=0:d={fd:.3f}:alpha=1,fade=t=out:st={d - fd:.3f}:d={fd:.3f}:alpha=1,"
                  f"setpts=PTS-STARTPTS+{max(0.0, t0 - fd):.3f}/TB[c{k}]")
        fc.append(f"{last}[c{k}]overlay=0:0:eof_action=pass:enable='between(t,{max(0.0, t0 - fd):.3f},{t1 + fd:.3f})'[o{k}]")
        last = f"[o{k}]"
    tmp = os.path.join(tempfile.gettempdir(), f"pigment_film_{os.getpid()}.mp4")
    cmd += (["-filter_complex", ";".join(fc), "-map", last] if fc else ["-map", "0:v"])
    cmd += ["-c:v", "libx264", "-threads", "2", "-x264-params", "rc-lookahead=12"] + ENC[enc] + ["-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-movflags", "+faststart", tmp]
    subprocess.run(cmd, check=True)
    shutil.move(tmp, out)
    return out
