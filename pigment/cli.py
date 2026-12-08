"""
pigment CLI (v6.3):  python -m pigment <command> ...   (or `pigment-paint ...` after `pip install -e .`)

  validate scene.json [--strict]                           check a scene; precise errors with paths
  preview  scene.json --at 3,10,20 --out dir [--scale 1]   fast stills to LOOK at (PNG paths printed)
  render   scene.json out.mp4 [--scale 2] [--workers auto] [--range a:b] [--seed N] [--no-audio]
  inspect  scene.json                                      timeline, duration, estimated render cost
  catalog                                                  every brush, medium, preset, puppet, font (JSON)
  new      out.json --template luminous|shadow|minimal     scaffold a starter scene
  schema   [--write]                                       the JSON Schema of a scene
  mcp                                                      run the MCP server on stdio (for agent clients)
  draft    story.txt -o scenes/name/ [--llm-cmd CMD]        v6.3: a story -> a validating film + scene files to refine

Every command takes --json (machine output on stdout). Exit codes: 0 ok, 1 invalid scene, 2 usage / file
error, 3 render failure.
"""
import argparse, base64, json, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = os.path.join(HERE, "templates")
PER_FRAME = {1: 0.25, 2: 0.6}           # s per frame on one worker, measured on the shared 2-CPU box (CHANGES v6.0)


def _out(args, data, text=None):
    if args.json: print(json.dumps(data, indent=1, default=str))
    elif text is not None: print(text)
    else: print(json.dumps(data, indent=1, default=str))


def _fail(args, msg, code):
    _out(args, dict(ok=False, error=msg), "error: " + msg); return code


def _scale(args, S, default):
    if getattr(args, "scale", None): return int(args.scale)
    if os.environ.get("SCALE"): return int(os.environ["SCALE"])
    return int(S.get("render", {}).get("scale", default))


def _load(args):
    from . import spec as SP, validate as V
    path = args.scene
    if not os.path.exists(path):
        _out(args, dict(ok=False, error=f"no such file: {path}"), f"error: no such file: {path}"); sys.exit(2)
    try: S = SP.load(path)
    except Exception as e:
        _out(args, dict(ok=False, errors=[dict(path="", message=f"cannot parse: {e}")]), f"error: cannot parse {path}: {e}"); sys.exit(1)
    base = os.path.abspath(args.base) if getattr(args, "base", None) else os.path.dirname(os.path.abspath(path))
    from . import film as FM
    ctx = _ctx(args)  # a film's per-scene render passes its cues here
    r = FM.validate(S, base) if FM.is_film(S) else V.validate(S, base=base, cue_ids=list(ctx["cues"]) if ctx and ctx.get("cues") else None)
    if not r["ok"]:
        _out(args, dict(scene=path, **r), _fmt_validation(path, r)); sys.exit(1)
    return S, base, r


def _fmt_validation(path, r):
    lines = [f"{path}: {'OK' if r['ok'] else 'INVALID'} ({len(r['errors'])} errors, {len(r['warnings'])} warnings)"]
    for e in r["errors"] + r["warnings"]:
        s = f"  {e['level']:7s} {e['path'] or '<root>'}: {e['message']}"
        if e.get("did_you_mean"): s += f" (did you mean {e['did_you_mean']!r}?)"
        elif e.get("allowed") and len(e["allowed"]) <= 24: s += f" [allowed: {', '.join(map(str, e['allowed']))}]"
        lines.append(s)
    return "\n".join(lines)


def cmd_validate(args):
    from . import validate as V, spec as SP
    if not os.path.exists(args.scene):
        _out(args, dict(ok=False, error=f"no such file: {args.scene}"), f"error: no such file: {args.scene}"); return 2
    base = os.path.abspath(args.base) if args.base else os.path.dirname(os.path.abspath(args.scene))
    from . import film as FM
    try: S0 = SP.load(args.scene)
    except Exception: S0 = None
    r = FM.validate(S0, base, strict=args.strict) if FM.is_film(S0) else V.validate(args.scene, base=base, strict=args.strict)
    _out(args, dict(scene=args.scene, **r), _fmt_validation(args.scene, r))
    return 0 if r["ok"] else 1


def _ctx(args):
    c = getattr(args, "ctx", None)
    return json.load(open(c)) if c else None


def _build(args, S, base, default_scale):
    from . import spec as SP
    sc = _scale(args, S, default_scale)
    return SP.build(S, base=base, scale=sc, seed=args.seed, ctx=_ctx(args))


def cmd_preview(args):
    S, base, vr = _load(args)
    t = time.time()
    from . import film as FM
    if FM.is_film(S):
        with _quiet(args): tl = FM.timeline(S, base, seed=args.seed, lang=getattr(args, "lang", None))
        dur = tl["duration"]
        times = [float(v) for v in args.at.split(",")] if args.at else [round(dur * k / 5, 1) for k in (1, 2, 3, 4)]
        times = sorted(min(max(0.0, v), dur - 1.0 / tl["fps"]) for v in times)
        with _quiet(args):
            paths, _ = FM.preview(S, base, times, args.out, scale=_scale(args, S, 1), seed=args.seed,
                                  prefix=os.path.splitext(os.path.basename(args.scene))[0], lang=getattr(args, "lang", None))
        res = dict(ok=all(os.path.exists(x) for x in paths), previews=paths, times=times, duration=dur, seconds=round(time.time() - t, 1),
                   warnings=vr["warnings"], scenes=[(q["scene"], q["start"], q["end"]) for q in tl["scenes"]])
        if args.base64: res["images_base64"] = [base64.b64encode(open(x, "rb").read()).decode() for x in paths if os.path.exists(x)]
        _out(args, res, "\n".join(paths) + f"\n({res['seconds']} s, film {dur:.1f} s)")
        return 0 if res["ok"] else 3
    with _quiet(args): p, spec, info = _build(args, S, base, 1)
    dur = spec["duration"]
    times = [float(v) for v in args.at.split(",")] if args.at else [round(dur * k / 5, 1) for k in (1, 2, 3, 4)]
    times = sorted(min(max(0.0, v), dur - 1.0 / spec["fps"]) for v in times)
    os.makedirs(args.out, exist_ok=True)
    prefix = os.path.join(args.out, os.path.splitext(os.path.basename(args.scene))[0])
    with _quiet(args): p.render(prefix, spec, previews=list(times))
    paths = [os.path.abspath(f"{prefix}_{v:05.1f}.png") for v in times]
    res = dict(ok=all(os.path.exists(x) for x in paths), previews=paths, times=times, duration=round(dur, 3),
               scale=info["scale"], seconds=round(time.time() - t, 1), warnings=vr["warnings"])
    if args.base64: res["images_base64"] = [base64.b64encode(open(x, "rb").read()).decode() for x in paths if os.path.exists(x)]
    _out(args, res, "\n".join(paths) + f"\n({res['seconds']} s, scale {info['scale']}, film {dur:.1f} s)")
    return 0 if res["ok"] else 3


def _auto_workers(frames, scale):
    from .parallel import mem_available_gb
    if frames < 480: return 1
    free = mem_available_gb() or 4.0
    per = 1.9 if scale >= 2 else 0.7
    return max(1, min(2, os.cpu_count() or 1, int(free // per)))


def cmd_render(args):
    S, base, vr = _load(args)
    from . import spec as SP, audio, film as FM
    sc = _scale(args, S, 2)
    t = time.time()
    if FM.is_film(S):
        only = [int(v) for v in args.only.split(",")] if args.only else ([] if args.assemble_only else None)
        try:
            with _quiet(args):
                res = FM.render(S, base, args.out, scale=sc, workers=args.workers, seed=args.seed, only=only,
                                assemble=(only is None) or args.assemble_only, force=args.force, encode=args.encode, no_audio=args.no_audio,
                                log=(lambda *a: print(*a, file=sys.stderr)) if args.json else print, lang=args.lang,
                                captions=(True if args.captions else (False if args.no_captions else None)))
        except Exception as e:
            _out(args, dict(ok=False, error=f"render failed: {e}"), f"render failed: {e}"); return 3
        res.update(ok=bool(res.get("out")) or only is not None, seconds=round(time.time() - t, 1), scale=sc, warnings=vr["warnings"])
        if res.get("out"): res["size_mb"] = round(os.path.getsize(res["out"]) / 1e6, 2)
        _out(args, res, f"{res.get('out', 'scene parts in ' + FM.parts_dir(args.out))}  ({res['seconds']} s)")
        return 0
    with _quiet(args): p, spec, info = SP.build(S, base=base, scale=sc, seed=args.seed, ctx=_ctx(args))
    if args.encode: spec["encode"] = args.encode
    workers = _auto_workers(info["frames"], sc) if args.workers == "auto" else int(args.workers)
    out = os.path.abspath(args.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.environ.get("TMPDIR"):        # / and /tmp may be RAM-backed: keep the encoder's temp file beside the output
        import tempfile; tempfile.tempdir = os.path.dirname(out)
    try:
        if workers > 1 and not args.range:
            from .parallel import render_parallel
            del p
            extra = [os.path.abspath(args.scene), "--scale", str(sc), "--base", base] + (["--seed", str(args.seed)] if args.seed is not None else []) \
                    + (["--ctx", os.path.abspath(args.ctx)] if args.ctx else [])
            enc = spec.get("encode", "delivery")
            os.environ.setdefault("PIGMENT_ENCODE", enc)        # v6.2: chunks are encoded final, then joined by stream copy (no re-encode)
            with _quiet(args):
                render_parallel(os.path.join(HERE, "_worker.py"), out, workers, extra_args=extra, gb_per_worker=1.9 if sc >= 2 else 0.7)
            if enc != "intermediate": _faststart(out)
        else:
            if args.range: os.environ["PIGMENT_RANGE"] = args.range
            with _quiet(args): p.render(out, spec)
    except Exception as e:
        _out(args, dict(ok=False, error=f"render failed: {e}"), f"render failed: {e}"); return 3
    res = dict(ok=os.path.exists(out), out=out, seconds=round(time.time() - t, 1), duration=round(spec["duration"], 3),
               frames=info["frames"], scale=sc, workers=workers, warnings=vr["warnings"])
    if S.get("audio") and not args.no_audio:
        res["audio"] = audio.mix_spec(S["audio"], base, out, spec["duration"])
    res["size_mb"] = round(os.path.getsize(out) / 1e6, 2) if res["ok"] else None
    _out(args, res, f"{out}  ({res['seconds']} s, {info['frames']} frames, scale {sc}, {workers} worker(s))")
    return 0 if res["ok"] else 3


def _faststart(path):
    """remux with the index up front (written on the local temp disk, then moved: faststart fails on JuiceFS)"""
    import subprocess, tempfile
    tmp = os.path.join(tempfile.gettempdir(), f"pigment_fs_{os.getpid()}.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-c", "copy", "-movflags", "+faststart", tmp])
    if r.returncode == 0: shutil.move(tmp, path)


def cmd_score(args):
    S, base, vr = _load(args)
    from . import score as SC, film as FM, spec as SP
    sc = (S.get("audio") or {}).get("score")
    if not sc: return _fail(args, "the scene has no audio.score block", 1)
    with _quiet(args):
        dur = FM.timeline(S, base)["duration"] if FM.is_film(S) else SP.build(S, base=base, scale=1)[1]["duration"]
    SC.write(sc, float(sc.get("duration", dur)), args.out)
    _out(args, dict(ok=True, out=os.path.abspath(args.out), seconds=dur), f"wrote {args.out} ({dur:.1f} s)")
    return 0


ENC_S = {1: 0.025, 2: 0.09}     # x264 delivery seconds per frame on the shared 2-CPU box (overlaps painting only partly)
DAB_S = 120e-6                  # seconds per painted dab at scale 1 (ribbon kernel + dirty-region relight), measured v6.2


def _estimate(p, spec, info, sc):
    """v6.2: time two real frames of the built (unpainted) scene instead of a flat per-frame guess; add the strokes'
    painting cost (dab count) and the encoder. Within ~25% on the v6 examples and the Dhruva scenes."""
    dur = spec["duration"]; f = 1.0 / spec["fps"]; ts = [dur * 0.8 + k * f for k in range(1, 4)]
    try:
        p.frame(dur * 0.8, spec); t = time.time()
        for x in ts: p.frame(x, spec)
        fc = (time.time() - t) / len(ts)
    except Exception:
        fc = PER_FRAME.get(sc, 0.6)
    dabs = sum(getattr(st, "n", 0) for st in p.strokes)
    paint = dabs * DAB_S * sc * sc
    enc = info["frames"] * ENC_S.get(sc, 0.09 * sc * sc)
    return dict(frame=round(fc, 3), paint=round(paint, 1), encode=round(enc, 1), dabs=int(dabs),
                total=round(info["frames"] * fc + paint + enc, 1))


def cmd_inspect(args):
    S, base, vr = _load(args)
    t = time.time()
    from . import film as FM
    if FM.is_film(S):
        from . import timing as TM
        lang = getattr(args, "lang", None)
        with _quiet(args): tl = FM.timeline(S, base, seed=args.seed, lang=lang)
        narr = TM.timing_opts(S.get("timing"))
        lines = [f"{args.scene}: film {tl['duration']:.2f} s, {len(tl['scenes'])} scenes @ {tl['fps']} fps"
                 + (f"  [narration timing: pad {narr['pad']}, lead {narr['lead']}, tail {narr['tail']}, lang {narr.get('lang') or 'all'}]" if narr else "")]
        for q in tl["scenes"]:
            lines.append(f"  scene {q['index']} {q['scene']:28s} {q['start']:7.2f} -> {q['end']:7.2f}  (xfade {q['xfade']}, {q['duration']} s)")
            if q.get("overrun"):
                lines.append(f"      warning: the painting goes on {q['overrun']} s after the narration-timed end (cut); end those passages / moves earlier")
                vr["warnings"].append(dict(level="warning", path=f"sequence[{q['index']}]", message=f"painting runs {q['overrun']} s past the narration-timed scene end"))
            for pq in q["passages"]: lines.append(f"      passage {pq['name']:22s} film {q['start'] + pq['start']:7.2f} -> {q['start'] + pq['end']:7.2f}")
        cues_out = []
        for c in FM.absolute_audio(S, tl, lang, base).get("narration", []):
            hit = FM.scene_at(tl, float(c["t"]))[-1]
            src = next((sc["cues"][c["id"]].get("source") for sc in tl["scenes"] if c.get("id") in (sc.get("cues") or {})), "")
            d = float(c.get("dur") or 0)
            lines.append(f"  cue {c.get('id', ''):8s} {float(c['t']):7.2f} -> {float(c['t']) + d:7.2f} ({d:4.1f} s {src or 'hand-set'})  scene {hit[0]} @ {hit[1]:.2f}  {c.get('text', '')[:52]}")
            cues_out.append(dict(id=c.get("id"), t=c["t"], dur=d, end=round(float(c["t"]) + d, 3), source=src, scene=hit[0], local=round(hit[1], 3), text=c.get("text")))
        for sc in tl["scenes"]: sc.pop("ctx", None)
        res = dict(tl, cues=cues_out, warnings=vr["warnings"], build_seconds=round(time.time() - t, 1))
        _out(args, res, "\n".join(lines)); return 0
    with _quiet(args): p, spec, info = _build(args, S, base, 2)
    sc = info["scale"]
    bs = round(time.time() - t, 2)
    est = _estimate(p, spec, info, sc)
    info.update(build_seconds=bs, strokes=len(p.strokes), layers=p.cv.names(), estimated_render_seconds=round(est["total"] + bs, 0),
                estimate=est, estimated_preview_seconds_per_still=round(est["frame"] * 2 + est["paint"] + bs, 1), warnings=vr["warnings"])
    lines = [f"{args.scene}: {info['duration']:.2f} s, {info['frames']} frames @ {info['fps']} fps, scale {sc}, seed {info['seed']}",
             f"  {info['strokes']} strokes on layers {', '.join(info['layers'])}; est. render ~{info['estimated_render_seconds']:.0f} s on 1 worker"]
    for q in info["passages"]: lines.append(f"  passage {q['name']:24s} {q['start']:7.2f} -> {q['end']:7.2f}  {q['strokes']:5d} strokes  {q['kind']}")
    for q in info["text"]: lines.append(f"  text    {q['t0']:7.2f} -> {q['t1']:7.2f}  [{q['style']}] {q['text']}")
    for q in info["lights"]: lines.append(f"  light   ({q['x']}, {q['y']}) from {q['t0']:.2f}")
    for q in info["events"]: lines.append(f"  event   {q}")
    _out(args, info, "\n".join(lines))
    return 0


def cmd_catalog(args):
    from .catalog import catalog
    from . import spec as SP
    c = catalog(SP.load(args.scene) if getattr(args, "scene", None) else None)
    txt = "\n".join([f"brushes: {', '.join(c['brushes'])}", f"media: {', '.join(c['media'])}", f"fonts: {', '.join(c['fonts'])}",
                     f"figure presets: {', '.join(c['figure_presets'])}", f"puppets: {', '.join(c['puppets'])}",
                     f"item types: {', '.join(c['item_types'])}", f"palette: {', '.join(c['palette'])}",
                     "creatures: " + ", ".join(f"{k} (poses {'/'.join(v['poses'])}" + (f"; variants {'/'.join(v['variants'])}" if v["variants"] else "") + ")"
                                               for k, v in c["creatures"].items()),
                     f"character kinds: {', '.join(c['character_kinds'])}  (scene 'characters')",
                     f"score parts: {', '.join(c['score_parts'])}"]
                    + [f"scene character {k}: {v}" for k, v in c.get("scene_characters", {}).items()] + [
                     "(use --json for parameters and defaults)"])
    _out(args, c, txt)
    return 0


def cmd_new(args):
    src = os.path.join(TEMPLATES, args.template + ".json")
    if not os.path.exists(src):
        names = sorted(f[:-5] for f in os.listdir(TEMPLATES) if f.endswith(".json"))
        _out(args, dict(ok=False, error=f"unknown template {args.template!r}", allowed=names), f"unknown template; choose from {names}"); return 2
    if os.path.exists(args.out) and not args.force:
        _out(args, dict(ok=False, error=f"{args.out} exists (use --force)"), f"{args.out} exists (use --force)"); return 2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    shutil.copy(src, args.out)
    _out(args, dict(ok=True, out=os.path.abspath(args.out), template=args.template), f"wrote {args.out} (template {args.template})")
    return 0


def cmd_schema(args):
    from . import validate as V
    if args.write:
        p = V.write_schema(); _out(args, dict(ok=True, path=p), f"wrote {p}")
    else:
        print(json.dumps(V.json_schema(), indent=1))
    return 0


def _quiet(args):
    """engine progress prints go to stderr when stdout carries JSON"""
    import contextlib
    return contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()


def cmd_mcp(args):
    from . import mcp_server
    mcp_server.main([])


def cmd_draft(args):
    from . import draft as DR
    if not os.path.exists(args.story): return _fail(args, f"no such file: {args.story}", 2)
    try:
        res = DR.draft(args.story, args.out, name=args.name, llm_cmd=args.llm_cmd, force=args.force, log=(lambda *a: None) if args.json else print)
    except DR.DraftError as e:
        return _fail(args, str(e), 1)
    _out(args, res, f"wrote {res['film']} ({len(res['scenes'])} scenes, {res['beats']} beats, {res['cues']} cues; validate: {'OK' if res['valid'] else 'INVALID'})"
         + ("" if res["valid"] else "\n" + "\n".join(f"  {e['path']}: {e['message']}" for e in res["errors"][:20])))
    return 0 if res["valid"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pigment-paint", description="pigment v6.3: code paints a canvas (performed painting to video)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_); s.set_defaults(fn=fn); s.add_argument("--json", action="store_true", help="machine-readable output")
        if name in ("validate", "preview", "render", "inspect", "score"):
            s.add_argument("--base", help="directory relative paths in the scene resolve against (default: the scene's)")
        return s
    s = add("validate", cmd_validate, "check a scene"); s.add_argument("scene"); s.add_argument("--strict", action="store_true", help="warnings fail too")
    s = add("preview", cmd_preview, "render stills"); s.add_argument("scene"); s.add_argument("--at", help="comma-separated seconds")
    s.add_argument("--out", default="previews"); s.add_argument("--scale", type=int); s.add_argument("--seed", type=int)
    s.add_argument("--base64", action="store_true", help="include the PNGs as base64 in --json output")
    s.add_argument("--lang", help="v6.3 film: preview with this language's cues"); s.add_argument("--ctx", help=argparse.SUPPRESS)
    s = add("render", cmd_render, "render a film"); s.add_argument("scene"); s.add_argument("out"); s.add_argument("--scale", type=int)
    s.add_argument("--workers", default="auto"); s.add_argument("--range", help="a:b fractions of the film"); s.add_argument("--seed", type=int)
    s.add_argument("--encode", choices=["delivery", "master", "draft", "intermediate"]); s.add_argument("--no-audio", action="store_true")
    s.add_argument("--only", help="film: render only these scene indices (e.g. 0,2); join later with --assemble-only")
    s.add_argument("--assemble-only", action="store_true", help="film: with --only, also join; alone: join cached scenes")
    s.add_argument("--force", action="store_true", help="film: re-render scenes even if cached")
    s.add_argument("--lang", help="v6.3 film: narrate and caption in this language (cue 'langs' variants, e.g. hi)")
    s.add_argument("--captions", action="store_true", help="v6.3 film: burn in captions (default: audio.captions)")
    s.add_argument("--no-captions", action="store_true", help="v6.3 film: no burned-in captions (the .srt is still written)")
    s.add_argument("--ctx", help=argparse.SUPPRESS)
    s = add("inspect", cmd_inspect, "timeline + cost"); s.add_argument("scene"); s.add_argument("--scale", type=int); s.add_argument("--seed", type=int)
    s.add_argument("--lang", help="v6.3 film: show the cues in this language"); s.add_argument("--ctx", help=argparse.SUPPRESS)
    s = add("catalog", cmd_catalog, "list the arsenal"); s.add_argument("--scene", help="also list this scene's own characters and their parts")
    s = add("draft", cmd_draft, "v6.3: draft a film from a story (text or beats JSON), locally, no cloud LLM"); s.add_argument("story")
    s.add_argument("-o", "--out", required=True, help="directory for the film + scene files (e.g. scenes/gajendra/)")
    s.add_argument("--name", help="film file name (default: the directory name)"); s.add_argument("--force", action="store_true", help="overwrite")
    s.add_argument("--llm-cmd", help="a command that reads the story on stdin and prints beats JSON (any local model / agent tool)")
    s = add("score", cmd_score, "write the scene's procedural score (audio.score) to a wav"); s.add_argument("scene"); s.add_argument("out")
    s = add("new", cmd_new, "scaffold a scene"); s.add_argument("out"); s.add_argument("--template", default="luminous"); s.add_argument("--force", action="store_true")
    add("mcp", cmd_mcp, "run the MCP server on stdio")
    s = add("schema", cmd_schema, "print/write the JSON Schema"); s.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
