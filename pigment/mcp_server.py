"""
pigment MCP server (v6.0), stdio.  python -m pigment.mcp_server [--builtin]

Tools: catalog, validate_scene, inspect_scene, preview_scene, render_scene, draft_film, render_status.
A `scene` argument is a path to a .json/.yaml scene, or the scene itself (a JSON object or JSON string);
inline scenes are written to the work dir (PIGMENT_MCP_WORKDIR, default <repo>/mcp_work) and relative paths
inside them resolve against `base_dir` (default: the repo).

Every tool runs the CLI in a subprocess (`python -m pigment ... --json`), so a crash or a big render never
takes the server down, and memory is returned after each call. Uses the official `mcp` SDK when it imports
(v2 MCPServer or v1 FastMCP); otherwise (or with --builtin) a minimal JSON-RPC 2.0 stdio implementation of
initialize / tools/list / tools/call / ping.
"""
import base64, json, os, subprocess, sys, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("PIGMENT_MCP_WORKDIR", os.path.join(ROOT, "mcp_work"))
PROTOCOL = "2025-06-18"


def _cli(*args, timeout=1200):
    env = dict(os.environ); env.setdefault("TMPDIR", WORK)
    os.makedirs(WORK, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "pigment", *args, "--json"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    try: out = json.loads(r.stdout) if r.stdout.strip() else {}
    except json.JSONDecodeError: out = {"raw": r.stdout[-4000:]}
    if not isinstance(out, dict): out = {"result": out}
    out["exit_code"] = r.returncode
    if r.returncode not in (0, 1) and r.stderr: out["stderr"] = r.stderr[-3000:]
    return out


def _base(scene, base_dir):
    """--base for the CLI: inline scenes resolve relative paths against base_dir (default: the repo)"""
    inline = isinstance(scene, dict) or (isinstance(scene, str) and scene.lstrip().startswith("{"))
    return ["--base", os.path.abspath(base_dir or ROOT)] if (inline or base_dir) else []


def _scene(scene, base_dir=None):
    """path or inline scene -> path on disk"""
    if isinstance(scene, dict) or (isinstance(scene, str) and scene.lstrip().startswith("{")):
        S = scene if isinstance(scene, dict) else json.loads(scene)
        os.makedirs(os.path.join(WORK, "scenes"), exist_ok=True)
        p = os.path.join(WORK, "scenes", f"scene_{uuid.uuid4().hex[:8]}.json")
        with open(p, "w") as f: json.dump(S, f, ensure_ascii=False, indent=1)
        return p
    p = scene if os.path.isabs(scene) else os.path.join(base_dir or ROOT, scene)
    return p


# ------------------------------------------------------------------ tool implementations: -> (dict, [png paths])
def t_catalog():
    return _cli("catalog"), []


def t_validate(scene, base_dir=None, strict=False):
    return _cli("validate", _scene(scene, base_dir), *_base(scene, base_dir), *(["--strict"] if strict else [])), []


def t_inspect(scene, base_dir=None, scale=1):
    return _cli("inspect", _scene(scene, base_dir), *_base(scene, base_dir), "--scale", str(scale)), []


def t_preview(scene, at=None, out_dir=None, scale=1, seed=None, include_images=True, base_dir=None):
    out_dir = out_dir or os.path.join(WORK, "previews")
    args = ["preview", _scene(scene, base_dir), *_base(scene, base_dir), "--out", out_dir, "--scale", str(scale)]
    if at: args += ["--at", ",".join(str(v) for v in at) if isinstance(at, (list, tuple)) else str(at)]
    if seed is not None: args += ["--seed", str(seed)]
    r = _cli(*args)
    return r, (r.get("previews", []) if include_images else [])


JOBS = {}


def t_render(scene, out, scale=1, workers="1", seed=None, range=None, wait=False, base_dir=None):
    out = out if os.path.isabs(out) else os.path.join(base_dir or ROOT, out)
    args = [sys.executable, "-m", "pigment", "render", _scene(scene, base_dir), out, *_base(scene, base_dir), "--scale", str(scale), "--workers", str(workers), "--json"]
    if seed is not None: args += ["--seed", str(seed)]
    if range: args += ["--range", range]
    os.makedirs(WORK, exist_ok=True)
    if wait:
        env = dict(os.environ); env.setdefault("TMPDIR", WORK)
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env)
        try: res = json.loads(r.stdout)
        except Exception: res = {"raw": r.stdout[-3000:], "stderr": r.stderr[-3000:]}
        res["exit_code"] = r.returncode
        return res, []
    jid = uuid.uuid4().hex[:10]; log = os.path.join(WORK, f"render_{jid}.log"); res = os.path.join(WORK, f"render_{jid}.json")
    env = dict(os.environ); env.setdefault("TMPDIR", WORK)
    pr = subprocess.Popen(args, cwd=ROOT, stdout=open(res, "w"), stderr=open(log, "w"), env=env, start_new_session=True)
    JOBS[jid] = dict(pid=pr.pid, proc=pr, out=out, log=log, result=res, started=time.time())
    return dict(job=jid, status="running", out=out, log=log,
                hint="poll render_status(job) every 30-60 s; draft renders at scale 1 take ~0.1 s per frame"), []


def t_draft(story, out_dir, name=None, llm_cmd=None, force=False, beats=None):
    """v6.3: story text (a path or the text itself) or a beats object -> a validating film + scene files"""
    os.makedirs(WORK, exist_ok=True)
    if beats is not None:
        src = os.path.join(WORK, f"beats_{uuid.uuid4().hex[:8]}.json"); json.dump(beats, open(src, "w"), ensure_ascii=False)
    elif isinstance(story, str) and os.path.exists(story): src = story
    else:
        src = os.path.join(WORK, f"story_{uuid.uuid4().hex[:8]}.txt"); open(src, "w", encoding="utf-8").write(story or "")
    out_dir = out_dir if os.path.isabs(out_dir) else os.path.join(ROOT, out_dir)
    args = ["draft", src, "-o", out_dir] + (["--name", name] if name else []) + (["--llm-cmd", llm_cmd] if llm_cmd else []) + (["--force"] if force else [])
    return _cli(*args, timeout=1200), []


def t_status(job):
    J = JOBS.get(job)
    if J is None: return dict(job=job, status="unknown job"), []
    rc = J["proc"].poll()
    d = dict(job=job, out=J["out"], elapsed=round(time.time() - J["started"], 1))
    if rc is None:
        tail = open(J["log"]).read()[-400:] if os.path.exists(J["log"]) else ""
        d.update(status="running", log_tail=tail)
    else:
        try: d.update(json.load(open(J["result"])))
        except Exception: d["log_tail"] = open(J["log"]).read()[-2000:]
        d.update(status="done" if rc == 0 else "failed", exit_code=rc)
    return d, []


SCENE = {"description": "path to a scene .json/.yaml, or the scene object itself", "type": ["string", "object"]}
TOOLS = [
    ("catalog", t_catalog, "Everything a scene can use: brushes, media and their params, palette, fonts, figure presets, puppets "
                           "and joints, item types, every spec object's fields and defaults. Call this first.", {}, []),
    ("validate_scene", t_validate, "Validate a scene. Returns errors/warnings with the JSON path of each bad field, the allowed values "
                                   "and a did-you-mean. Fix every error before previewing.",
     {"scene": SCENE, "base_dir": {"type": "string"}, "strict": {"type": "boolean"}}, ["scene"]),
    ("inspect_scene", t_inspect, "Read a scene's timeline without painting anything: each passage with its start, end and stroke count, "
                                 "the text cues, the lights, the total duration and frame count, and the estimated render time in seconds. "
                                 "Use it after validate_scene to check pacing (what appears when) and to choose the times for preview_scene, "
                                 "and before render_scene to see how long a render will take at a given scale. Read-only and fast.",
     {"scene": SCENE,
      "base_dir": {"type": "string", "description": "folder that relative paths inside an inline scene resolve from"},
      "scale": {"type": "integer", "description": "1 = 1280x720 draft, 2 = supersampled final; changes the time estimate only"}}, ["scene"]),
    ("preview_scene", t_preview, "Render still frames at the given seconds (scale 1 = 1280x720, fast) and return their PNG paths and the "
                                 "images, so you can LOOK at the painting before rendering the film.",
     {"scene": SCENE, "at": {"type": "array", "items": {"type": "number"}}, "out_dir": {"type": "string"}, "scale": {"type": "integer"},
      "seed": {"type": "integer"}, "include_images": {"type": "boolean"}, "base_dir": {"type": "string"}}, ["scene"]),
    ("render_scene", t_render, "Render the film to MP4. By default starts a background job and returns its id (poll render_status); "
                               "wait=true blocks until done. scale 1 for drafts, 2 for final; workers '1', '2' or 'auto'.",
     {"scene": SCENE, "out": {"type": "string"}, "scale": {"type": "integer"}, "workers": {"type": "string"}, "seed": {"type": "integer"},
      "range": {"type": "string"}, "wait": {"type": "boolean"}, "base_dir": {"type": "string"}}, ["scene", "out"]),
    ("draft_film", t_draft, "v6.3: Draft a whole film from a story, locally (no cloud model): the story (a file path or the text; one sentence "
                            "per narration line works best, a first line '# Title' names it) or a beats object ({title, beats: [{text, setting, "
                            "time, season, subjects, actions, langs}]}) becomes a film file with narration timing, captions and a score plus one "
                            "scene file per setting, every visual placed on its cue. It validates and renders; refine it with the scene files.",
     {"story": {"type": "string", "description": "path to a story .txt/.json, or the story text"}, "out_dir": {"type": "string"},
      "name": {"type": "string"}, "llm_cmd": {"type": "string", "description": "optional local command that turns the story (stdin) into beats JSON"},
      "force": {"type": "boolean"}, "beats": {"type": "object"}}, ["out_dir"]),
    ("render_status", t_status, "Check a background render started by render_scene. Returns status 'running' (with elapsed seconds "
                                "and the tail of the render log), 'done' (with the MP4 output path and timing) or 'failed' (with the exit "
                                "code and the log tail to diagnose it). Poll it every 10 to 30 seconds until done or failed. Jobs live "
                                "in this server process, so an id from an earlier session returns 'unknown job'.",
     {"job": {"type": "string", "description": "the job id returned by render_scene"}}, ["job"]),
]


def _content(res, pngs):
    c = [{"type": "text", "text": json.dumps(res, indent=1, default=str)}]
    for pth in pngs:
        if os.path.exists(pth):
            c.append({"type": "image", "data": base64.b64encode(open(pth, "rb").read()).decode(), "mimeType": "image/png"})
    return c


# ------------------------------------------------------------------ builtin JSON-RPC stdio server
def serve_builtin(inp=sys.stdin, out=sys.stdout):
    by = {n: (fn, props, req, desc) for n, fn, desc, props, req in TOOLS}
    def send(o): out.write(json.dumps(o) + "\n"); out.flush()
    for line in inp:
        line = line.strip()
        if not line: continue
        try: msg = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}); continue
        mid, m = msg.get("id"), msg.get("method")
        if mid is None: continue                                  # notifications (initialized, cancelled)
        try:
            if m == "initialize":
                res = {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                       "serverInfo": {"name": "pigment", "version": "6.3"},
                       "instructions": "Write a scene spec -> validate_scene -> preview_scene at key times -> look -> fix -> render_scene. See AGENTS.md."}
            elif m == "ping": res = {}
            elif m == "tools/list":
                res = {"tools": [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": pr, "required": rq}}
                                 for n, fn, d, pr, rq in TOOLS]}
            elif m == "tools/call":
                n = msg["params"]["name"]; a = msg["params"].get("arguments") or {}
                if n not in by: raise KeyError(f"unknown tool {n}")
                r, pngs = by[n][0](**a)
                bad = isinstance(r, dict) and r.get("exit_code", 0) not in (0,)
                res = {"content": _content(r, pngs), "isError": bool(bad and n != "validate_scene")}
            else:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {m}"}}); continue
            send({"jsonrpc": "2.0", "id": mid, "result": res})
        except Exception as e:
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}})


# ------------------------------------------------------------------ official SDK
def make_sdk_server():
    try:
        from mcp.server.mcpserver import MCPServer as Srv, Image
    except ImportError:
        from mcp.server.fastmcp import FastMCP as Srv, Image
    srv = Srv("pigment", instructions="Write a scene spec -> validate_scene -> preview_scene -> look -> fix -> render_scene. See AGENTS.md.")
    def wrap(fn):
        def run(**kw):
            r, pngs = fn(**{k: v for k, v in kw.items() if v is not None})
            return [json.dumps(r, indent=1, default=str)] + [Image(path=p) for p in pngs if os.path.exists(p)]
        return run

    @srv.tool(description=TOOLS[0][2])
    def catalog() -> list:
        return wrap(t_catalog)()

    @srv.tool(description=TOOLS[1][2])
    def validate_scene(scene: str | dict, base_dir: str | None = None, strict: bool = False) -> list:
        return wrap(t_validate)(scene=scene, base_dir=base_dir, strict=strict)

    @srv.tool(description=TOOLS[2][2])
    def inspect_scene(scene: str | dict, base_dir: str | None = None, scale: int = 1) -> list:
        return wrap(t_inspect)(scene=scene, base_dir=base_dir, scale=scale)

    @srv.tool(description=TOOLS[3][2])
    def preview_scene(scene: str | dict, at: list[float] | None = None, out_dir: str | None = None, scale: int = 1,
                      seed: int | None = None, include_images: bool = True, base_dir: str | None = None) -> list:
        return wrap(t_preview)(scene=scene, at=at, out_dir=out_dir, scale=scale, seed=seed, include_images=include_images, base_dir=base_dir)

    @srv.tool(description=TOOLS[4][2])
    def render_scene(scene: str | dict, out: str, scale: int = 1, workers: str = "1", seed: int | None = None,
                     range: str | None = None, wait: bool = False, base_dir: str | None = None) -> list:
        return wrap(t_render)(scene=scene, out=out, scale=scale, workers=workers, seed=seed, range=range, wait=wait, base_dir=base_dir)

    @srv.tool(description=TOOLS[5][2])
    def draft_film(out_dir: str, story: str | None = None, name: str | None = None, llm_cmd: str | None = None,
                   force: bool = False, beats: dict | None = None) -> list:
        return wrap(t_draft)(story=story, out_dir=out_dir, name=name, llm_cmd=llm_cmd, force=force, beats=beats)

    @srv.tool(description=TOOLS[6][2])
    def render_status(job: str) -> list:
        return wrap(t_status)(job=job)
    return srv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--builtin" not in argv and os.environ.get("PIGMENT_MCP_BUILTIN") != "1":
        try:
            srv = make_sdk_server()
        except Exception as e:                       # SDK missing or its API moved: fall back
            print(f"pigment-mcp: SDK unavailable ({type(e).__name__}: {e}); using the builtin server", file=sys.stderr)
        else:
            srv.run("stdio"); return
    serve_builtin()


if __name__ == "__main__":
    main()
