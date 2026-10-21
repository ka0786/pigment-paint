"""
pigment.agent — the operations an agent needs, shared by the CLI and the MCP server.

  reference()                           the JSON scene format, as text
  check(scene, base)                    plan the scene without painting: timeline, duration, strokes, or an error
  preview(scene, base, times, prefix)   paint up to each time and save a still; returns the PNG paths
  render(scene, base, out, ...)         paint and encode the whole film; returns the video path

`scene` is a dict (or a JSON string); `base` is the folder that relative image paths resolve from.
"""
import contextlib, json, os, sys, time
from . import score_json


def reference():
    return score_json.__doc__.strip()


def _load(scene):
    return json.loads(scene) if isinstance(scene, str) else scene


def _run(scene, base, out=None, previews=None):
    with contextlib.redirect_stdout(sys.stderr):    # the engine prints progress; stdout belongs to the CLI's JSON and MCP's protocol
        return score_json.run(os.path.join(os.path.abspath(base), "scene.json"), out, previews=previews, scene=_load(scene))


def check(scene, base="."):
    """plan only. Returns a dict with ok, duration, strokes and the passage timeline, or ok=False and the error."""
    try:
        p, spec = _run(scene, base)
    except Exception as e:                       # report, don't crash: the agent fixes the scene and tries again
        return dict(ok=False, error=f"{type(e).__name__}: {e}")
    timeline = [dict(name=r[0], start=float(r[1]), end=float(r[2]), strokes=int(r[3]))
                for r in p.log if len(r) == 4 and not isinstance(r[1], str)]
    return dict(ok=True, duration=round(float(spec["duration"]), 2), strokes=len(p.strokes), timeline=timeline)


def preview(scene, base, times, prefix):
    """still frames at the given seconds; times past the end are clamped to the last frame"""
    try:
        _, spec = _run(scene, base)
    except Exception as e:
        raise ValueError(f"{type(e).__name__}: {e}") from e
    last = (int(spec["duration"] * spec["fps"]) - 1) / spec["fps"]          # time of the final frame rendered
    times = sorted({min(float(t), last) for t in times})
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    _run(scene, base, prefix, previews=list(times))
    return [f"{prefix}_{t:05.1f}.png" for t in times if os.path.exists(f"{prefix}_{t:05.1f}.png")]


def render(scene, base, out, scale=None, encode=None):
    """the whole film. scale overrides canvas.scale (2 = crisp, slower); encode: delivery | master | draft"""
    S = dict(_load(scene))
    if scale is not None: S["canvas"] = dict(S.get("canvas", {}), scale=int(scale))
    if encode is not None: S["render"] = dict(S.get("render", {}), encode=encode)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    t = time.time()
    _, spec = _run(S, base, out)
    return dict(path=os.path.abspath(out), duration=round(float(spec["duration"]), 2), seconds=round(time.time() - t, 1))
