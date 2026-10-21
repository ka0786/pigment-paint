"""
pigment-paint — command line.

  pigment-paint reference                          the JSON scene format
  pigment-paint check SCENE                        plan without painting: timeline, duration, or the error (JSON)
  pigment-paint preview SCENE PREFIX --at 4,11     stills at those seconds: PREFIX_004.0.png ...
  pigment-paint render SCENE OUT.mp4 [--scale 2] [--encode draft]
  pigment-paint mcp                                run the MCP server on stdio

SCENE is a .json file, or - to read the scene from stdin. Relative image paths in the scene resolve from the
scene file's folder (from the current folder for stdin); --base overrides that.
"""
import argparse, json, os, sys
from . import agent


def _scene(arg, base):
    if arg == "-":
        return json.load(sys.stdin), base or "."
    with open(arg) as f:
        return json.load(f), base or os.path.dirname(os.path.abspath(arg))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pigment-paint", description="Paint JSON scenes stroke by stroke and render them to video.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reference", help="print the JSON scene format")
    for name in ("check", "preview", "render"):
        s = sub.add_parser(name)
        s.add_argument("scene", help="scene .json file, or - for stdin")
        s.add_argument("--base", help="folder that relative image paths resolve from")
        if name == "preview":
            s.add_argument("prefix", help="output prefix: PREFIX_004.0.png ...")
            s.add_argument("--at", required=True, help="comma-separated seconds, e.g. 4,11")
        if name == "render":
            s.add_argument("out", help="output video, e.g. out.mp4")
            s.add_argument("--scale", type=int, help="override canvas.scale (2 = crisp, slower)")
            s.add_argument("--encode", choices=("delivery", "master", "draft"))
    sub.add_parser("mcp", help="run the MCP server on stdio")
    a = ap.parse_args(argv)

    if a.cmd == "reference":
        print(agent.reference()); return 0
    if a.cmd == "mcp":
        from .mcp_server import main as serve
        serve(); return 0
    scene, base = _scene(a.scene, a.base)
    if a.cmd == "check":
        info = agent.check(scene, base)
        print(json.dumps(info, indent=1)); return 0 if info["ok"] else 1
    if a.cmd == "preview":
        for path in agent.preview(scene, base, [float(t) for t in a.at.split(",")], a.prefix): print(path)
        return 0
    if a.cmd == "render":
        print(json.dumps(agent.render(scene, base, a.out, scale=a.scale, encode=a.encode))); return 0


if __name__ == "__main__":
    sys.exit(main())
