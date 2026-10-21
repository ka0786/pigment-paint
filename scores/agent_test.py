"""agent interface check: the CLI, then the MCP server spawned over stdio and called like a real client.
   python3 scores/agent_test.py          (needs: pip install -e ".[mcp]")"""
import asyncio, json, os, subprocess, sys, tempfile
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

scene = json.load(open(os.path.join(ROOT, "scenes", "hello.json")))
tmp = tempfile.mkdtemp(prefix="pigment-test-")
cli = [sys.executable, "-m", "pigment.cli"]

# 1. CLI: stdout is clean JSON, errors come back as ok=false with exit code 1
r = subprocess.run(cli + ["check", "-"], input=json.dumps(scene), capture_output=True, text=True, cwd=ROOT)
info = json.loads(r.stdout); assert r.returncode == 0 and info["ok"] and info["duration"] > 5, r.stdout
bad = json.loads(json.dumps(scene).replace('"Flat"', '"Flatt"'))
r = subprocess.run(cli + ["check", "-"], input=json.dumps(bad), capture_output=True, text=True, cwd=ROOT)
assert r.returncode == 1 and "Flatt" in json.loads(r.stdout)["error"], r.stdout
r = subprocess.run(cli + ["render", "scenes/hello.json", os.path.join(tmp, "cli.mp4"), "--encode", "draft"],
                   capture_output=True, text=True, cwd=ROOT)
assert r.returncode == 0 and os.path.getsize(json.loads(r.stdout)["path"]) > 10_000, r.stdout + r.stderr
print("cli ok")


# 2. MCP over stdio: the progress the engine prints must not corrupt the protocol stream
async def mcp():
    params = StdioServerParameters(command=sys.executable, args=["-m", "pigment.cli", "mcp"], cwd=ROOT)
    async with Client(params) as c:
        names = sorted(t.name for t in (await c.list_tools()).tools)
        assert names == ["check_scene", "preview_scene", "render_scene", "scene_reference"], names
        ref = await c.call_tool("scene_reference", {})
        assert "passages" in ref.content[0].text
        chk = await c.call_tool("check_scene", {"scene": scene, "base_dir": ROOT})
        assert not chk.is_error and chk.structured_content["ok"], chk
        prev = await c.call_tool("preview_scene", {"scene": scene, "times": [4, 999], "base_dir": ROOT})
        imgs = [b for b in prev.content if b.type == "image"]
        assert len(imgs) == 2 and imgs[0].mime_type == "image/png", prev
        out = os.path.join(tmp, "mcp.mp4")
        ren = await c.call_tool("render_scene", {"scene": scene, "out_path": out, "base_dir": ROOT, "encode": "draft"})
        assert not ren.is_error and os.path.getsize(out) > 10_000, ren
    print("mcp ok:", ", ".join(names))

asyncio.run(mcp())
print("all checks passed")
