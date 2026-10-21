"""
pigment-paint MCP server (stdio). An agent writes a JSON scene, checks it, looks at preview stills, then renders.

  scene_reference()                              the JSON scene format
  check_scene(scene, base_dir)                   timeline and duration without painting, or the error to fix
  preview_scene(scene, times, base_dir)          paints up to each time and returns the stills as images
  render_scene(scene, out_path, base_dir, ...)   the whole film as a video file

Install with:  pip install "pigment-paint[mcp]"      Run with:  pigment-paint mcp
"""
import os, tempfile
from typing import NotRequired, TypedDict
from mcp.server.mcpserver import MCPServer, Image
from . import agent

server = MCPServer(
    "pigment-paint",
    instructions="Paint with code. Read scene_reference once, write a JSON scene, call check_scene until it is ok, "
                 "look at preview_scene stills and adjust, then render_scene. Coordinates are pixels on the canvas; "
                 "relative image paths resolve from base_dir.")


class Passage(TypedDict):
    name: str
    start: float
    end: float
    strokes: int


class CheckResult(TypedDict):
    ok: bool
    duration: NotRequired[float]
    strokes: NotRequired[int]
    timeline: NotRequired[list[Passage]]
    error: NotRequired[str]


class RenderResult(TypedDict):
    path: str
    duration: float
    seconds: float


@server.tool()
def scene_reference() -> str:
    """The JSON scene format: canvas, render settings, passages, item types (stroke, handwriting, photo, twinkle),
    layers, opacity and fades, brushes and media."""
    return agent.reference()


@server.tool(structured_output=True)
def check_scene(scene: dict, base_dir: str = ".") -> CheckResult:
    """Plan a scene without painting it. Returns ok, duration (s), stroke count and the passage timeline,
    or ok=false with the error to fix. Cheap: call it after every edit."""
    return agent.check(scene, base_dir)


@server.tool()
def preview_scene(scene: dict, times: list[float], base_dir: str = ".") -> list[Image]:
    """Paint the scene up to each time (seconds) and return those stills as images, to look at the work in progress.
    Times past the end show the finished painting. Takes seconds to a minute, depending on the scene."""
    prefix = os.path.join(tempfile.mkdtemp(prefix="pigment-"), "still")
    return [Image(path=p) for p in agent.preview(scene, base_dir, times, prefix)]


@server.tool(structured_output=True)
def render_scene(scene: dict, out_path: str, base_dir: str = ".", scale: int | None = None, encode: str | None = None) -> RenderResult:
    """Render the whole scene to a video file (mp4) at out_path. scale=2 paints a 2x sheet for crisp edges (slower);
    encode is delivery (default), master or draft. Can take minutes for long or 2x scenes."""
    return agent.render(scene, base_dir, out_path, scale=scale, encode=encode)


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
