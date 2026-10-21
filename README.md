# pigment-paint

**A painting engine for code and AI agents.** You (or an agent) write what to paint and when, as a JSON scene
or a short Python score. Pigment performs it stroke by stroke on a simulated canvas, with real brushes and
media, and renders the performance to video. The painting is *performed*, not generated: every frame is the
paint that has been laid down so far.

<p align="center">
  <img src="docs/demos/monalisa.gif" width="260" alt="The Mona Lisa painted from a reference, coarse to fine">
  &nbsp;
  <img src="docs/demos/tara.gif" width="480" alt="Tara and the Little Light: a firefly guides a lost rabbit home">
</p>

> Private preview, version 0.3.5. Interfaces may still change.

## What it does

- **Paints like a painter.** Strokes press in and lift off, run dry, skip on the paper's tooth, wobble with the
  hand and slow down on curves. Several "hands" work a passage in parallel and travel between strokes.
- **Real media on a physical canvas.** Watercolour that stays wet, spreads, granulates and dries with dark edges;
  ink; charcoal and chalk that catch the paper grain; matte gouache; oil with impasto ridges lit by a moving light;
  gold leaf that glints; light that glows. Opaque paints mix like pigment (Kubelka-Munk), so blue over yellow goes green.
- **Paints from a photo.** Give it a reference image and it plans coarse-to-fine strokes that follow the forms
  (Hertzmann 1998), big brushes blocking in and small ones only where detail lives.
- **Tells stories.** Sheets that move, sway and dissolve, erasure over time, titles and per-word subtitles,
  drifting motes, glowing line trees that grow, modelled figures that sit, stand and walk, flocks of birds that
  really beat their wings.
- **Made for agents.** A JSON scene is plain text a language model can write; the agent is the director.

| | | |
|---|---|---|
| ![A photo of a tree, painted in oil](docs/demos/tree.gif) | ![Nachiketa: the boy walks to the door of Death](docs/demos/nachiketa.gif) | ![A painted walk cycle](docs/demos/walk.gif) |
| Painting from a photo (`scenes/photo_tree.json`) | *Nachiketa*, a painted film (`scores/nachiketa.py`) | Hand-painted walk cycle (`scores/walk_test.py`) |

## Install

Requires Python 3.10+ and `ffmpeg` on your PATH (for video output).

```bash
git clone https://github.com/lftibw/pigment-paint.git
cd pigment-paint
python3 -m venv .venv
.venv/bin/pip install -e .
```

The first run compiles the numba kernels, so it takes a few extra seconds.

## Quick start

Render a JSON scene to video, or to still frames at chosen seconds:

```bash
.venv/bin/python run_scene.py scenes/hello.json hello.mp4
.venv/bin/python run_scene.py scenes/hello.json out/hello 4,11
```

Run a Python score:

```bash
.venv/bin/python scores/hello.py hello.mp4
SCALE=1 .venv/bin/python scores/tara_firefly.py tara.mp4          # SCALE=1: quick 720p draft, SCALE=2: final
```

## A JSON scene

A scene is a canvas, render settings and a list of **passages**. Each passage is a group of strokes painted by
one or more hands; it starts at a time (`start`) or after another passage (`after` plus `gap`).
This is `scenes/hello.json`, shortened:

```json
{
 "canvas": {"width": 640, "height": 360, "paper": [236, 228, 210], "seed": 1},
 "render": {"fps": 24, "tail": 1.5},
 "passages": [
  {"name": "wash", "start": 0.3, "hands": 4, "items": [
    {"type": "stroke", "path": [[-60, 40], [700, 46]], "brush": "Mop", "size": 30,
     "medium": {"type": "Watercolor", "color": [110, 150, 205]}, "speed": 1100, "taper": [0.02, 0.02], "end_p": 1}
  ]},
  {"name": "hill", "after": "wash", "gap": 0.2, "hands": 4, "items": [
    {"type": "stroke", "path": [[-60, 300], [160, 250], [330, 270], [480, 240], [700, 290]], "smooth": 8,
     "brush": "Flat", "size": 26, "medium": {"type": "Oil", "color": [86, 128, 80], "body": 0.25}, "speed": 500}
  ]},
  {"name": "words", "after": "hill", "gap": 0.2, "items": [
    {"type": "handwriting", "text": "hello, pigment", "x": 40, "y": 190, "height": 34,
     "brush": "Rigger", "size": 1.2, "medium": {"type": "Ink", "color": [50, 40, 40]}, "speed": 220}
  ]}
 ]
}
```

### Scene reference

| Key | Meaning |
|---|---|
| `canvas` | `width`, `height` (logical px), `paper` colour or `"auto"` (toned from the photo), `seed`, `scale` (1, or 2 to supersample) |
| `render` | `fps`, `tail` (seconds held after the last stroke), `light` (start/end angle of the raking light), `elev`, `camera` (`[[zoom, cx, cy], [zoom, cx, cy]]` over the film) |
| `passages[]` | `name`, `start` or `after` + `gap`, `hands`, `travel`, `pause`, `layer`, `items` |
| `layers[]` | sheets above the base: `{"name": "veil", "opacity": 1.0}`; a passage paints on one with `"layer": "veil"` |
| `opacity[]` | dissolve or return a whole sheet: `{"layer", "after" or "t0", "gap", "dur", "to"}` |
| `fades[]` | take paint away over time: `{"after" or "t0", "dur", "keep", "passage" or "rect", "what": ["paint", "light"], "layer"}` |

Item types:

| `type` | Fields |
|---|---|
| `stroke` | `path` (points), `smooth` (catmull-rom samples), `closed`, `brush`, `size`, `medium`, `speed` or `dur`, `taper`, `end_p`, `load`, `dry`, `drybrush`, `wobble`, `spacing` |
| `handwriting` | `text`, `x`, `y`, `height`, `font` (Hershey font name, default `scripts`), `brush`, `size`, `medium`, `speed` |
| `photo` | `image`, `layers` (one per brush size: `radius`, `threshold`, `max_steps`, `brush`, `body`, `seconds`, `size`), `pickup`, `spacing`, `overshoot`, `lights` |
| `twinkle` | `x`, `y`, `color`, `radius`, `t0`, `period`, `amp`, `strength` |

Coordinates are pixels; add `"frac": true` to an item to give them as fractions of the canvas.

**Brushes:** `Round`, `Flat`, `Filbert`, `Rigger` (liner), `Fan`, `Sponge`, `Knife` (palette knife), `Mop` (wash).

**Media** (`"medium": {"type": ..., "color": [r, g, b], ...}`):

| Medium | Behaviour | Main parameters |
|---|---|---|
| `Watercolor` | transparent and wet: flows, blooms, dark rims, granulates | `water`, `strength` |
| `Ink` | transparent, dries at once | `strength` |
| `Charcoal` | transparent, catches only the paper's peaks | `strength` |
| `Chalk` | opaque pale pastel on the peaks | `opacity` |
| `Gouache` | opaque and matte | `opacity`, `body` |
| `Oil` | opaque, glossy, impasto, mixes into wet paint | `opacity`, `body`, `pickup` |
| `GoldLeaf` | metallic, glints as the light moves | |
| `Light` | emits light (glow) | `intensity` |
| `Luminous` | a crisp opaque line that also glows | `glow`, `opacity` |

## The Python API

Scores give you everything in JSON plus motion, type and living things. Condensed from `scores/hello.py` (`ring` and `small_loop` are lists of points):

```python
from pigment import Canvas, Painter, Mop, Rigger, Gouache, Luminous, Light

cv = Canvas(640, 360, paper=(14, 20, 46), seed=1)            # logical size; scale=2 supersamples
p = Painter(cv, seed=1)

with p.passage("sky", start=0.0, hands=6):                    # a passage is a group of strokes
    for y in range(-10, 380, 28):
        k = y / 360
        col = (int(16 + 30 * k), int(22 + 26 * k), int(50 + 50 * k))
        p.stroke([(-90, y), (730, y + 6)], Mop(34), Gouache(col, opacity=0.85, body=0.0), speed=2400,
                 taper=(0.02, 0.02), end_p=1)                 # a wash keeps full width to the edges

with p.passage("moon", after="sky", gap=0.2, layer="lines"):  # "lines" is a sheet above the paint
    p.stroke(ring, Rigger(1.2), Luminous((220, 232, 255), glow=0.3), dur=1.2, taper=(0, 0), end_p=1)
    p.stroke(small_loop, Mop(26), Light((220, 232, 255), intensity=0.05), dur=1.0)

p.flock([(-20, 200), (300, 150), (660, 120)], t0=3.0, dur=5.0, n=5, size=8)
p.text("hello, pigment", 320, 300, 3.5, 8.5, size=30, color=(246, 238, 222), glow=0.3)
p.render("hello.mp4", dict(duration=9.0, fps=24, light=(-2.4, -1.5), elev=0.55))
```

| Call | What it does |
|---|---|
| `p.passage(name, start= / after=, gap=, hands=, layer=)` | context manager grouping strokes; returns when they are scheduled |
| `p.stroke(path, brush, medium, speed= / dur=, at=, taper=, ...)` | one stroke; `at=` fixes its start time, bypassing the hands |
| `p.layer(name)`, `p.opacity(name, t0, dur, to)` | add a sheet; dissolve or return it |
| `p.move(name, t0, dur, dx=, dy=, scale=, rot=)`, `p.sway(name, amp=, period=)` | move a whole sheet (it may keep painting while it moves) |
| `p.fade(t0, dur, keep=, passage= / rect= / mask=)` | take paint and light away over time |
| `p.text(text, x, y, t0, t1, size=, font=, glow=, per_word=, shade=)` | titles and subtitles over the painting (fonts in `pigment/fonts/`) |
| `p.air(n, color, t0=, region=, vel=)`, `p.twinkle(x, y, color, radius, t0)` | drifting motes, fireflies, stars |
| `p.flock(path, t0, dur, n=, size=, style="light" or "ink")` | birds that fly a path and beat their wings |
| `p.walker(make, path, t0, dur, poses=, cycle=)` | a painted walk cycle from `figures.standing` poses |
| `trees.LineTree(...).paint(...)`, `figures.seated(...)`, `figures.standing(...)` | a glowing tree that grows; figures painted with form |
| `p.render(out, spec, previews=None)` | perform and encode; `previews=[t, ...]` saves stills instead |

`spec` takes `duration`, `fps`, `light`, `elev`, `camera`, `glow_cap`, `white`, `grain`, `bloom`, `encode`
(`"delivery"`, `"master"` or `"draft"`) and `out_size`.

## Examples

| File | What it is |
|---|---|
| `scenes/hello.json`, `scores/hello.py` | the smallest scene and score |
| `scenes/photo_monalisa.json` | the *Mona Lisa*, painted from a public-domain scan at 2x |
| `scenes/photo_tree.json` | an oil painting of a tree from a photo, with a signature |
| `scores/tara_firefly.py` | *Tara and the Little Light*, a 53-second bedtime story |
| `scores/nachiketa.py` | *Nachiketa* (Katha Upanishad), a 68-second painted film |
| `scores/*_test.py` | ribbons, figures, poses, birds, walk cycles, trees, painter checks |

## Performance

- Strokes are laid by numba kernels. On a laptop, the 720x1080 Mona Lisa previews in about 20 seconds at 1x and 35 seconds at 2x.
- `SCALE=2` (or `"scale": 2`) paints on a 2x sheet for crisp edges; expect roughly 2-4x the time.
- Pass still times to preview a scene in seconds before rendering the full video.

## Roadmap

- A command-line tool and an MCP server, so agents can paint without writing files by hand.
- More storytelling building blocks and a gallery of scenes.

## Licence

MIT, see `LICENSE`. The bundled fonts keep their own licence, the SIL Open Font License 1.1
(`pigment/fonts/OFL.txt`).

## Credits

- Fonts: Cormorant Garamond, EB Garamond, Noto Serif Devanagari, under the SIL Open Font License 1.1
  (see `pigment/fonts/`).
- Handwriting uses the Hershey fonts, created by Dr. A. V. Hershey at the U.S. National Bureau of Standards,
  through the `Hershey-Fonts` package (MIT).
- `refs/ref_monalisa.jpg`: Leonardo da Vinci's *Mona Lisa* (public domain), C2RMF scan via Wikimedia Commons.
- `refs/ref_tree.png`: AI-generated with Google AI.
- Photo-guided painting follows Hertzmann, *Painterly Rendering with Curved Brush Strokes of Multiple Sizes* (1998).
