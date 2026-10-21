# pigment-paint

A painting engine for code and AI agents. A script or a JSON scene says what to paint and when; Pigment
performs it stroke by stroke on a simulated canvas (watercolour, ink, gouache, oil with impasto, gold leaf,
light) and renders the performance to video.

> Private preview. Full documentation and demos come next.

## Quick start

    python3 -m venv .venv && .venv/bin/pip install -e .
    .venv/bin/python run_scene.py scenes/photo_monalisa.json out/ml 30,60     # preview stills
    .venv/bin/python run_scene.py scenes/photo_monalisa.json monalisa.mp4     # full video
    SCALE=1 .venv/bin/python scores/tara_firefly.py tara.mp4                  # a short painted story

Needs `ffmpeg` on the PATH for video output.

## Layout

| Path | What it is |
|---|---|
| `pigment/` | the engine: canvas physics, brushes and media, painter and scheduler, photo guide, trees, figures |
| `run_scene.py`, `scenes/` | JSON scenes, the format an agent writes |
| `scores/` | Python scores: *Nachiketa*, *Tara and the Little Light*, and engine tests |
| `refs/` | reference images the scenes paint from |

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
