"""the smallest Python score: a painted night, a glowing moon, a flock and a title.
   python3 scores/hello.py hello.mp4          video
   python3 scores/hello.py out/hello 4,7      stills at 4 s and 7 s"""
import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import Canvas, Painter, Mop, Rigger, Gouache, Luminous, Light

cv = Canvas(640, 360, paper=(14, 20, 46), seed=1)            # logical size; scale=2 supersamples
p = Painter(cv, seed=1)

with p.passage("sky", start=0.0, hands=6):                    # a passage is a group of strokes; hands paint in parallel
    for y in range(-10, 380, 28):
        k = y / 360
        col = (int(16 + 30 * k), int(22 + 26 * k), int(50 + 50 * k))
        p.stroke([(-90, y), (730, y + 6)], Mop(34), Gouache(col, opacity=0.85, body=0.0), speed=2400,
                 taper=(0.02, 0.02), end_p=1)     # a wash keeps full width to the edges

ring = [(500 + 26 * math.cos(a), 90 + 26 * math.sin(a)) for a in np.linspace(-math.pi / 2, 1.5 * math.pi, 64)]
with p.passage("moon", after="sky", gap=0.2, layer="lines"):  # "lines" is a sheet above the paint
    p.stroke(ring, Rigger(1.2), Luminous((220, 232, 255), glow=0.3), dur=1.2, taper=(0, 0), end_p=1)
    p.stroke([(500 + 6 * math.cos(a), 90 + 6 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24)],
             Mop(26), Light((220, 232, 255), intensity=0.05), dur=1.0)

p.flock([(-20, 200), (300, 150), (660, 120)], t0=3.0, dur=5.0, n=5, size=8)     # birds redrawn every frame
p.text("hello, pigment", 320, 300, 3.5, 8.5, size=30, color=(246, 238, 222), glow=0.3)

spec = dict(duration=9.0, fps=24, light=(-2.4, -1.5), elev=0.55)
prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
p.render(sys.argv[1], spec, previews=prev)
