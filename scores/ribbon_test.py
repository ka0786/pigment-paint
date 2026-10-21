"""dab chain vs ribbon (+KM) swatches: python3 scores/ribbon_test.py out_prefix"""
import sys, math
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
import numpy as np
from pigment import *
from pigment import painter as PM, rules as R

def sheet(ribbon, out):
    PM.RIBBONS = ribbon
    cv = Canvas(640, 400, paper=(236, 228, 210), seed=1, scale=2); p = Painter(cv, seed=1)
    with p.passage("a", start=0):
        for i, col in enumerate([(200, 60, 40), (230, 190, 40), (40, 90, 170)]):
            y = 50 + i * 28
            p.stroke(R.bezier((30, y), (150, y - 20), (290, y + 5), 30), Flat(12), Oil(col, body=0.8), speed=900, drybrush=0.5 if i == 2 else 0)
        # KM: blue over yellow
        p.stroke(R.bezier((340, 40), (460, 30), (610, 60), 30), Round(16), Gouache((240, 210, 30), opacity=0.9), speed=900)
        p.stroke(R.bezier((470, 10), (480, 70), (500, 130), 30), Round(14), Gouache((30, 70, 200), opacity=0.55), speed=900, at=1.0)
        for k in range(5):
            p.stroke(R.bezier((40, 170 + k * 14), (200, 140 + k * 20), (300, 230 + k * 6), 40), Rigger(0.8 + k * 0.3), Ink((20, 20, 30), strength=0.5), speed=600)
        for k in range(4):
            p.stroke([(340 + k * 70, 330), (360 + k * 70, 170), (400 + k * 60, 140)], Rigger(1.0 + k * 0.4), Luminous((242, 198, 112), glow=0.08), speed=600)
        p.stroke(R.bezier((30, 300), (160, 360), (300, 300), 30), Filbert(14), Oil((60, 120, 80), body=0.9, pickup=0.6), speed=700, drybrush=0.6)
    p.render(out, dict(duration=9.0, fps=24, light=(-2.2, -2.2), elev=0.55), previews=[8.9])

sheet(False, sys.argv[1] + "_dab")
sheet(True, sys.argv[1] + "_ribbon")
