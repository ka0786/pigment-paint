"""v4 dressed figure test, old vs new side by side: python3 scores/dressed_test.py prefix"""
import sys
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment.figures import seated, seated_dressed, paint_dressed, SKIN
cv = Canvas(640, 360, paper=(20, 18, 40), seed=2, scale=2); p = Painter(cv, seed=2)
p.layer("fig")
t1 = seated(150, 300, s=2.0).paint(p, 0.2, light=(1.0, 0.15), layer="fig", speed=1600, palette=SKIN)
t2 = paint_dressed(p, seated_dressed(420, 300, s=2.0), 0.2, light=(1.0, 0.15), layer="fig", speed=1600)
te = max(t1, t2); print("ends", te)
p.render(sys.argv[1], dict(duration=te + 1, fps=24, light=(-2.2, -2.2), elev=0.55), previews=[te + 0.9])
