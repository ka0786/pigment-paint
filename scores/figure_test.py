"""modelled figure + moving sheet test: python3 scores/figure_test.py prefix"""
import sys, math
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment.figures import seated
cv = Canvas(640, 360, paper=(16, 16, 34), seed=2, scale=2); p = Painter(cv, seed=2)
p.layer("fig"); p.layer("float")
fig = seated(220, 300, s=2.0)
te = fig.paint(p, 0.2, light=(1.0, 0.25), layer="fig", speed=1400)
print("figure ends", te)
with p.passage("f", start=0.2, layer="float"):
    p.stroke([(470, 120), (520, 90), (560, 130), (520, 170), (470, 120)], Rigger(1.2), Luminous((242, 198, 112), glow=0.2), speed=200)
p.sway("float", amp=(6, 10), period=3.0, rot=0.08)
p.move("float", 4.0, 3.0, dx=-120, dy=40, scale=1.4)
p.render(sys.argv[1], dict(duration=te + 1, fps=24, light=(-2.2, -2.2), elev=0.55), previews=[3.0, te + 0.9])
