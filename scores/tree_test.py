"""stills of the new LineTree on its own: python3 scores/tree_test.py <out_prefix> t1,t2,..  (or out.mp4)"""
import sys, time
ROOT = __file__.rsplit("/scores", 1)[0]; sys.path.insert(0, ROOT)
from pigment import *
from pigment.trees import LineTree
t = time.time()
import os
cv = Canvas(1280, 720, paper=(12, 17, 40), seed=3, scale=int(os.environ.get("SCALE", "1"))); p = Painter(cv, seed=3)
T = LineTree(base=(640, 640), crown=(640, 290, 450, 220), seed=11, perch=(490, 330, 940))
print("geometry", round(time.time() - t, 2), "s nodes", len(T.N), "tips", len(T.tips))
with p.passage("tree", start=0.0):
    p.stroke([(40, 640), (1240, 641)], Rigger(1.0), Luminous((240, 196, 110), glow=0.1), at=0.0, dur=1.5, taper=(0, 0), end_p=1)
    end, lend = T.paint(LineTree.painter_put(p), 1.0, speed=80, twinkle=p.twinkle)
print("strokes", len(p.strokes), "tree ends", round(end, 1), "leaves end", round(lend, 1))
spec = dict(duration=lend + 2, fps=24, light=(-2.2, -1.4), elev=0.6)
out = sys.argv[1]
prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
p.render(out, spec, previews=prev)
print("render", round(time.time() - t, 1), "s")
