"""flapping flock test: python3 scores/bird_test.py prefix"""
import sys; sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
cv = Canvas(640, 360, paper=(16, 16, 34), seed=2, scale=2); p = Painter(cv, seed=2)
p.flock([(-40, 200), (200, 140), (420, 120), (700, 80)], 0.3, 6.0, n=5, size=10, seed=1)
p.flock([(680, 260), (400, 230), (-60, 250)], 0.5, 7.0, n=3, size=7, style="ink", strength=1.0, seed=3)
p.render(sys.argv[1], dict(duration=7.0, fps=24, light=(-2.2, -2.2), elev=0.55), previews=[2.0, 2.15, 2.3, 4.0])
