"""figure poses still: python3 scores/pose_test.py prefix"""
import sys; sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment.figures import seated, standing
cv = Canvas(640, 360, paper=(40, 34, 60), seed=2, scale=2); p = Painter(cv, seed=2)
pal = dict(shadow=(9, 8, 14), body=(30, 22, 28), lit=(210, 140, 86), rim=(255, 196, 128))
t = 0.2
for k, fig in enumerate([seated(110, 320, 1.4), standing(300, 330, 1.4), standing(460, 330, 1.4, facing=-1, step=0.8, arm=-0.7)]):
    t = fig.paint(p, t, light=(1.0, 0.1) if k != 2 else (-1.0, 0.1), palette=pal, hands=24, seed=k, speed=900) + 0.1
p.render(sys.argv[1], dict(duration=t + 0.5, fps=24, light=(-2.2, -2.2), elev=0.55), previews=[t + 0.4])
