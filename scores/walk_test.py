"""painted walk cycle test: python3 scores/walk_test.py prefix"""
import sys, time; sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment.figures import standing
cv = Canvas(640, 360, paper=(40, 34, 60), seed=2, scale=2); p = Painter(cv, seed=2)
with p.passage("ground", start=0.0, hands=4):
    for y in range(300, 362, 6):
        p.stroke([(0, y), (640, y + 2)], Flat(5), Oil((34, 28, 30), opacity=0.9), speed=1500)
pal = dict(shadow=(9, 8, 14), body=(30, 22, 28), lit=(210, 140, 86), rim=(255, 196, 128))
t = time.time()
p.walker(lambda st, ar, f, kn=(0, 0): standing(55, 194, 1.2, facing=f, step=st, arm=ar, knee=kn), [(40, 302), (320, 300), (620, 302)], 0.8, 8.0,
         poses=12, cycle=1.1, palette=pal, box=(110, 200), seed=3)
print("poses painted in %.1f s" % (time.time() - t))
p.render(sys.argv[1], dict(duration=9.0, fps=24, light=(-2.2, -2.2), elev=0.55), previews=[2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])
