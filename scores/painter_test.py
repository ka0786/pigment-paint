"""painter checks: asymmetric wingbeat, and walker not swallowing TypeErrors. python3 scores/painter_test.py"""
import sys, math
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
import numpy as np
from pigment import Canvas, Painter
from pigment.figures import standing

cv = Canvas(320, 180, paper=(16, 16, 34), seed=1); p = Painter(cv, seed=1)

# 1. wingbeat: sample one beat of one bird (no glide), measure the wing-tip height over time
p.flock([(20, 90), (300, 90)], t0=0.0, dur=100.0, n=1, flap=1.0, glide=0.0, seed=3)
F = p.flocks[0]
ts = np.linspace(10.0, 11.0, 400, endpoint=False)
tip = np.array([p._bird_shapes(F, t)[0][0][0][:, 1].min() for t in ts])   # top of left wing, screen y (smaller = higher)
hi, lo = tip.argmin(), tip.argmax()
down = ((lo - hi) % len(ts)) / len(ts); up = 1 - down
print(f"downstroke {down:.2f} of the beat, upstroke {up:.2f}")
assert down < 0.45, "downstroke should be clearly faster than the upstroke (designed 40%)"

# 2a. old 3-argument makers still work
p.walker(lambda step, arm, facing: standing(60, 194, s=1.0, facing=facing, step=step, arm=arm), [(20, 170), (300, 170)], 0, 5, poses=2)
print("3-arg maker ok")

# 2b. a bug inside a 4-argument maker surfaces instead of silently dropping the knees
def buggy(step, arm, facing, knees):
    raise TypeError("bug inside make")
try:
    p.walker(buggy, [(20, 170), (300, 170)], 0, 5, poses=2)
except TypeError as e:
    assert "bug inside make" in str(e); print("4-arg maker bug surfaces:", e)
else:
    raise AssertionError("TypeError inside make() was swallowed")
print("all checks passed")
