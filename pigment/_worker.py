"""one chunk of a parallel spec render (pigment.parallel runs: python _worker.py part.mp4 scene.json [--scale S] [--seed N];
PIGMENT_RANGE / PIGMENT_ENCODE come from the environment)"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pigment import spec as SP
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("scene"); ap.add_argument("--scale", type=int, default=1)
ap.add_argument("--seed", type=int); ap.add_argument("--base")
a = ap.parse_args()
p, spec, info = SP.build(SP.load(a.scene), base=a.base or os.path.dirname(os.path.abspath(a.scene)), scale=a.scale, seed=a.seed)
p.render(a.out, spec)
