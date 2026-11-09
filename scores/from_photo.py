"""Paint a reference photo coarse to fine with the arsenal: Flat block-in -> Filbert -> Round -> Rigger detail."""
import sys, math, time, numpy as np
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment import guide, rules as R

ROOT = __file__.rsplit("/scores", 1)[0]
REF = sys.argv[3] if len(sys.argv) > 3 else f"{ROOT}/refs/ref_tree.png"
W, H = 1280, 720
cv = Canvas(W, H, paper=(236, 228, 210), seed=21)
p = Painter(cv, seed=21); rng = p.rng
ref = guide.load_reference(REF, W, H)
t = time.time()
layers, plan = guide.plan_from_image(ref, radii=(22, 11, 5.5, 2.8), thresholds=(0.0, 0.07, 0.09, 0.12),
                                     max_steps=(5, 8, 12, 16), rng=rng)
print("plan", round(time.time() - t, 1), "s;", [(r, len(s)) for r, s in layers])

# the painter's choices per brush size: tool, body, how long that passage should take
SETUP = {22: (Flat, 0.5, 7.0), 11: (Filbert, 0.7, 8.0), 5.5: (Filbert, 0.8, 9.0), 2.8: (Round, 0.9, 10.0)}
prev = None
for R_, strokes in layers:
    Brush_, body, target = SETUP[R_]
    br = Brush_(R_)
    items = []
    total = 0.0
    for pts, r, col in strokes:
        L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        total += max(0.05, L / (240 + 30 * r)) + 0.02
    hands = max(1, int(math.ceil(total / target)))
    with p.passage(f"r{R_}", start=1.0 if prev is None else None, after=prev, gap=-0.6 if prev else 0, hands=hands, travel=4000, pause=0.02):
        for pts, r, col in strokes:
            c = tuple(np.clip(col * 255, 0, 255))
            L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            p.stroke(pts, br, Oil(c, body=body, pickup=0.1, opacity=0.97), size=r * 0.85,
                     dur=max(0.05, L / (240 + 30 * r)), taper=(0.15, 0.35), end_p=0.3, dry=0.25, wobble=0.25)
    prev = f"r{R_}"
spec = {"duration": p.ends[prev] + 3.0, "fps": 24, "light": (-2.4, -1.2), "elev": 0.55,
        "camera": ((1.0, .5, .5), (1.04, .48, .5))}
for r in p.log: print(r)
print("strokes", len(p.strokes), "duration", round(spec["duration"], 1))
if __name__ == "__main__":
    import cv2
    cv2.imwrite(f"{ROOT}/refs/plan_preview.png", cv2.cvtColor((np.clip(plan, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    prev_t = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] else None
    p.render(sys.argv[1], spec, previews=prev_t)
