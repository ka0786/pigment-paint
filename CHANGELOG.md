# Pigment engine v3.x

## v3.0 crisp core
- `Canvas(W, H, scale=2)`: scores stay in logical 1280x720, sheets are 2560x1440 (supersampled).
- Sub-pixel dabs (bilinear stamp sampling), radius quantised to 0.25 px, edges >= 1 px.
- 6-level HDR bloom pyramid, hue-preserving filmic tonemap (cores go white-hot), static grain.
- Encode modes in spec `encode`: `delivery` (CRF 16 yuv420p), `master` (CRF 14 yuv444p10le), `draft`; `out_size` downscale.

## v3.1 ribbons + pigment
- `fast.lay_ribbon`: each stroke is one continuous ribbon; bristle streaks run its whole length; per-stroke
  coverage buffer, so joints never bead and impasto has no seams. `painter.RIBBONS = False` restores dab chains.
- Fan / Sponge / Knife and very short strokes still use dabs.
- Kubelka-Munk mixing (single constant, per channel) for Oil / Gouache over existing paint (`medium.km`).

## v3.2 moving sheets + figures
- `p.move(layer, t0, dur, dx=, dy=, scale=, rot=, pivot=)`: keyframed transform of a whole sheet (chainable).
- `p.sway(layer, amp=(ax, ay), period=, rot=, t0=)`: living drift.
- A moving sheet is lit on its own (cropped sprite), warped per frame and composited over the static stack,
  with its glow feeding the bloom. It can keep painting, fade and dissolve while it moves.
- `pigment/figures.py`: `Figure` built from capsules / ellipses / polygons, painted with form:
  body tone along the form, soft glazes wrapping across it toward a named light, drawn strokes on top,
  a fine contour and a rim of reflected light. `seated(x, ground_y, s)` preset.

## Run
    pip install -r requirements.txt
    SCALE=2 python3 scores/nachiketa.py out.mp4          # full film
    SCALE=2 python3 scores/nachiketa.py bench/nk 18,47   # stills
    python3 scores/ribbon_test.py bench/rib              # dab vs ribbon
    python3 scores/figure_test.py bench/fig              # figure + moving sheet
    python3 scores/bird_test.py bench/bird               # flapping flocks
    python3 scores/pose_test.py bench/pose               # seated / standing / striding

## v3.3 flocks + poses
- `p.flock(path, t0, dur, n=, size=, style="light"|"ink", strength=, flap=, glide=, spread=, lag=)`:
  birds fly a catmull path, redrawn every frame (anti-aliased, sub-pixel), so wings really beat:
  fast downstroke, slower upstroke, glides, formation scatter, gentle banking. "light" birds feed the bloom.
- `figures.standing(x, gy, s, facing, step, arm)`: a standing / striding figure (step and arm sample a walk).
- Tests: `scores/bird_test.py`, `scores/pose_test.py`.
- Nachiketa: faint dusk flock, birds leaving Death's door, a flock rising from the boy at "Arise, awake".

## v3.4 walkers + real bird silhouettes
- `p.walker(make, path, t0, dur, poses=8, cycle=, palette=, light=, box=, bob=, fade=)`: a painted walk cycle.
  `make(step, arm, facing)` returns a Figure (e.g. `figures.standing`); each stride phase is painted once with
  full form on its own small canvas (~0.3 s per pose), then the poses play in step as the figure travels the
  path, with a body bob over each planted foot. Hand-painted animation: the brushwork lives between frames.
- Birds: tapered, curved wings (quadratic shoulder-elbow-tip blade, trailing edge swept back), body and tail,
  filled with anti-aliased sub-pixel polygons. Light birds tuned below white-hot.
- Test: `scores/walk_test.py`. Nachiketa: the boy now walks in and sits, his seated form painted in place.

## v3.5 knees
- `figures.standing(..., knee=(near, far))`: a flexing knee comes forward and up, the shin folds back,
  the foot lifts and its toes drop.
- `p.walker` drives it: the swinging leg flexes (peak just after toe-off), the planted leg stays straight;
  make() may take a 4th argument (knees) and old 3-argument makers still work. Default film uses 12 poses.
