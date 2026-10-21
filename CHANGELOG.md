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
