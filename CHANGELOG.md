# Unreleased

- `draft`: each story gets its own skyline, layout, camera move, line colour and key (all drawn from the title, so a
  story still drafts the same way every time). Villages, palaces, mountains, rivers and seas have their own far shapes;
  `boy`, `king`, `sage`, `tree` and `stars` are now painted; `rain` and `winter` bring weather; the cast resets when the
  place changes.
- Occluder masks build about 9x faster (same picture).
- Films: a cue with a `speaker` but no `wav` no longer stops a film render.
- Films: each scene now gets the film's cues, so multi-scene films render again; `validate` knows the film's cue ids;
  audio is cut to the video's length instead of the shorter stream.
- Open-source housekeeping: contributing guide, code of conduct, issue and pull request templates, CI.

# pigment-paint 6.3.0

The engine moves from v4.3 to v6.3.
- One declarative scene file (JSON or YAML) with a validator: errors carry the JSON path, allowed values and a
  did-you-mean. `pigment/schema/scene.schema.json` is the JSON Schema. Templates: luminous, shadow, minimal, narrated.
- CLI: `validate`, `inspect`, `preview`, `render`, `catalog`, `new`, `schema`, `draft`, `score`, `mcp`. This replaces
  the 0.4 commands `reference` and `check` (use `catalog` and `validate` / `inspect`).
- MCP tools: `catalog`, `validate_scene`, `inspect_scene`, `preview_scene`, `render_scene`, `render_status`, `draft_film`.
- Multi-scene films with crossfades and a per-scene render cache; timing taken from the words; burned-in captions
  and an .srt; language variants per cue.
- Shadow theatre (puppets, fast stage), creatures, characters, gestures, a procedural score (drone, bells, veena, rain).
- No speech synthesis: films carry their words on screen over a score. A cue may take a `wav` you recorded.
- Kept from 0.4: photo marks that reach past their ends (no holes at stroke starts), the look-ahead colour check in
  photo plans, the asymmetric wingbeat, `walker(extra=)` for carried things.
- Example films: `scenes/dhruva/`, `scenes/gajendra/`; `scenes/photo_monalisa.json` now sets `render.scale`.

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

# v4 (parts 1-4 of the v4 plan)
- **Introduction** `scores/nachiketa_intro.py` (12 s): a gold drop falls (on its own `fx` sheet, so its fade
  never touches the bloom), splashes, blooms into a rose-to-night dusk; the title कठोपनिषद् is written by brush
  in stroke order with the headline last; a diya is lit, its spark rises to become the first star, the page
  clears to night. `v4/build.sh` renders intro + film and crossfades them at the star.
- **Calligraphy from any font** `pigment/calligraphy.py`: `glyph_strokes(text, font, size, x, y)` renders the
  glyph at 4x, thins it (Zhang-Suen, numba), traces the skeleton into strokes, takes each stroke's width from the
  distance transform, and orders them as a hand writes (left to right, Devanagari headline last).
- **Point lights** `p.light(x, y, color, intensity, radius, t0, flicker, casters=[layers], ground=y, shadow, rake, pool)`:
  warms the paint with an inverse-square falloff, rakes the impasto (lit side of each ridge brightens), lays a
  pool of light on the ground, casts soft shadows of the caster layers along the ground away from the light,
  flickers like a flame. The lamp, Yama's disc and the heart-flame are now lights.
- **Reflections** `p.pool(cx, cy, rx, ry, axis, strength, tint, ripple)`: still water that mirrors everything
  above its axis (glow included, so lights bloom in it), soft-edged, tinted, slowly rippling.
- **Depth camera**: slow push-in (spec `camera`), with the foreground grass on a moving sheet that scales and
  drifts faster than the scene (parallax) and sways in the wind.
- **Fuller frame**: two ridges of distant hills in air-coloured paint, foreground grass and seed heads,
  stones, and the pool before Death's door.
- `p.twinkle(..., t1=, fade=)` can now end.
- Known limit: a moving sheet composites above all static sheets, so the mist is static again.

# v4.1 (parts 5-8 of the v4 plan)
- **Speed** `python3 -m pigment.parallel score.py out.mp4 --workers 2`: each worker paints the whole score
  (cheap) but composites and encodes only its own chunk of frames (env PIGMENT_CHUNK=k/N; threads split with
  NUMBA_NUM_THREADS and PIGMENT_X264_THREADS); chunks are joined losslessly with ffmpeg concat.
  Point lights are now one fused numba kernel with their static fields (falloff, raking, shadow, pool)
  precomputed: 110 ms -> 16 ms per frame; a whole frame 375 -> 244 ms.
- **The boy, dressed** `figures.seated_dressed / paint_dressed`: a profile (brow, nose, lips, chin, back of
  the skull, an eye), a dhoti over the crossed legs, a shawl over the far shoulder falling down the back and a
  fold across the chest, the near arm resting on the cloth, fold lines. Palettes SKIN / DHOTI / SHAWL.
  `Figure.paint` passages no longer drift backwards in time (its end time was wrong for short passages).
  Test: scores/dressed_test.py (old vs new side by side).
- **Story beats**: the three boons are three lamps lit one by one on Death's steps (each a flickering light);
  at the end the night is repainted as dawn (a `dawn` sheet, rows staggered so no seams, clipped to the sky above
  the hills), the sun's rim clears the hills and its light warms the ground; the boy rises and walks home toward
  the sunrise; Death's light and the heart-flame dim. Film is now 72 s (+12 s intro).
- **Sound** `sound/nachiketa_sound.py`: tanpura drone (Pa-Sa-Sa-low Sa, jawari swell of upper partials),
  breathing wind, temple bells on the cues (drop, diya, star, door, Yama, three boons, "keep them", the flame,
  "arise", the sun), a water drop, a synthetic room. All synthesised, no samples, mixed into the MP4 as AAC.
- Hills: one soft pass along each crest hides the row ends.

## v4.2 (2026-10-23)
- Depth-ordered moving sheets: Painter._occluder masks a moving sheet by the coverage (A, and emitted light) of the static sheets above it, so the mist drifts *behind* the boy, gate and lamps. Cached per box and refreshed at most every 6 frames (cheap; an every-frame refresh doubled render time).
- Mist drifts again (move + sway on "mist").
- Intro bloom: no concentric rings. Continuous-radius spiral strokes plus radial sweeps.
- Title calligraphy: traced fragments are chained and drawn untapered, so the strokes no longer bead.
- Build: the main film's first 2 s are trimmed (the trim filter, not -ss, because xfade needs a known frame rate), so the crossfade lands on finished sky. The final film is 81 s. Sound offset is an argument to nachiketa_sound.py.
- parallel.py retries an OOM-killed chunk alone.
- Render: half the main film takes 386-666 s alone. Prefer sequential chunks on 8 GB.

## v4.3 (2026-10-23): speed (picture unchanged)
From the code review (research/code_review_v4_2.md):
- pigment/accel.py, installed on import (PIGMENT_ACCEL=0 disables it; PIGMENT_ACCEL_FLAGS picks parts):
  - fused moving-sheet pass
  - lit_region with a prebuilt height map and plane flags
  - lazy layer planes (about -0.7 GB per 1440p worker)
  - type composited only over its boxes
  - Frames differ by at most 1 LSB on about 0.003% of pixels.
- Chunks use the "intermediate" encode (x264 veryfast crf12). PIGMENT_ENCODE overrides it. It is about 4.5x cheaper than delivery, because the final mux re-encodes anyway.
- Cost-balanced chunks: PIGMENT_RANGE="a:b" sets a range; parallel.py splits 2 workers at 0.56; PIGMENT_SPLIT overrides.
- Robustness:
  - Intermediates are written as out.partial.mp4 beside the output, then os.replace.
  - A dead ffmpeg raises an error instead of hanging.
  - The ffmpeg exit code is checked.
  - Chunk logs are kept as out.partN.log.
- build.sh: the final mux runs with a low-memory x264 (2 threads, lookahead 12).
- Main film: 1,052 s for two sequential halves → 546 s on 2 parallel workers. Intro: 100 s. Measured while another project was also rendering in the same sandbox.
