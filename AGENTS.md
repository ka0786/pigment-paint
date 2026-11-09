# AGENTS.md — painting films with pigment v6.3

pigment is a Python engine where **code paints a canvas** and the painting is *performed* on video: every
stroke is laid down in time by "hands", lit by moving light, glowing, erased, typed over. You drive it with
**one declarative scene file** (JSON, or YAML if `pyyaml` is installed). Everything runs locally: Python,
numba, OpenCV, ffmpeg. No network, no GPU.

This file is for any coding agent (Claude Code, Codex, Cursor, Gemini CLI, a local LLM through MCP).
`CLAUDE.md` points here.

## 1. Setup

```bash
pip install -e ".[mcp,yaml]"            # numpy scipy pillow opencv numba Hershey-Fonts (+ mcp, pyyaml optional)
python -m pigment catalog                # works = installed. (the same commands run as `pigment-paint ...`)
```
`ffmpeg` must be on PATH. On a machine whose `/tmp` is RAM-backed, set `TMPDIR` to a disk directory.

## 2. The loop (do this, every time)

1. **Learn the arsenal**: `python -m pigment catalog --json` (brushes, media + params, palette, fonts,
   figure presets, puppets + joints, creatures, item types, score parts, every field with its default).
   `catalog --scene my.json` also lists the characters your scene defines and the parts their poses can key. Do not guess names.
2. **Start from a template**: `python -m pigment new my.json --template luminous` (or `shadow`, `minimal`).
3. **Write / edit the spec.**
4. **Validate**: `python -m pigment validate my.json --json`. Each error has a `path`
   (`passages[2].items[0].brush`), `message`, `allowed` values and often `did_you_mean`. Fix every error.
   Treat warnings (out of frame, overlapping subtitles, missing files) as real problems unless intended.
5. **Inspect the timeline**: `python -m pigment inspect my.json --scale 1` — passage start/end, text cues,
   duration, estimated render seconds. Check that things happen in the order and at the times you meant.
6. **Preview and LOOK**: `python -m pigment preview my.json --at 3,8,12 --out previews --scale 1`
   writes `previews/my_003.0.png` …; open the PNGs (your image viewer / read tool) and judge them: is the
   subject where you meant, readable, lit, not clipped, is the type legible? Pick times *after* a passage
   ends and *during* text cues. A still costs roughly the painting up to that time (seconds, not minutes).
7. **Fix and repeat 4–6** until the stills are right.
8. **Render**: draft `python -m pigment render my.json out/my.mp4 --scale 1`, final `--scale 2`.
   Long renders: run in the background and check the file exists afterwards (`--json` prints a result).

Exit codes: `0` ok, `1` invalid scene, `2` usage / missing file, `3` render failure. Every command takes `--json`.

**A story with several settings is a film** (v6.2): write one scene file per setting and a film file that lists them
(§4b). Every command above takes the film file too; `preview --at` takes film seconds.

**Starting from a story** (v6.3): `python -m pigment draft story.txt -o scenes/<name>/` writes a validating film + scene
files from plain text (or a beats JSON), locally; then refine it with the loop above (§4c).

## 3. Coordinates and time

- **Logical pixels, 1280×720, origin top-left, y down**, always — whatever the render scale. `--scale 2`
  renders 2560×1440 internally; you never change coordinates. (`"frac": true` on an item = 0..1 coords.)
- Colours: `[r, g, b]` 0..255, `"#rrggbb"`, or a palette name (`NIGHT`, `GOLD`, `EMBER`, `MOON`, `WHITE`,
  `VIOLET`, `SKY_TOP`, `SKY_LOW`, `STAR`, `LEAF`, `DAWN`, `CREAM`, `INK`, `BLACK`, `PAPER`).
- Times are seconds. Anything timed takes `"t0"`, or `"after": "<passage>"` (starts when it ends) or
  `"with": "<passage>"` (starts when it starts), plus `"gap"` (may be negative). Things that last take
  `"t1"` or `"dur"`. A passage without start/after/with follows the previous passage.
- **Passages may only refer back**: `after`/`with` must name a passage defined *earlier* in the list.
- A passage's end is computed from its strokes (length / speed, the number of `hands`, travel between
  strokes). Use `inspect` to see it; do not hand-compute.
- Duration = last event + `render.tail` (default 3 s) unless `render.duration` is set.
- Subtitles: one at a time. Leave `fade_out` (0.6 s) between one's `t1` and the next `t0`.

## 4. The spec (top level)

```jsonc
{
 "pigment": "6.0", "seed": 7,                       // master seed (see §7)
 "canvas":  {"paper": "NIGHT"},                     // width/height 1280x720 by default
 "render":  {"fps": 24, "tail": 2, "light": [-2.4, -1.5], "elev": 0.55, "glow_cap": 6.0,
             "camera": [[1.0, 0.5, 0.5], [1.06, 0.52, 0.6]]},   // slow push-in: [zoom, cx, cy] start -> end
 "layers":  [{"name": "lines"}, {"name": "mist", "sway": {"amp": [6, 2], "period": 9}}],
 "passages": [ ... ],      // the painting, in order (strokes, washes, stars, glyphs, trees, photo, figures)
 "lights": [], "pools": [], "air": [], "twinkles": [], "flocks": [], "walkers": [],
 "text": [], "subtitles": [],
 "fades": [], "opacity": [],
 "stage": { ... },         // shadow-puppet theatre
 "audio": { ... }          // music + narration cues (muxed after render)
}
```

**Passage** `{"name", "start"|"after"|"with", "gap", "hands", "travel", "pause", "layer", "items": [...]}`.
Items (`type`):
| type | what | key fields |
|---|---|---|
| `stroke` | a brush path | `path` [[x,y]..], `smooth` (catmull pts/segment), `brush`, `size`, `medium`, `speed` or `dur`, `taper`, `at` |
| `circle` | arc / ring / ellipse | `center`, `r`, `ry`, `from_deg`, `to_deg` |
| `wash` | graded ground (sky, earth) | `rect`, `colors` [top, bottom], `step`, `size`, `opacity`, `curve` |
| `stars` | luminous dots, some breathing | `n`, `region`, `size` [min,max], `twinkle_every`, `twinkle_t0` |
| `glyphs` | a word written by brush in stroke order (Devanagari headline last) | `text`, `font`, `size`, `x`, `y`, `medium` |
| `handwriting` | single-line Hershey lettering | `text`, `x`, `y`, `height`, `font` (`scripts`…) |
| `tree` | luminous line tree that grows | `base`, `crown` [cx,cy,rx,ry], `speed`, `color`, `leaf` |
| `photo` | paint a photo coarse→fine (alone in its passage) | `image`, `layers` [{radius, brush, seconds}] |
| `twinkle` | (legacy) a breathing point | `x`, `y` |

**Medium** `{"type": "Luminous", "color": "GOLD", "glow": 0.08}` — types and params from `catalog`:
`Luminous` (glow, opacity), `Light` (intensity), `Gouache` (opacity, body), `Oil` (opacity, body, pickup),
`Ink`, `Watercolor`, `Charcoal`, `Chalk`, `GoldLeaf`. **Brushes**: `Rigger` (lines), `Round`, `Mop` (soft
washes, halos), `Filbert`, `Flat`, `Fan`, `Sponge`, `Knife`.

**Figure passage** `{"name": "boy", "kind": "figure", "preset": "seated_dressed" | "seated" | "standing",
"x", "ground", "scale", "facing": 1|-1, "light": [1, 0.15], "layer": "lines", "start"/"after"}` — a modelled
figure (body tone, glazes toward the light, rim). `seated` ≈110 px tall, `standing` ≈150 px at scale 1.
**Walker** `{"path": [[x,y]..], "t0", "dur", "scale": 0.7}` — a painted walk cycle along the ground.

**Light** `{"x","y","color","intensity","radius","t0"|"after","t1"|"dur","flicker","casters":["lines"],
"ground": y, "pool"}` warms paint around it, rakes impasto, pools on the ground, casts shadows of caster layers.
**Pool** (reflecting water), **air** (embers/dust), **twinkles**, **flocks** (`style` light|ink): see catalog.

**Text** `{"text","x","y","t0","t1","style": "title"|"title_latin"|"caption"|"subtitle"|"plain", ...overrides}`
(`size`, `font`, `color`, `glow`, `shade`, `tracking`, `per_word`, `fade`, `fade_out`, `anchor`).
`subtitles: [{"text","t0","t1"}]` = style `subtitle` at bottom centre (y 682), revealed word by word.

**Fades / opacity / moving layers** — `fades: [{"t0"|"after", "dur", "keep", "passage"|"rect", "layer"}]`
erases paint over time; `opacity: [{"layer","t0","dur","to"}]` dissolves a whole sheet non-destructively;
`layers[].move: [{"t0","dur","dx","dy","scale","rot"}]` and `layers[].sway` move whole sheets.

**Stage (shadow-puppet theatre)**
```jsonc
"stage": {"mode": "full",                 // or "window" with "rect" + "mask" polygon (+ "unroll" keys)
  "lamp": [660, 300], "floor": 640, "spread": 900,
  "light": [[0, 0], [1.6, 1], [13, 1], [14.5, 0]],          // lamp level keyframes [t, v]
  "puppets": [
    {"type": "boy", "made": {"t0": 0.9, "stagger": 0.42},   // drawn, washed, dyed, punched on screen
     "keys": [{"t": 0, "x": 400, "y": 640, "scale": 1.55, "fupper": -0.35, "ffore": -0.35},
              {"t": 6.1, "fupper": -0.9, "ffore": -1.25}]},
    {"type": "yama", "holes_light_at": 12.4,                // no making; perforations catch fire
     "keys": [{"t": 9.6, "x": 1010, "y": 730, "scale": 2.0, "flip": true, "depth": 1, "opacity": 0},
              {"t": 13, "x": 1070, "y": 640, "scale": 1.3, "depth": 0, "opacity": 1}]}]}
```
Puppets: `boy`, `father` (bearded, tall), `yama` (green, crowned, staff). Key fields: `x`,`y` (feet), `scale`,
`rot`, `flip` (face left; a change between two keys is a turn on the rod), `depth` (0 on the cloth .. 1 at the
lamp: big, soft, grey), `opacity`, `sx`, and joint angles in radians: `head`, `torso`, `fupper`/`ffore`/`fhand`
(front arm; negative raises it forward), `bupper`/`bfore`/`bhand`, `staff` (yama)… (`catalog` → `puppets`).
Values ease (smoothstep) key to key and carry forward; `"ease": "hold"|"linear"` per key. In `full` mode use a
black paper: anything painted is screen-blended over the lit cloth; text sits on top.

**Audio (v6.1, v6.2)** `{"music": "score.wav", "duck": 0.6, "loudness": -15, "subtitles": false,
"narration": [{"id": "door", "t": 21.1, "text": "So the boy went, and waited at Death's door."},
{"id": "verse", "t": 59.1, "text": "न जायते म्रियते वा विपश्चित्।", "max": 4.2}]}`.
A cue's `text` drives captions, subtitles and narration timing. There is no speech synthesis in pigment: films carry
the words on screen over a score. If you record a line yourself, give the cue a `wav`; `render` mixes it in at its
time, ducks the music under it and normalises to `loudness` LUFS.
**Procedural score**: `audio.score` = `{"tonic": "C#3", "drone": [[t, g]..], "wind": .., "rain": .., "birds": ..,
"bells": [t | {t, degree, octave, gain, decay}], "drops": [t], "veena": [{t, notes: [0, 4, 7, 12], gap}], "conch": [{t, dur}],
"reverb": 0.22}` (all on the scene/film clock). `render` synthesises it as the music bus (ducked under the voice);
`pigment score scene.json out.wav` writes it alone. `catalog` → `score_parts`.

## 4b. v6.2: films, characters, creatures, skies, weather

**Film files** `{"pigment": "6.2", "render": {"scale": 2, "encode": "delivery"}, "sequence": [{"scene": "01.json"},
{"scene": "02.json", "xfade": 1.0, "transition": "fade"}], "audio": {...}}`. `inspect film.json` prints each scene's
start/end on the film clock (and every passage and cue). Narration cues may be scene-relative: `{"id": "c06", "scene": 1,
"t": 2.2, "text": ...}` (`scene` = index or file name; `t` from that scene's start). `render film.json out.mp4` renders each
scene into `out_parts/` (cached by content: an unchanged scene is not re-rendered), crossfades them in one encode and mixes
the sound. Long films: `render film.json out.mp4 --only 0` (one scene per job), then `--assemble-only`. The final file is
written with faststart in `TMPDIR` and moved into place: on a network disk (JuiceFS) run the assemble with `TMPDIR=/tmp`.

**Characters** (top-level `"characters": {name: {...}}`; use the name like a built-in):
- `"kind": "puppet"` — shadow puppet. `"base": "person"` (or boy/father/yama) gives the jointed body; set `size`, `legs`,
  `torso`, `head`, `skin`, `dhoti`, `border`, `beard`, `crown`; add hides with `"parts": [{"name", "parent", "pin": [x, y],
  "poly" | "capsule": [[x0,y0],[x1,y1],w0,w1] | "ellipse": [cx,cy,rx,ry] | "copy": "boy.head", "dye", "regions", "lines",
  "holes", "behind" | "before" | "after"}]`, drop built-in parts with `remove`. Without a base, cut every hide yourself (a
  seated king, a throne). Local coords: feet at (0, 0), facing +x, y down, size 1 ≈ the boy. Pose keys may key any part
  name (radians; negative raises an arm forward). `"walk": [{"t0", "t1", "to": x, "stride", "bob", "swing"}]` on a stage
  puppet walks it (keys still set the rest). `"made": {"t0", "dur"}` makes it in a set time.
- `"kind": "figure"` — a modelled luminous figure from parts (`a`/`b`/`r` capsule, `c`/`rx`/`ry` ellipse, `poly`), parts
  pinned with `parent`/`pin`/`angle`; use as a figure passage's `preset` (with `"pose": {part: angle}`) or as a walker's
  `"character"` (its `"walk": {part: [angle at -1, angle at +1]}` swings parts with the stride). `palette` like figures.
- `"kind": "creature"` — a line drawing: `strokes` [{"path" | "circle": [cx,cy,r], "smooth", "accent", "group", "only"}],
  `groups` {name: pivot}, `poses` {name: {group: angle}}, `variants`; or `"base": "deer"` plus extra strokes.
- Any character can `"extends": "<other>"` (parts merge by name; `remove` drops inherited parts; `"dyes": {part: colour}`).
**Creature item** `{"type": "creature", "preset": "deer" | "peacock" | "bird" | <your creature>, "x", "y" (feet),
"scale", "facing", "pose" (deer: stand/graze/alert), "variant" (peacock closed/fan, bird perched/flying), "color", "accent"}`.
Deer ≈130 px tall at scale 1, peacock ≈90, bird ≈25.
**`repeat`** on any stroke/circle/creature item: `{"n": 12, "about": [cx, cy], "angle": 360, "dx", "dy", "scale"}` —
spokes, rays, petals, star trails, a row of birds.
**Skies**: `{"type": "gradient", "rect", "colors": [top, (middle...), bottom], "curve", "dur", "direction":
"down|up|right|left"}` sweeps in an exact, even gradient (no overlapping brush rows, so no blotches or bands). Paint a second
gradient over the first with `"direction": "right"` to change the season or the hour. (`wash` + `"smooth": true` = the same.)
**Weather**: `air` with `"style": "rain"` (thin streaks; `vel` like `[-40, 560]`, `length`, `size` = width); snow and
petals are ordinary `air` motes (on a bright sky raise `strength` to ~1.5).
**Mist behind line figures**: put the mist on a moving layer (`sway`) listed *below* the figure layer, and give the figure
layer `"occlude": "silhouette"`: the mist passes behind each figure's filled outline instead of through its open lines.
**Walkers** can stop: `"hold": 10` keeps the figure standing at the end of its path for 10 s.
**Calligraphy** (`glyphs`) now defaults to `"style": "smooth"`: strokes chained through junctions, smoothed by arc length,
with the letter's real width (no beads). `"style": "classic"` is the v6.0 tracing; `weight` scales the width.

## 4c. v6.3: draft, narration timing, acting, captions, languages

**Draft a film from a story** (no cloud model): `python -m pigment draft story.txt -o scenes/<name>/ [--force]`.
Plain text (one sentence per narration line works best; a first line `# Title` names it; a Devanagari line becomes a
Sanskrit cue with an IAST transliteration) or a beats JSON. Output: `<name>.json` (film: narration timing, captions on,
a cue-timed procedural score), one scene file per setting, and `<name>.beats.json` (what the heuristic read). Sentences
become beats; keywords pick the setting (lake, mountain, forest, palace, river, sky, sea, village), time of day, season,
subjects (elephant, herd, crocodile, lotus, garuda, lord = glow, discus, gandharva, deer, peacock, birds, sun, moon ...)
and actions (bathe, seize, struggle, leave, pray, lift, arrive, free, rise, dawn, years); a story state carries who is in
the picture; scenes split at a setting change, a turn ("suddenly", "at last", "and the Lord ...") or after three beats.
Every visual starts on the cue that mentions it. `--llm-cmd "CMD"` pipes the story to any local model / agent tool,
which prints beats JSON (schema: `catalog --json` -> `draft.beats_schema`, or the docstring of `pigment/draft.py`):
`{"title", "lang", "beats": [{"text", "setting", "time", "season", "subjects", "actions", "langs": {"hi": {"text"}},
"lang", "translit", "gloss", "speaker", "new_scene"}]}`. MCP: `draft_film`. The draft is a starting point: refine it.

**Narration timing**: on the film (or a scene with its own cues) `"timing": "narration"` or
`{"mode": "narration", "pad": 0.5, "lead": 1.0, "tail": 1.6, "lang": ["en", "hi"]}`. Inside each scene the cues follow
one another: first at `lead`, each next `pad` after the previous line ends (a cue's `"pause"` overrides), the scene ends
`tail` after its last line. A cue lasts as long as its longest language in `timing.lang` (default: every language on the
cues): its `dur`, else the length of its wav, else an estimate from the
text, so a film with words on screen times itself. Cues then need `"scene"` and `"id"`, not `"t"`. `inspect film.json`
prints the resolved timeline (each cue's start, end, duration and where it came from: voiced / wav / estimated) and warns
when a scene's painting runs past its narration-timed end (it is cut).

**Cue-relative times**: any time field in a scene (`start`, `at`, `t0`, `t1`, a pose key's `t`, a gesture's `t`, walk
`t0/t1`, `made.t0`) may be `"cue:c03"`, `"cue:c03+0.5"`, `"cue:c03.end"`, `"cue:c03.end-0.2"`; also the film's score
times (`drone` keys, `bells[].t`, `drops`, ...). An unknown id is an error with did-you-mean. `move`, `fade` and `opacity`
take `t1` as well as `dur` (`{"t0": "cue:c08", "t1": "cue:c08.end+0.5", "dy": 0}`).

**Character library**: `"import": "../lib/characters.json"` (or a list) on a scene merges the library's `"characters"`
under the scene's own (the scene wins). `scenes/lib/characters.json` ships `sage` (robed, palette regions + fold lines),
`gandharva` (a figure of light) and `devotee` (a puppet with a `jaw`). A figure character's parts may each carry a
`"palette"` (skin / robe / hair: modelled region by region, each with its own contour) and `"lines"`
(`[{path, part, smooth, width, color, glow, opacity}]`: folds, hems, a beard) drawn on top.

**Gestures** (keyframed limb poses) on a stage puppet: `"gestures": [{"g": "bow", "t": "cue:c04", "dur": 1.6},
{"g": "point", "t": 9, "hold": true}, {"g": "walk", "t": 3, "dur": 4, "to": 900}]` — bow, point, raise_palm, offer,
turn_head, nod, sit (holds), pray, lift, walk; `amount` scales (-1 mirrors). Each eases from the current pose, holds, and
eases back unless `hold`. On a layer with a `pivot` (a creature's sheet): bow, nod, raise, turn_head tilt the sheet.
**Speaking**: a cue with `"speaker": "<name>"` moves that character with its voice (the wav's loudness envelope): a stage
puppet (its `name`, else its type) flaps a `jaw` part if it has one, else nods; a layer of that name tilts about its
pivot (`"speak"`: radians, default 0.035).

**Captions**: every film render writes `<out>.srt` from the cues (in the rendered language). Burned-in captions:
`audio.captions: true` or `{"style": "luminous", "size": 26, "band": "auto" | "bottom" | "top"}` (or `render --captions`
/ `--no-captions`): cream letters with a soft gold glow and a faint brush grain, inside the safe area; for each line the
renderer looks at the frames under the bottom and top bands and uses the calmer one, adding a soft shade only if both are
busy (the result JSON lists the band chosen per line). A Sanskrit cue shows `translit` with its `gloss` in small capitals.
Captions are laid over in the assembly encode, so another language reuses the scene renders.

**Languages**: a cue's `text` is in `audio.lang` (default `en`); variants go in `"langs": {"hi": {"text": "..."}}`. A cue with its own `"lang": "sa"` (a mantra) is the same in every version.
`render film.json out_hi.mp4 --lang hi` captions in Hindi (`out_hi.srt`) and mixes that language\'s `wav`s if it has any.

**New items and presets**: `glow` (a smooth radial light: `center`, `r`, `ry`, `color`, `intensity`, `profile`
soft | gauss | ring, `hole`, `reach`, `dur`) — use it for halos and divine light, never stacked Mop circles (they band
into a bullseye). `water` (`rect` from the water line down, `colors`, `lines` of shimmer). `pools` take `"rect"` (a
soft-edged lake to the frame edges). Top-level `ripples` (`x`, `y`, `t0`, `t1`, `every`, `r`, `squash`, `n`, `spread`).
`air` `"style": "snow"`: crisp flakes (size, six/four arms, spin, sway) at full resolution. Creatures `elephant` (poses
stand, bathe, raise, pray, strain; variant `lotus` = a lotus in the trunk; groups head, trunk), `crocodile` (rest, bite,
thrash), `lotus` (variants bloom, bud, pad, stem), `garuda` (light; variants spread, rise). Calligraphy (`glyphs` smooth)
keeps small loops at small sizes and fills bulb terminals (भ no longer reads as प).

## 5. The udbhava luminous look (Nachiketa films)

- Paper `NIGHT` [13, 15, 34]; sky a `gradient` `SKY_TOP` → `SKY_LOW` with `curve` 1.7; dark earth below the
  ground line (y ≈ 470–500); `render.glow_cap` 6.0, `light` [-2.4, -1.5], `elev` 0.55, a slow camera push
  (`[[1,0.5,0.5],[1.06–1.075, 0.52–0.56, 0.56–0.6]]`).
- Lines: `Rigger` 0.8–1.2 in `Luminous`. Glow: **0.04–0.08** for drawn lines (lamp body, ground, folds),
  **0.12–0.3** for stars, moons, signs, **0.5** for flames/embers only. Halos: `Mop` 18 + `Light` intensity ~0.06.
- Gold `GOLD` [242,198,112] for lines and Devanagari titles, `EMBER` [255,168,72] for flames, `MOON`, `WHITE`.
- Lamp: `lights` with `flicker` 0.3, `radius` ~70, `intensity` 0.9, `casters` = the figure's layer,
  `ground` = ground y + 2, `pool` 0.1; plus a `twinkle` on the flame and a few `air` embers (strength ~0.35).
- Type: Devanagari `title` (gold, glow 0.45, shade 0.6) with a `title_latin` line under it; subtitles in
  EB Garamond italic, word by word. Keep titles within the top third and away from the subject.
- Few, deliberate strokes. Paint big to small, dark to light; figures on their own layer (`lines`).

## 6. Performance knobs

- Drafts: `--scale 1` (1280×720). Final: `--scale 2` (2560×1440, ~3–4× slower, ~2 GB RAM per worker).
- Measured on a shared 2-CPU box at scale 1, one worker: ~0.15–0.36 s/frame. `inspect` (v6.2) times two real frames of
  your scene and adds stroke painting and encoding (`estimate` in `--json`), instead of a flat per-frame guess.
- v6.2: the shadow stage is ~2.7x faster at scale 2 (numba screen + per-puppet boxes; 0.9 → 0.33 s/frame);
  `--workers N` chunks are encoded final and joined by stream copy (no second encode).
- `--workers auto|N` splits the film into chunks rendered in parallel (each chunk repaints up to its start;
  worthwhile for long films; memory-aware). `--range a:b` renders a fraction (e.g. `0.5:1`).
- `PIGMENT_ACCEL=0` disables the numba fast paths (debugging only). `NUMBA_NUM_THREADS` per worker.
- `--encode draft|delivery|master|intermediate`. Previews are cheap: preview many times, render once.

## 7. Determinism

Same spec + same seed ⇒ same video. The top-level `seed` derives every seed the spec does not set
(stars, washes, trees, figures, lights, air, flocks, walkers, stage); `inspect --json` lists them under
`seeds`. `--seed N` on `preview`/`render`/`inspect` overrides the master seed to explore variations. Brush
bristle textures are reset on every build. Frames may differ by 1–2 levels on a handful of pixels across
machines (numba fastmath / threads); the golden tests allow that.

## 8. Gotchas

- `stroke.at` (absolute time) only works inside a passage (it is — items always are); it bypasses the hands.
- **`fades` erase everything under their target on that layer** (or every layer with `"layer": "*"`), not
  just one passage's paint. Put things you will erase on their own layer, and fade with `"layer"`.
- **Moving sheets composite above static sheets** unless a static sheet above them covers them (occlusion is
  by coverage). Put mist / foreground on their own moving layers.
- A `photo` item must be alone in its passage; it creates passages `<name>-r<radius>` and `<name>-lights`.
- Text is drawn last, over everything (including the stage); `shade` dims the art behind it for legibility.
- Very long text overflows: validation warns when a line is wider than the frame.
- Full-frame stage + non-black paper washes the cloth out (validator warns).
- Coordinates beyond ±60 px of the frame trigger warnings — usually a mistaken scale or y-up thinking (a puppet that walks
  in from the wings is fine).
- Text styles assume a dark painting (light type). On a lit shadow-theatre cloth set `color` to a dark ink.
- A `glyphs` title painted while another bright stroke crosses its area reads as clutter: start it after the stroke fades.
- Moving sheets are resampled every frame: a rotating star field softens slightly; make stars a little bigger.
- v6.3: under narration timing a scene is exactly as long as its lines + lead/pad/tail: painting that runs longer is cut
  (`inspect` warns). Put long moves on `t1: "cue:..."` instead of fixed `dur`s.
- v6.3: a line that crosses a seated figure (a hill, a beam) reads as cutting through it, and a dissolving figure shows
  it; end the line at the figure or route it behind, and start beams above the head on a sheet below the figure's.

## 9. MCP server

`python -m pigment.mcp_server` (stdio; official `mcp` SDK if importable, else a built-in JSON-RPC server;
force the built-in with `--builtin`). Tools: `catalog`, `validate_scene`, `inspect_scene`,
`preview_scene` (returns PNG paths **and the images**), `render_scene` (background job; `wait: true` to
block), `render_status`, `voice_scene`, and (v6.3) `draft_film` (a story text / path or a beats object -> a film directory). `scene` may be a path or the scene object itself; inline scenes resolve relative
paths against `base_dir` (default: the repo). Work files go to `PIGMENT_MCP_WORKDIR` (default `mcp_work/`).

Claude Code: `claude mcp add pigment -- python -m pigment.mcp_server` (run from the repo root, or add
`--env PYTHONPATH=/path/to/repo`). Claude Desktop (`claude_desktop_config.json`) / Cursor (`.cursor/mcp.json`):
```json
{"mcpServers": {"pigment": {"command": "python", "args": ["-m", "pigment.mcp_server"],
                            "env": {"PYTHONPATH": "/path/to/repo", "PIGMENT_MCP_WORKDIR": "/path/to/work"}}}}
```
Gemini CLI (`~/.gemini/settings.json`) takes the same `mcpServers` block.

## 10. Examples

- `scenes/ex_lamp.json` — night sky, a seated boy, a lit diya with flickering light, Sanskrit title
  (तमसो मा ज्योतिर्गमय), one subtitle. 14.6 s.
- `scenes/ex_shadow.json` — shadow theatre: boy and father made on the cloth, the boy asks, the father turns
  and points, Yama arrives as a soft shadow that sharpens into colour. 14.5 s.
- `scenes/dhruva/` — the v6.2 film *Dhruva* (86 s): `dhruva.json` (film: 5 scenes, 14 narration cues, procedural score),
  `01_palace.json` (shadow theatre: a custom seated king, throne, queens, prince — puppet characters), `02_forest.json`
  (walker, a sage figure character, veena, the mantra in smooth calligraphy), `03_seasons.json` (rain, snow, spring sky
  sweeps, mist behind the figure, deer/peacock/birds), `04_vishnu.json` (light, a turning discus with `repeat` spokes),
  `05_polestar.json` (a rotating star field and star trails around a fixed star, title).
- `scenes/gajendra/` — the v6.3 film *Gajendra Moksha*: drafted from `stories/gajendra.txt` with `pigment draft`, then
  refined by hand: narration timing, cue-relative visuals, English + Hindi
  narration (`langs.hi`), burned luminous captions, the elephant / crocodile / lotus / garuda presets, water, ripples,
  reflections, layer gestures and a speaking sheet, the library `gandharva`.
- `scenes/lib/characters.json` — the shared character library (`"import": "../lib/characters.json"`).
- `scenes/fade_demo.json`, `layers_demo.json`, `photo_*.json` — v2-format scenes (still valid).
- Python scores (`scores/*.py`) use the engine directly when a scene needs custom code.
