"""v6.2: characters from the scene (puppets, figures, creatures), gradient skies, rain, silhouette occlusion, films,
repeat, walker hold, puppet walks, the procedural score, the fast stage, smooth calligraphy."""
import os, json, subprocess, sys, copy, math
import numpy as np
import pytest
from pigment import spec as SP, validate as V, characters as CH, film as FM, score as SC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DH = os.path.join(ROOT, "scenes", "dhruva")


def errs(S, base=ROOT):
    return V.validate(S, base=base)["errors"]


# ------------------------------------------------------------------ characters
PUP = {"pigment": "6.2", "canvas": {"paper": "BLACK"}, "render": {"duration": 3},
       "characters": {
           "king": {"kind": "puppet", "parts": [
               {"name": "body", "poly": [[-14, -98], [10, -98], [15, -60], [44, -50], [44, 0], [-16, 0]], "dye": [236, 204, 130]},
               {"name": "head", "parent": "body", "pin": [0, -98], "copy": "boy.head"},
               {"name": "arm", "parent": "body", "pin": [6, -90], "capsule": [[0, 0], [0, 24], 9, 6.5], "dye": [184, 118, 72]}]},
           "prince": {"kind": "puppet", "extends": "king", "size": 0.6, "remove": ["arm"], "dyes": {"body": [240, 210, 110]}},
           "queen": {"kind": "puppet", "base": "person", "size": 1.2, "dhoti": [160, 30, 96],
                     "parts": [{"name": "tiara", "parent": "head", "pin": [0, -27], "poly": [[-9, 3], [0, -8], [9, 3]], "dye": "GOLD"}]}},
       "stage": {"mode": "full", "puppets": [
           {"type": "king", "keys": [{"t": 0, "x": 400, "y": 640, "arm": -0.5}]},
           {"type": "prince", "keys": [{"t": 0, "x": 600, "y": 640}]},
           {"type": "queen", "walk": [{"t0": 0.5, "t1": 2.5, "to": 700}], "keys": [{"t": 0, "x": 1000, "y": 640, "flip": True, "tiara": 0.1}]}]}}


def test_puppet_characters_validate_and_build():
    assert errs(PUP) == []
    p, spec, info = SP.build(copy.deepcopy(PUP), base=ROOT, scale=1)
    st = p.overlays[0]
    im = st(np.zeros((720, 1280, 3), np.uint8), 2.0, (1, 0, 0))
    assert im.mean() > 20                                  # a lit cloth with shadows on it
    r = CH.resolve(PUP["characters"], "prince")
    assert [x["name"] for x in r["parts"]] == ["body", "head"] and r["parts"][0]["dye"] == [240, 210, 110]


def test_puppet_errors_say_what_to_do():
    S = copy.deepcopy(PUP)
    S["characters"]["king"]["parts"][1]["parent"] = "bdy"
    S["stage"]["puppets"][0]["keys"][0]["armm"] = 0.3
    S["characters"]["queen"]["parts"][0]["copy"] = "boy.hed"
    S["stage"]["puppets"][1]["type"] = "princ"
    e = {x["path"]: x for x in errs(S)}
    assert e["characters.king.parts[1].parent"]["did_you_mean"] == "body"
    assert e["stage.puppets[0].keys[0].armm"]["did_you_mean"] == "arm"
    assert e["stage.puppets[1].type"]["did_you_mean"] == "prince"
    assert any(k.startswith("characters.queen.parts[0]") for k in e)


def test_puppet_walk_moves_linearly():
    K = SP._walk_keys([{"t": 0, "x": 1000, "y": 640}, {"t": 3.0, "head": 0.2}], [{"t0": 0.5, "t1": 2.5, "to": 700}])
    f = SP.pose_fn(K)
    assert abs(f(1.5)["x"] - 850) < 1e-6 and f(3.0)["x"] == 700 and f(0.2)["x"] == 1000


def test_figure_character_and_walker():
    S = {"pigment": "6.2", "canvas": {"paper": "NIGHT"}, "render": {"duration": 4},
         "characters": {"sage": {"kind": "figure", "parts": [
             {"name": "robe", "poly": [[-16, -120], [14, -120], [22, 0], [-22, 0]]}, {"name": "head", "c": [2, -134], "rx": 11, "ry": 12},
             {"name": "arm", "parent": "robe", "pin": [10, -112], "a": [0, 0], "b": [0, 40], "r": [5, 4]}], "walk": {"arm": [-0.3, 0.3]}}},
         "passages": [{"name": "s", "kind": "figure", "preset": "sage", "x": 640, "ground": 600, "start": 0, "pose": {"arm": -1.0}}],
         "walkers": [{"path": [[100, 600], [300, 600]], "t0": 0.5, "dur": 1.5, "hold": 1.5, "character": "sage", "scale": 0.5}]}
    assert errs(S) == []
    p, spec, info = SP.build(S, base=ROOT, scale=1)
    assert info["passages"][0]["strokes"] > 50 and p.walkers[0]["hold"] == 1.5
    S["walkers"][0]["character"] = "sag"
    assert errs(S)[0]["did_you_mean"] == "sage"


def test_creatures():
    base = {"pigment": "6.2", "render": {"duration": 3}, "passages": [{"name": "a", "start": 0, "items": [
        {"type": "creature", "preset": "deer", "x": 300, "y": 600, "pose": "graze"},
        {"type": "creature", "preset": "peacock", "x": 800, "y": 600, "variant": "fan", "accent": "LEAF"},
        {"type": "creature", "preset": "bird", "x": 1000, "y": 300, "variant": "flying", "repeat": {"n": 3, "dx": 40}}]}]}
    assert errs(base) == []
    p, spec, info = SP.build(copy.deepcopy(base), base=ROOT, scale=1)
    assert info["passages"][0]["strokes"] > 60
    bad = copy.deepcopy(base); bad["passages"][0]["items"][0]["preset"] = "dear"; bad["passages"][0]["items"][1]["variant"] = "fann"
    e = {x["path"]: x for x in errs(bad)}
    assert e["passages[0].items[0].preset"]["did_you_mean"] == "deer"
    assert e["passages[0].items[1].variant"]["did_you_mean"] == "fan"
    graze = CH.creature_paths(CH.CREATURES["deer"], 0, 0, pose="graze"); stand = CH.creature_paths(CH.CREATURES["deer"], 0, 0)
    assert min(q[0][:, 1].min() for q in graze) > min(q[0][:, 1].min() for q in stand)      # the head comes down


# ------------------------------------------------------------------ look
def _render_still(S, t, scale=1):
    p, spec, info = SP.build(S, base=ROOT, scale=scale)
    order = sorted(p.strokes, key=lambda s: s.t0); fps = spec["fps"]
    for i in range(int(t * fps) + 1):
        tt = i / fps
        for st in order:
            if st.t0 <= tt: st.paint(p.cv, tt)
    return p.frame(t, spec), p


def test_gradient_sky_is_smooth():
    S = {"pigment": "6.2", "canvas": {"paper": "NIGHT"}, "render": {"duration": 3, "grain": 0.0, "glow_cap": 6.0},
         "passages": [{"name": "sky", "start": 0, "items": [{"type": "gradient", "rect": [-40, -30, 1320, 500], "colors": ["SKY_TOP", "SKY_LOW"], "curve": 1.7, "dur": 1.0}]}]}
    im, _ = _render_still(S, 2.5)
    rows = im[40:480:20, 100:1180].astype(float).mean(-1)
    assert np.all(np.diff(rows.mean(1)) >= -0.6)                       # brighter toward the horizon
    assert rows.std(1).max() < 2.5                                     # no blotches across a row (vignette aside)
    S2 = copy.deepcopy(S); S2["passages"][0]["items"][0] = {"type": "wash", "rect": [-40, -30, 1320, 500], "colors": ["SKY_TOP", "SKY_LOW"], "curve": 1.7, "smooth": True, "dur": 1.0}
    assert errs(S2) == []


def test_rain_and_silhouette_occlusion():
    S = {"pigment": "6.2", "canvas": {"paper": "NIGHT"}, "render": {"duration": 2, "grain": 0.0},
         "air": [{"style": "rain", "n": 200, "t0": 0, "vel": [-30, 500], "strength": 0.8}]}
    a, _ = _render_still(S, 1.5)
    S2 = copy.deepcopy(S); S2["air"] = []
    b, _ = _render_still(S2, 1.5)
    assert (a.astype(int) - b.astype(int)).max() > 20
    from pigment.canvas import Canvas
    from pigment.painter import Painter
    import cv2
    p = Painter(Canvas(200, 200, scale=1))
    ring = np.zeros((200, 200), np.float32); cv2.circle(ring, (100, 100), 60, 1.0, 2)
    f = p._silhouette(ring)
    assert f[100, 100] > 0.9 and f[5, 5] < 0.05                         # the inside is filled, the outside is not


def test_silhouette_fills_thin_line_figure_at_both_scales():
    """v6.2 fix: a thin-line deer's filled outline must cover its body at scale 2 as at scale 1 (was 0.08 vs 0.82)."""
    import cv2
    from pigment.canvas import Canvas
    from pigment.painter import Painter
    W, H, X, Y = 800, 500, 300, 470
    paths = CH.creature_paths(CH.CREATURES["deer"], X, Y, scale=2.6, pose="alert")

    def drawing(sc):
        m = np.zeros((H * sc, W * sc), np.float32)
        for pts, *_ in paths:
            q = np.round(np.asarray(pts) * sc * 8).astype(np.int32)
            cv2.polylines(m, [q], False, 0.3, 2, cv2.LINE_AA, shift=3)   # a faint luminous line, 2 sheet px at any scale
        return m

    def fill(b):
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        f = np.zeros_like(b); cv2.drawContours(f, cs, -1, 1, -1); return f
    d1 = drawing(1)
    shape = fill(cv2.morphologyEx((d1 > 0.02).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))))
    inside = cv2.erode(shape, np.ones((9, 9), np.uint8)).astype(bool)
    inside[: Y - 180] = False; inside[Y - 30:] = False                   # the body band, where mist runs
    outside = ~cv2.dilate(shape, np.ones((31, 31), np.uint8)).astype(bool)
    got = {}
    for sc in (1, 2):
        f = Painter(Canvas(W, H, scale=sc))._silhouette(drawing(sc))
        fl = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        got[sc] = float((fl[inside] > 0.5).mean())
        assert float((fl[outside] > 0.5).mean()) < 0.01                  # no spill around the figure
    assert inside.sum() > 2000
    assert got[1] > 0.85 and got[2] > 0.85, got
    assert abs(got[1] - got[2]) < 0.05, got


def test_stage_fast_matches_numpy():
    import types
    from pigment import shadow
    S = SP.load(os.path.join(ROOT, "scenes", "ex_shadow.json"))
    im = (np.random.default_rng(1).random((720, 1280, 3)) * 60).astype(np.uint8)
    p, _, _ = SP.build(copy.deepcopy(S), base=os.path.join(ROOT, "scenes"), scale=1)
    fast = [p.overlays[0](im, t, (1, 0, 0)) for t in (6.0, 12.9)]
    src = open(shadow.__file__).read().split("# v6.2: the screen without")[0].rsplit("\n", 1)[0]
    orig = types.ModuleType("pigment.shadow_orig"); orig.__dict__["__package__"] = "pigment"
    exec(compile(src, "orig", "exec"), orig.__dict__)
    saved = (shadow.Stage.render, shadow.Stage.image, shadow.Stage.full_frame)
    try:
        shadow.Stage.render, shadow.Stage.image, shadow.Stage.full_frame = orig.Stage.render, orig.Stage.image, orig.Stage.full_frame
        p2, _, _ = SP.build(copy.deepcopy(S), base=os.path.join(ROOT, "scenes"), scale=1)
        slow = [p2.overlays[0](im, t, (1, 0, 0)) for t in (6.0, 12.9)]
    finally:
        shadow.Stage.render, shadow.Stage.image, shadow.Stage.full_frame = saved
    for a, b in zip(fast, slow):
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 2


def test_smooth_calligraphy_has_fewer_longer_strokes():
    from pigment.calligraphy import glyph_strokes, glyph_strokes_smooth
    a = glyph_strokes("ध्रुव", "NotoSerifDevanagari.ttf", 120, 640, 360)
    b = glyph_strokes_smooth("ध्रुव", "NotoSerifDevanagari.ttf", 120, 640, 360)
    La = np.mean([np.hypot(*np.diff(P, axis=0).T).sum() for P, r in a]); Lb = np.mean([np.hypot(*np.diff(P, axis=0).T).sum() for P, rr, f in b])
    assert Lb > La                                                        # longer, chained strokes: fewer caps piling up
    for P, rr, free in b:
        assert np.hypot(*np.diff(P, axis=0).T).sum() >= 0.5 * rr.max()
        assert len(P) == len(rr) and np.all(rr > 0)
        assert np.abs(np.diff(P, 2, axis=0)).max() < 3.0                 # no pixel stair


def test_repeat_makes_copies():
    it = {"type": "stroke", "path": [[640, 241], [640, 206]], "medium": {"type": "Luminous"}, "repeat": {"n": 4, "about": [640, 250]}}
    qs = SP._repeat(it)
    assert len(qs) == 4 and np.allclose(qs[2]["path"][1], [640, 294])


# ------------------------------------------------------------------ films
def _mini_film(tmp_path):
    for k in range(2):
        json.dump({"pigment": "6.2", "canvas": {"paper": "NIGHT"}, "render": {"duration": 2.0 + k},
                   "passages": [{"name": "a", "start": 0, "items": [{"type": "stars", "n": 10}]}]}, open(tmp_path / f"s{k}.json", "w"))
    F = {"pigment": "6.2", "sequence": [{"scene": "s0.json"}, {"scene": "s1.json", "xfade": 0.5}],
         "audio": {"narration": [{"id": "a", "scene": "s1", "t": 1.0, "text": "hello"}],
                   "score": {"drone": [[0, 0], [1, 0.3], [4.5, 0]], "bells": [1.0], "rain": [[0, 0.2], [4, 0.2]], "veena": [{"t": 2.0}], "conch": [3.0], "birds": [[0, 0.5], [4, 0.5]]}}}
    json.dump(F, open(tmp_path / "film.json", "w"))
    return F


def test_film_timeline_cues_and_validation(tmp_path):
    F = _mini_film(tmp_path)
    r = FM.validate(F, str(tmp_path)); assert r["ok"], r
    tl = FM.timeline(F, str(tmp_path))
    assert tl["scenes"][1]["start"] == 1.5 and tl["duration"] == 4.5
    assert FM.absolute_audio(F, tl)["narration"][0]["t"] == 2.5
    w = FM.scene_at(tl, 1.75); assert len(w) == 2 and abs(sum(x[2] for x in w) - 1) < 1e-9
    bad = copy.deepcopy(F); bad["sequence"][1]["scene"] = "nope.json"; bad["audio"]["narration"][0]["scene"] = 7; bad["sequnce"] = 1
    paths = [e["path"] for e in FM.validate(bad, str(tmp_path))["errors"]]
    assert "sequence[1].scene" in paths and "audio.narration[0].scene" in paths and "sequnce" in paths
    out = subprocess.run([sys.executable, "-m", "pigment", "inspect", str(tmp_path / "film.json"), "--json"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and json.loads(out.stdout)["duration"] == 4.5


def test_score_builds_and_validates(tmp_path):
    F = _mini_film(tmp_path)
    st = SC.build(F["audio"]["score"], 4.5)
    assert st.shape == (2, int(4.5 * SC.SR)) and np.isfinite(st).all() and 0.5 < np.abs(st).max() <= 0.85
    v = V._V(1280, 720, "."); V._score({"score": {"drones": [[0, 1]], "tonic": "H9"}}, v)
    msgs = {e["path"]: e for e in v.out}
    assert msgs["audio.score.drones"]["did_you_mean"] == "drone" and "audio.score.tonic" in msgs


# ------------------------------------------------------------------ the Dhruva scenes stay valid
@pytest.mark.parametrize("f", ["01_palace.json", "02_forest.json", "03_seasons.json", "04_vishnu.json", "05_polestar.json", "dhruva.json"])
def test_dhruva_scenes_valid(f):
    path = os.path.join(DH, f)
    S = SP.load(path)
    r = FM.validate(S, DH) if FM.is_film(S) else V.validate(path, base=DH)
    # the distributed zip ships the scene files without the voiced wavs: a missing narration wav is fine there
    w = [x for x in r["warnings"] if not (x["path"].startswith("audio.narration[") and x["path"].endswith(".wav")
                                         and "file not found" in x["message"] and not os.path.isdir(os.path.join(DH, "dhruva_voice")))]
    assert r["ok"] and not w, r


def test_catalog_lists_v62():
    from pigment.catalog import catalog
    c = catalog(SP.load(os.path.join(DH, "01_palace.json")))
    assert {"deer", "peacock", "bird"} <= set(c["creatures"]) and "voice" not in c
    assert "sari" in c["scene_characters"]["suruchi"]["parts"] and "tiara" not in c["scene_characters"]["suniti"]["parts"]
    assert {"gradient", "creature"} <= set(c["item_types"])
