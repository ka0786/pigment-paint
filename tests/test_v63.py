"""v6.3: Dhruva weak-spot fixes (glow, calligraphy, snow, figure regions), narration timing and cue times, the character
library, gestures and speaking, captions, language variants, the story draft, new creatures, water and ripples, MCP draft_film."""
import os, json, copy, math, subprocess, sys, wave
import numpy as np
import pytest
from pigment import spec as SP, validate as V, characters as CH, film as FM, timing as TM, acting as AC, captions as CP, draft as DR
from pigment import calligraphy as CAL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def errs(S, base=ROOT, **kw):
    return V.validate(S, base=base, **kw)["errors"]


def frame_at(S, t, base=ROOT, ctx=None, scale=1):
    p, spec, info = SP.build(copy.deepcopy(S), base=base, scale=scale, ctx=ctx)
    order = sorted(p.strokes, key=lambda s: s.t0); act = []; nxt = 0; fps = spec["fps"]
    for i in range(int(t * fps) + 1):
        tt = i / fps
        while nxt < len(order) and order[nxt].t0 <= tt: act.append(order[nxt]); nxt += 1
        for st in act: st.paint(p.cv, tt)
        act = [s for s in act if s.last < s.n - 1]
    return p.frame(t, spec).astype(np.float32), p, spec, info


BASE = {"pigment": "6.3", "seed": 1, "canvas": {"paper": "NIGHT"}, "render": {"fps": 12, "duration": 3, "grain": 0.0}}


# ------------------------------------------------------------------ weak-spot fixes
def test_glow_is_smooth_without_rings():
    S = dict(BASE, passages=[{"name": "g", "start": 0, "items": [{"type": "glow", "center": [640, 360], "r": 60, "color": [255, 230, 190], "intensity": 0.6, "dur": 0.5}]}])
    assert errs(S) == []
    im, *_ = frame_at(S, 2.0)
    row = im[360, 640:900].mean(1)
    d = np.diff(np.convolve(row, np.ones(7) / 7, "valid"))
    assert row[0] > row[-1] + 40                       # bright heart, dark edge
    assert (d <= 0.25).all()                           # monotonic falloff (8-bit steps aside): no banded rings (a bullseye has rises)
    assert abs(row[-1] - im[360, 1200].mean()) < 6     # reaches the ground smoothly: no hard edge


def test_bha_reads_with_its_bulb_and_curl():
    from PIL import Image, ImageDraw, ImageFont
    import cv2
    for size in (64, 120):
        S = CAL.glyph_strokes_smooth("भगवते", "NotoSerifDevanagari.ttf", size, 0, 0, anchor="lt")
        F = ImageFont.truetype(os.path.join(ROOT, "pigment", "fonts", "NotoSerifDevanagari.ttf"), size * 4)
        l, t, r, b = F.getbbox("भगवते"); pad = int(size * 4 * 0.2)
        im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0); ImageDraw.Draw(im).text((pad - l, pad - t), "भगवते", font=F, fill=255)
        m = np.asarray(im) > 127; cov = np.zeros(m.shape, np.uint8)
        for P, rr, f in S:
            Q = (P * 4).astype(int)
            for a, c, rad in zip(Q[:-1], Q[1:], rr[1:]): cv2.line(cov, tuple(map(int, a)), tuple(map(int, c)), 1, max(1, int(8 * rad)))
        unc = (m & (cov == 0)).sum() / m.sum()
        assert unc < 0.2, (size, unc)                  # was 0.26 at 64 px: the loops of भ / व smoothed into hooks
        # the bulb of भ (lower left of the first letter) is inked
        w = m.shape[1]; left = m[:, : w // 6] & (cov[:, : w // 6] == 0)
        assert left.sum() / max(1, m[:, : w // 6].sum()) < 0.25


def test_snow_flakes_are_crisp():
    S = dict(BASE, air=[{"style": "snow", "n": 60, "region": [0, 0, 1280, 720], "vel": [0, 20], "size": 2.0, "strength": 1.0, "t0": 0, "t1": 10, "fade": 0.1}])
    assert errs(S) == []
    a, *_ = frame_at(S, 1.0); b, *_ = frame_at(dict(BASE), 1.0)
    d = (a - b).mean(2)
    assert d.max() > 120                               # bright flake cores (the old motes peaked soft and dim)
    assert (d > 60).sum() > 60
    assert (d > 8).sum() < 0.02 * d.size               # small and sharp, not blurry blobs


def test_figure_regions_and_lines():
    S = dict(BASE, characters={"sage": json.load(open(os.path.join(ROOT, "scenes", "lib", "characters.json")))["characters"]["sage"]},
             passages=[{"name": "f", "kind": "figure", "preset": "sage", "x": 640, "ground": 600, "start": 0}])
    assert errs(S) == []
    groups, lines = CH.figure_groups(S["characters"]["sage"], 640, 600)
    assert len(groups) >= 4 and len(lines) >= 8        # skin / robe / hair regions, folds drawn on top
    p, spec, info = SP.build(copy.deepcopy(S), base=ROOT, scale=1)
    assert "f_lines" in p.starts


# ------------------------------------------------------------------ timing
def test_estimate_and_refs():
    assert 2.0 < TM.estimate("Suddenly, a crocodile seized his leg.") < 4.0
    assert 1.0 < TM.estimate("ॐ नमो भगवते तस्मै") < 3.0
    cues = {"c1": dict(t=1.0, end=3.5, dur=2.5)}
    assert TM.ref_time("cue:c1", cues) == 1.0 and TM.ref_time("cue:c1+0.5", cues) == 1.5 and TM.ref_time("cue:c1.end-0.5", cues) == 3.0
    with pytest.raises(ValueError, match="did you mean 'c1'"): TM.ref_time("cue:c2", cues)


def _film(tmp, timing=True, durs=(2.0, 3.0, 1.5)):
    sc = dict(BASE, render={"fps": 12}, layers=[{"name": "lines"}],
              passages=[{"name": "a", "start": "cue:c2", "layer": "lines", "items": [{"type": "circle", "center": [640, 360], "r": 40, "medium": {"type": "Luminous", "color": "GOLD"}}]}])
    json.dump(sc, open(tmp / "s1.json", "w")); json.dump(dict(sc, passages=[]), open(tmp / "s2.json", "w"))
    F = {"pigment": "6.3", "sequence": [{"scene": "s1.json"}, {"scene": "s2.json", "xfade": 0.5}],
         "audio": {"narration": [{"id": "c1", "scene": 0, "text": "one", "dur": durs[0]}, {"id": "c2", "scene": 0, "text": "two", "dur": durs[1]},
                                 {"id": "c3", "scene": 1, "text": "three", "dur": durs[2], "langs": {"hi": {"text": "तीन", "dur": 2.5}}}]}}
    if timing: F["timing"] = {"mode": "narration", "pad": 0.5, "lead": 1.0, "tail": 1.0, "lang": ["en"]}
    json.dump(F, open(tmp / "film.json", "w"), ensure_ascii=False)
    return F


def test_narration_timing_sets_scene_lengths_and_cue_times(tmp_path):
    F = _film(tmp_path)
    assert FM.validate(F, str(tmp_path))["ok"]
    tl = FM.timeline(F, str(tmp_path))
    c = tl["scenes"][0]["cues"]
    assert c["c1"]["t"] == 1.0 and c["c2"]["t"] == 3.5 and c["c2"]["end"] == 6.5
    assert abs(tl["scenes"][0]["duration"] - 7.5) < 0.1          # last line end + tail
    p = [q for q in tl["scenes"][0]["passages"] if q["name"] == "a"][0]
    assert p["start"] == 3.5                                     # "start": "cue:c2"
    au = FM.absolute_audio(F, tl, None, str(tmp_path))
    assert [q["t"] for q in au["narration"]] == [1.0, 3.5, round(tl["scenes"][1]["start"] + 1.0, 3)]
    # timing on every language makes room for the longer Hindi line
    F["timing"]["lang"] = ["en", "hi"]
    tl2 = FM.timeline(F, str(tmp_path))
    assert tl2["scenes"][1]["duration"] > tl["scenes"][1]["duration"]


def test_unknown_cue_ref_is_reported(tmp_path):
    F = _film(tmp_path)
    sc = json.load(open(tmp_path / "s1.json")); sc["passages"][0]["start"] = "cue:c22"; json.dump(sc, open(tmp_path / "s1.json", "w"))
    r = FM.validate(F, str(tmp_path))
    e = [x for x in r["errors"] if "c22" in x["message"]]
    assert e and e[0].get("did_you_mean") == "c2"
    sc["passages"][0]["start"] = "cue:c2+x"; json.dump(sc, open(tmp_path / "s1.json", "w"))
    assert any("bad cue time" in x["message"] for x in FM.validate(F, str(tmp_path))["errors"])


def test_narration_film_cue_needs_scene(tmp_path):
    F = _film(tmp_path); F["audio"]["narration"][0].pop("scene")
    assert any("needs 'scene'" in x["message"] for x in FM.validate(F, str(tmp_path))["errors"])


def test_inspect_shows_resolved_timeline(tmp_path):
    _film(tmp_path)
    r = subprocess.run([sys.executable, "-m", "pigment", "inspect", str(tmp_path / "film.json"), "--json"], cwd=ROOT, capture_output=True, text=True)
    d = json.loads(r.stdout)
    assert [c["id"] for c in d["cues"]] == ["c1", "c2", "c3"] and d["cues"][1]["source"].startswith("voiced")


# ------------------------------------------------------------------ library, gestures, speaking
def test_character_library_import(tmp_path):
    lib = {"characters": {"spark": {"kind": "creature", "strokes": [{"path": [[0, 0], [10, -10]]}]}}}
    (tmp_path / "lib").mkdir(); json.dump(lib, open(tmp_path / "lib" / "c.json", "w"))
    S = dict(BASE, **{"import": "lib/c.json"}, passages=[{"name": "a", "start": 0, "items": [{"type": "creature", "preset": "spark", "x": 600, "y": 400}]}])
    assert errs(S, base=str(tmp_path)) == []
    p, spec, info = SP.build(copy.deepcopy(S), base=str(tmp_path), scale=1)
    assert info["passages"][0]["strokes"] == 1
    assert any("cannot import" in e["message"] for e in errs(dict(S, **{"import": "lib/missing.json"}), base=str(tmp_path)))
    assert errs(dict(BASE, **{"import": "../lib/characters.json"}), base=os.path.join(ROOT, "scenes", "gajendra")) == []


def test_gestures_compile_to_keys():
    P = {"type": "boy", "keys": [{"t": 0, "x": 400, "y": 640}], "gestures": [{"g": "bow", "t": 1.0, "dur": 2.0}, {"g": "point", "t": 4, "dur": 1, "hold": True},
                                                                          {"g": "walk", "t": 6, "dur": 2, "to": 700}]}
    keys, walks = AC.expand_puppet(P, SP.pose_fn)
    f = SP.pose_fn(keys)
    assert abs(f(1.0).get("torso", 0)) < 1e-6 and f(1.8)["torso"] > 0.35 and abs(f(3.0)["torso"]) < 1e-6
    assert f(4.8)["fupper"] < -1.3 and f(5.5)["fupper"] < -1.3           # held
    assert walks and walks[0]["to"] == 700
    S = dict(BASE, canvas={"paper": "BLACK"}, stage={"puppets": [P]})
    assert errs(S) == []
    assert any("unknown value 'bwo'" in e["message"] for e in errs(dict(S, stage={"puppets": [dict(P, gestures=[{"g": "bwo", "t": 1}])]})))
    SP.build(copy.deepcopy(S), base=ROOT, scale=1)


def _tone_wav(path, dur=1.5, sr=16000):
    t = np.arange(int(dur * sr)) / sr; x = (np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) * 12000).astype(np.int16)
    with wave.open(str(path), "w") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.tobytes())


def test_speaker_moves_with_the_voice(tmp_path):
    wav = tmp_path / "line.wav"; _tone_wav(wav)
    env = AC.envelope(str(wav))
    assert env.max() > 0.5 and env.min() < env.max() * 0.6
    sp = AC.Speech([dict(speaker="boy", t=1.0, wav=str(wav))], fps=24)
    assert sp("boy", 0.5) == 0 and sp("boy", 1.4) > 0.1 and sp("boy", 3.0) == 0
    pf = AC.speaking_pose(lambda t: {"head": 0.0}, sp, "boy", False)
    assert max(abs(pf(1.0 + k / 24)["head"]) for k in range(30)) > 0.01
    S = dict(BASE, layers=[{"name": "beast", "pivot": [600, 400]}],
             passages=[{"name": "a", "start": 0, "layer": "beast", "items": [{"type": "creature", "preset": "deer", "x": 600, "y": 420}]}])
    p, spec, info = SP.build(copy.deepcopy(S), base=ROOT, scale=1, ctx={"cues": {"c1": dict(t=1.0, end=2.5, dur=1.5, speaker="beast", wav=str(wav))}})
    v = [p._xform("beast", 1.0 + k / 24)[3] for k in range(30)]
    assert max(map(abs, v)) > 0.005 and abs(p._xform("beast", 0.2)[3]) < 1e-9


# ------------------------------------------------------------------ captions and languages
def test_srt_and_caption_png(tmp_path):
    cues = [{"id": "c1", "t": 1.0, "dur": 2.0, "text": "A lake of lotuses."},
            {"id": "c2", "t": 3.2, "dur": 2.0, "text": "ॐ नमो", "translit": "oṃ namo", "gloss": "Om, I bow"}]
    p = CP.write_srt(cues, str(tmp_path / "x.srt"))
    txt = open(p, encoding="utf-8").read()
    assert "00:00:01,000 --> 00:00:03,080" in txt and "oṃ namo\nOm, I bow" in txt
    png = str(tmp_path / "c.png")
    boxes = CP.render_png(["A lake of lotuses."], 1280, 720, "bottom", dict(CP.STYLE), png)
    from PIL import Image
    a = np.asarray(Image.open(png))[..., 3]
    ys = np.nonzero(a.max(1) > 40)[0]
    assert ys.min() > 0.8 * 720 and ys.max() < 0.96 * 720          # in the bottom safe area
    xs = np.nonzero(a.max(0) > 40)[0]
    assert xs.min() > 0.08 * 1280 and xs.max() < 0.92 * 1280


def test_caption_band_avoids_busy_art():
    g = np.zeros((360, 640), np.float32); g[300:345, 100:540] = np.random.default_rng(0).random((45, 440))   # busy bottom
    assert CP.busyness(g, "bottom") > CP.busyness(g, "top") * 3


def test_lang_variants():
    au = {"lang": "en"}
    q = {"id": "c1", "text": "two", "langs": {"hi": {"text": "दो"}}}
    assert TM.variant(q, "hi", au)["text"] == "दो" and TM.variant(q, None, au)["text"] == "two"
    assert TM.variant({"id": "c2", "text": "x"}, "hi", au) is None
    assert TM.variant({"id": "c3", "text": "ॐ", "lang": "sa"}, "hi", au)["text"] == "ॐ"     # a Sanskrit line is in every version


def test_render_lang_mix_and_srt(tmp_path):
    F = _film(tmp_path)
    tl = FM.timeline(F, str(tmp_path), lang="hi")
    au = FM.absolute_audio(F, tl, "hi", str(tmp_path))
    assert [q["id"] for q in au["narration"]] == ["c3"] and au["narration"][0]["text"] == "तीन"
    CP.write_srt(au["narration"], str(tmp_path / "hi.srt"))
    assert "तीन" in open(tmp_path / "hi.srt", encoding="utf-8").read()


# ------------------------------------------------------------------ draft
STORY = """# The Lake
High on the mountain lay a lake of lotuses.
There the elephant king came to bathe with his herd.
Suddenly, a crocodile seized his leg.
One by one, his herd turned away and left him.
He lifted a lotus in his trunk, and prayed.
ॐ नमो भगवते
And the Lord came, swift as light, upon Garuda.
And dawn came quietly over the lake.
"""


def test_draft_story_validates_and_builds(tmp_path):
    (tmp_path / "s.txt").write_text(STORY, encoding="utf-8")
    r = DR.draft(str(tmp_path / "s.txt"), str(tmp_path / "lake"), log=lambda *a: None)
    assert r["valid"], r["errors"]
    assert r["beats"] == 8 and len(r["scenes"]) >= 3
    F = json.load(open(r["film"]))
    assert F["timing"]["mode"] == "narration" and F["audio"]["captions"]
    sa = [q for q in F["audio"]["narration"] if q.get("lang") == "sa"][0]
    assert sa["translit"].startswith("oṃ namo bhagavate")
    subjects = {s for sc in r["plan"] for b in sc["beats"] for s in b["subjects"]}
    assert {"elephant", "crocodile", "lotus", "garuda", "lord"} <= subjects
    tl = FM.timeline(F, os.path.dirname(r["film"]))
    assert tl["duration"] > 20
    paths, _ = FM.preview(F, os.path.dirname(r["film"]), [5.0], str(tmp_path / "pv"), scale=1, prefix="x")
    assert os.path.getsize(paths[0]) > 10000


def test_draft_beats_and_llm_cmd(tmp_path):
    beats = {"title": "T", "beats": [{"text": "A deer at dawn.", "setting": "forest", "subjects": ["deer"]}, {"text": "It ran.", "new_scene": True}]}
    (tmp_path / "b.json").write_text(json.dumps(beats))
    r = DR.draft(str(tmp_path / "b.json"), str(tmp_path / "f"), log=lambda *a: None)
    assert r["valid"] and len(r["scenes"]) == 2
    (tmp_path / "s.txt").write_text("anything")
    cmd = f"{sys.executable} -c \"import sys,json; sys.stdin.read(); print(json.dumps({json.dumps(beats)!r}))\""
    cmd = f"{sys.executable} -c 'import sys; sys.stdin.read(); print(open(\"{tmp_path / 'b.json'}\").read())'"
    r2 = DR.draft(str(tmp_path / "s.txt"), str(tmp_path / "g"), llm_cmd=cmd, log=lambda *a: None)
    assert r2["valid"] and r2["beats"] == 2
    bad = f"{sys.executable} -c 'print(\"{{\\\"beats\\\": []}}\")'"
    with pytest.raises(DR.DraftError): DR.draft(str(tmp_path / "s.txt"), str(tmp_path / "h"), llm_cmd=bad, log=lambda *a: None)


def test_translit():
    assert DR.translit("ॐ नमो भगवते वासुदेवाय") == "oṃ namo bhagavate vāsudevāya"


# ------------------------------------------------------------------ creatures, water
def test_new_creatures_and_water():
    for c in ("elephant", "crocodile", "lotus", "garuda"): assert c in CH.CREATURES
    S = dict(BASE, layers=[{"name": "lines"}], passages=[
        {"name": "w", "start": 0, "items": [{"type": "water", "rect": [-20, 470, 1300, 740], "lines": 10, "dur": 0.5}]},
        {"name": "b", "start": 0.2, "hands": 40, "layer": "lines", "items": [
            {"type": "creature", "preset": "elephant", "x": 300, "y": 500, "pose": "pray", "variant": "lotus"},
            {"type": "creature", "preset": "crocodile", "x": 700, "y": 520, "pose": "bite"},
            {"type": "creature", "preset": "lotus", "x": 900, "y": 600, "variant": "bud"},
            {"type": "creature", "preset": "garuda", "x": 1080, "y": 330, "variant": "rise"}]}],
             pools=[{"rect": [-20, 472, 1300, 740], "strength": 0.5}], ripples=[{"x": 700, "y": 524, "every": 0.5, "r": 50, "t0": 0}])
    assert errs(S) == []
    assert any("no pose" in e["message"] for e in errs(dict(S, passages=[S["passages"][0], dict(S["passages"][1], items=[{"type": "creature", "preset": "elephant", "x": 1, "y": 1, "pose": "fly"}])])))
    a, p, spec, info = frame_at(S, 2.5)
    assert a[600:700, 600:800].mean() > a[600:700, 1000:1100].mean() - 30      # renders; ripples add light near the crocodile
    S2 = copy.deepcopy(S); S2.pop("ripples")
    b, *_ = frame_at(S2, 2.5)
    assert (a - b)[500:560, 600:800].max() > 20


def test_mcp_lists_draft_film():
    from pigment import mcp_server as M
    assert "draft_film" in [t[0] for t in M.TOOLS]


def test_subtitles_with_narration_timing_use_planned_cue_times():
    """audio.subtitles + narration timing: cues have no hand-set 't' (inspect raised KeyError 't' on templates/narrated.json)"""
    S = json.load(open(os.path.join(ROOT, "pigment", "templates", "narrated.json")))
    assert all("t" not in q for q in S["audio"]["narration"]) and S["audio"]["subtitles"]
    p, spec, info = SP.build(copy.deepcopy(S), base=ROOT, scale=1)
    subs = [t for t in info["text"] if t["style"] == "subtitle"]
    cues = info["cues"]
    assert [s["text"] for s in subs] == [q["text"] for q in S["audio"]["narration"]]
    assert subs[0]["t0"] == cues["c01"]["t"] and subs[1]["t0"] == cues["c02"]["t"]
    assert subs[0]["t1"] < subs[1]["t0"]                         # one at a time
    r = subprocess.run([sys.executable, "-m", "pigment", "inspect", os.path.join("pigment", "templates", "narrated.json"), "--json"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


def test_draft_varies_by_story_and_is_repeatable(tmp_path):
    def far(title, setting="mountain"):
        B = DR.analyse({"title": title, "beats": [{"text": "A deer stood there.", "setting": setting, "time": "day", "subjects": ["deer"]}]})
        B["beats"][0]["id"] = "c01"
        return DR.scene_file(0, B["beats"], title, 1)
    a, b = far("One"), far("Two")
    assert a == far("One")                                                # the same story always drafts the same way
    assert a["passages"] != b["passages"] and a["render"]["camera"] != b["render"]["camera"]
    assert DR.score_for([], [], "One") == DR.score_for([], [], "One")
    assert len({DR.score_for([], [], t)["tonic"] for t in "abcdefghij"}) > 1


def test_film_ctx_key_takes_a_speaker_cue_without_a_wav():
    k = FM._ctx_key({"cues": {"c01": {"t": 1.0, "end": 3.0, "speaker": "boy"}}})
    assert '"speaker": "boy"' in k and "wav" not in k
