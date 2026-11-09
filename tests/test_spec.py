"""v6.0: the declarative spec, its validator, catalog, CLI, determinism and golden stills of the two examples.
Run: python3 -m pytest -q tests     (slow ones: -m slow; refresh goldens: PIGMENT_GOLDEN_UPDATE=1)"""
import json, os, shutil, subprocess, sys
import numpy as np, cv2, pytest
from pigment import spec as SP, validate as V
from pigment.catalog import catalog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = os.path.join(ROOT, "tests", "golden")
SCENES = os.path.join(ROOT, "scenes")
EXAMPLES = ["ex_lamp.json", "ex_shadow.json"]


def cli(*a):
    return subprocess.run([sys.executable, "-m", "pigment", *a], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("name", EXAMPLES + ["fade_demo.json", "layers_demo.json", "photo_tree.json", "photo_two_birds.json"])
def test_good_scenes_validate(name):
    r = V.validate(os.path.join(SCENES, name), base=SCENES)
    assert r["ok"], r["errors"]
    if name in EXAMPLES: assert not r["warnings"], r["warnings"]


@pytest.mark.parametrize("t", ["luminous", "shadow", "minimal"])
def test_templates_validate(t):
    r = V.validate(os.path.join(ROOT, "pigment", "templates", t + ".json"), base=ROOT)
    assert r["ok"] and not r["warnings"], r


def _find(res, path, level="errors"):
    return [e for e in res[level] if e["path"] == path]


def test_bad_spec_errors_are_precise():
    bad = {"pigment": "6.0", "colr": 1,
           "passages": [{"name": "a", "after": "sky", "items": [
               {"type": "stroke", "path": [[0, 0], [2000, 10]], "brush": "Riger", "medium": {"type": "Luminus", "color": [1, 2]}},
               {"type": "strok", "path": [[0, 0], [1, 1]]}]},
               {"name": "b", "after": "c"}, {"name": "c"}],
           "lights": [{"x": 10, "y": 10, "casters": ["line"]}],
           "subtitles": [{"text": "one", "t0": 1, "t1": 3}, {"text": "two", "t0": 3.2, "t1": 5}],
           "text": [{"text": "x", "t0": 5, "t1": 4, "color": "GOLDD"}]}
    r = V.validate(bad)
    assert not r["ok"]
    e = _find(r, "passages[0].items[0].brush")[0]; assert e["did_you_mean"] == "Rigger" and "Rigger" in e["allowed"]
    assert _find(r, "passages[0].items[0].medium.type")[0]["did_you_mean"] == "Luminous"
    assert _find(r, "passages[0].items[0].medium.color")
    assert _find(r, "passages[0].items[1].type")[0]["did_you_mean"] == "stroke"
    assert _find(r, "colr")
    assert "does not exist" in _find(r, "passages[0].after")[0]["message"]
    assert "defined later" in _find(r, "passages[1].after")[0]["message"]
    assert _find(r, "lights[0].casters")
    assert _find(r, "text[0].t1")
    assert _find(r, "text[0].color")[0]["did_you_mean"] == "GOLD"
    assert _find(r, "passages[0].items[0].path[1]", "warnings")            # out of frame
    assert _find(r, "subtitles[1]", "warnings")                            # overlap


def test_unparseable_scene():
    r = V.validate("{not json")
    assert not r["ok"] and "cannot parse" in r["errors"][0]["message"]


def test_catalog_is_introspected():
    c = catalog()
    assert {"Rigger", "Mop", "Round"} <= set(c["brushes"]) and "Luminous" in c["media"]
    assert c["media"]["Luminous"]["params"]["glow"] == 0.18
    assert "NotoSerifDevanagari.ttf" in c["fonts"] and "scripts" in c["hershey_fonts"]
    assert "staff" in c["puppets"]["yama"]["parts"] and "fupper" in c["puppets"]["boy"]["parts"]
    assert set(c["figure_presets"]) == {"seated", "standing", "seated_dressed"}
    assert "radius" in c["painter_methods"]["light"]["params"]
    json.dumps(c)


def test_schema_file_in_sync():
    on_disk = json.load(open(os.path.join(ROOT, "pigment", "schema", "scene.schema.json")))
    assert on_disk == json.loads(json.dumps(V.json_schema())), "run: python -m pigment schema --write"


def test_examples_match_json_schema():
    js = pytest.importorskip("jsonschema")
    schema = V.json_schema()
    for n in EXAMPLES:
        js.validate(json.load(open(os.path.join(SCENES, n))), schema)


def test_cli_exit_codes_and_json(tmp_path):
    r = cli("validate", os.path.join(SCENES, "ex_lamp.json"), "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["ok"]
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"pigment": "6.0", "passages": [{"name": "a", "hands": "two"}]}))
    r = cli("validate", str(bad), "--json")
    assert r.returncode == 1 and json.loads(r.stdout)["errors"][0]["path"] == "passages[0].hands"
    assert cli("validate", str(tmp_path / "missing.json")).returncode == 2
    out = tmp_path / "n.json"
    r = cli("new", str(out), "--template", "shadow", "--json")
    assert r.returncode == 0 and V.validate(str(out), base=ROOT)["ok"]
    r = cli("inspect", os.path.join(SCENES, "ex_lamp.json"), "--scale", "1", "--json")
    info = json.loads(r.stdout)
    assert r.returncode == 0 and [q["name"] for q in info["passages"]] == ["sky", "earth", "stars", "boy", "lamp"]
    assert 12 <= info["duration"] <= 15.5


def _sig(p):
    return np.concatenate([np.r_[s.c.ravel(), s.r, s.t0, s.dur] for s in p.strokes])


def test_same_spec_same_strokes_and_seed_override():
    S = SP.load(os.path.join(SCENES, "ex_lamp.json"))
    p1, s1, i1 = SP.build(S, base=SCENES, scale=1)
    p2, s2, i2 = SP.build(S, base=SCENES, scale=1)            # same process: brush bristles are reset per build
    assert np.array_equal(_sig(p1), _sig(p2)) and s1 == s2
    assert all(np.array_equal(a.brush.br(np.arange(20.0)), b.brush.br(np.arange(20.0))) for a, b in zip(p1.strokes[:30], p2.strokes[:30]))
    p3, _, i3 = SP.build(S, base=SCENES, scale=1, seed=99)
    assert i3["seed"] == 99 and i3["seeds"] != i1["seeds"]
    assert not np.array_equal(_sig(p1)[:2000], _sig(p3)[:2000])


def test_puppet_turn_and_keys():
    f = SP.pose_fn([{"t": 0, "x": 0, "y": 0, "flip": False, "fupper": 0.0}, {"t": 1, "flip": True, "fupper": 1.0}], breathe=0)
    assert f(0.0)["flip"] is False and f(1.0)["flip"] is True
    assert f(0.5)["sx"] < 0.1 and abs(f(0.25)["fupper"] - 0.15625) < 1e-9
    assert f(2.0)["fupper"] == 1.0 and f(-1)["x"] == 0


def test_audio_mux(tmp_path):
    from pigment import audio
    v, a, o = str(tmp_path / "v.mp4"), str(tmp_path / "a.wav"), str(tmp_path / "o.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x36:d=2:r=24", "-c:v", "libx264", v], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=1", a], check=True)
    audio.mux(v, [(a, 0.5)], o)
    pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", o], capture_output=True, text=True).stdout
    assert "video" in pr and "audio" in pr
    assert audio.from_spec({"music": "m.wav", "narration": [{"t": 2, "text": "x", "wav": "n.wav"}, {"t": 3, "text": "y"}]}, "/b") == \
        [dict(path="/b/m.wav", t=0.0, gain=1.0, kind="music"), dict(path="/b/n.wav", t=2.0, gain=1.0, kind="voice")]


def test_mcp_builtin_roundtrip(tmp_path):
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "validate_scene", "arguments": {"scene": "scenes/ex_shadow.json"}}}]
    r = subprocess.run([sys.executable, "-m", "pigment.mcp_server", "--builtin"], cwd=ROOT, input="\n".join(json.dumps(m) for m in msgs) + "\n",
                       capture_output=True, text=True, timeout=300, env=dict(os.environ, PIGMENT_MCP_WORKDIR=str(tmp_path)))
    out = {m["id"]: m for m in map(json.loads, r.stdout.splitlines())}
    assert {t["name"] for t in out[2]["result"]["tools"]} >= {"catalog", "validate_scene", "preview_scene", "render_scene", "inspect_scene"}
    assert json.loads(out[3]["result"]["content"][0]["text"])["ok"] is True


@pytest.mark.slow
def test_legacy_scene_unchanged_through_spec(tmp_path):
    """scenes/*.json (v2 score_json format) paint the same picture through pigment.spec"""
    code = ("import sys; sys.path.insert(0, %r)\nfrom pigment import score_json, spec\n"
            "if sys.argv[1] == 'old': score_json.run(%r, sys.argv[2], previews=[6.0])\n"
            "else:\n p, s, i = spec.build(%r, base=%r); p.render(sys.argv[2], s, previews=[6.0])\n") % (
        ROOT, os.path.join(SCENES, "layers_demo.json"), os.path.join(SCENES, "layers_demo.json"), SCENES)
    for k in ("old", "new"):
        subprocess.run([sys.executable, "-c", code, k, str(tmp_path / k)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    a = cv2.imread(str(tmp_path / "old_006.0.png")).astype(int); b = cv2.imread(str(tmp_path / "new_006.0.png")).astype(int)
    assert (np.abs(a - b).max(-1) > 2).mean() <= 0.0005


@pytest.mark.slow
@pytest.mark.parametrize("scene,times", [("ex_lamp.json", [3.0, 11.0]), ("ex_shadow.json", [9.0, 13.0])])
def test_example_golden(scene, times, tmp_path):
    r = cli("preview", os.path.join(SCENES, scene), "--at", ",".join(map(str, times)), "--out", str(tmp_path), "--scale", "1", "--json")
    assert r.returncode == 0, r.stderr
    name = os.path.splitext(scene)[0]
    for t in times:
        got = str(tmp_path / f"{name}_{t:05.1f}.png"); gold = os.path.join(GOLD, f"{name}_{t:05.1f}.png")
        if os.environ.get("PIGMENT_GOLDEN_UPDATE") or not os.path.exists(gold):
            os.makedirs(GOLD, exist_ok=True); shutil.copy(got, gold); continue
        a = cv2.imread(got).astype(int); b = cv2.imread(gold).astype(int)
        assert a.shape == b.shape
        d = np.abs(a - b).max(-1)
        assert (d > 2).mean() <= 0.0005, f"{name} t={t}: {(d > 2).mean() * 100:.3f}% of pixels changed (max {d.max()})"
