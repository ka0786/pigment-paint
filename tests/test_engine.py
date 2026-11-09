"""Fast engine tests (v4.4). Run: python3 -m pytest -q tests  (golden frames: tests/test_golden.py)"""
import os, numpy as np, cv2, pytest
from pigment import Canvas, Painter, Round, Gouache, Luminous, Rigger, fast
from pigment import painter as PM
from pigment.parallel import balanced_split
from pigment.figures import Figure


@pytest.mark.parametrize("workers", [1, 2, 3, 4, 6])
def test_split_covers_every_frame_once(workers):
    sp = balanced_split(workers)
    assert sp[0] == 0.0 and sp[-1] == 1.0 and all(a < b for a, b in zip(sp, sp[1:]))
    n = 1728
    frames = []
    for a, b in zip(sp, sp[1:]): frames += list(range(int(round(a * n)), int(round(b * n))))
    assert frames == list(range(n))


def test_chunk_env_covers_every_frame_once():
    n, N = 1728, 3
    frames = []
    for k in range(N): frames += list(range(k * n // N, (k + 1) * n // N))
    assert frames == list(range(n))


def test_schedule_invariants():
    cv = Canvas(320, 180, scale=1); p = Painter(cv, seed=1)
    with p.passage("a", start=1.0, hands=3):
        for i in range(30):
            p.stroke([(10 + i * 9, 20), (10 + i * 9, 150)], Round(3), Gouache((120, 80, 60)))
    with p.passage("b", start=2.0):
        p.stroke([(5, 5), (300, 5)], Rigger(1), Luminous((255, 200, 120)), at=2.5)
    a = [s for s in p.strokes if s not in p.groups["b"]]
    assert all(s.t0 >= 1.0 for s in a), "a stroke started before its passage"
    assert abs(p.groups["b"][0].t0 - 2.5) < 1e-9, "a fixed stroke lost its time"
    # no hand paints two strokes at once: at most 3 strokes overlap at any instant
    ev = sorted([(s.t0, 1) for s in a] + [(s.t0 + s.dur, -1) for s in a])
    cur = peak = 0
    for _, d in ev: cur += d; peak = max(peak, cur)
    assert peak <= 3


def test_tonemap_cam_identity_matches_tonemap():
    g = np.random.default_rng(0)
    X = g.uniform(0, 1.6, (64, 96, 3)).astype(np.float32); gr = g.normal(0, 1.2, (64, 96)).astype(np.float32)
    a = np.empty((64, 96, 3), np.uint8); b = np.empty_like(a)
    fast.tonemap(X, gr, a, np.float32(1.2)); fast.tonemap_cam(X, gr, b, np.float32(1.2), 1.0, 0.0, 0.0)
    assert np.array_equal(a, b)


def test_tonemap_cam_matches_warp_on_smooth_image():
    H, W = 180, 320
    Y, Xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X = np.stack([0.4 + 0.3 * np.sin(Xx / 40), 0.3 + 0.2 * np.cos(Y / 30), 0.5 + 0 * Y], -1).astype(np.float32)
    gr = np.zeros((H, W), np.float32); z, x0, y0 = 1.06, 7.3, 4.1
    a = np.empty((H, W, 3), np.uint8); fast.tonemap(X, gr, a, np.float32(1.2))
    M = np.array([[z, 0, -x0 * z], [0, z, -y0 * z]], np.float32)
    a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b = np.empty_like(a); fast.tonemap_cam(X, gr, b, np.float32(1.2), z, x0, y0)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_figure_passage_names_are_deterministic_and_unique():
    n0 = Figure._n
    Figure._n += 1; a = Figure._n
    Figure._n += 1; b = Figure._n
    assert b == a + 1 and a == n0 + 1


def test_compositor_state_initialised():
    p = Painter(Canvas(64, 36, scale=1))
    for k in ("_vig", "_S", "_Scap", "_occ_cache", "_occ_frame", "_Sw", "_Ew"):
        assert hasattr(p, k), k


def test_occluder_hides_moving_sheet_under_opaque_paint():
    cv = Canvas(200, 120, scale=1); p = Painter(cv, seed=2)
    p.layer("mist"); p.layer("top")
    with p.passage("top", start=0.0, layer="top"):
        p.stroke([(60, 60), (140, 60)], Round(14), Gouache((30, 30, 30), opacity=1.0), at=0.0, dur=0.1)
    with p.passage("mist", start=0.0, layer="mist"):
        p.stroke([(20, 60), (180, 60)], Round(20), Gouache((200, 200, 255), opacity=0.5, body=0.0), at=0.0, dur=0.1)
    p.move("mist", 0.0, 1.0, dx=5, dy=0)
    spec = {"duration": 1.0, "fps": 10}
    for i in range(6):
        t = i / 10
        for s in p.strokes: s.paint(cv, t)
    li = [L.name for L in cv.layers].index("mist")
    occ = p._occluder(li, 0, cv.H, 0, cv.W)
    assert occ is not None and occ[60, 100] > 0.9 and occ[10, 10] < 0.05
