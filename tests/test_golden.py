"""Golden-frame regression (v4.4): renders score stills at SCALE=1 and compares them with tests/golden/.
Tolerance: frames may differ by at most 2 levels on at most 0.05% of pixels (numba fastmath + threads).
Refresh the goldens after an intended visual change:  PIGMENT_GOLDEN_UPDATE=1 python3 -m pytest tests/test_golden.py"""
import os, subprocess, sys, shutil, numpy as np, cv2, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = os.path.join(ROOT, "tests", "golden")
CASES = [("scores/nachiketa.py", [20.0, 50.0]), ("scores/nachiketa_intro.py", [8.6])]


@pytest.mark.slow
@pytest.mark.parametrize("score,times", CASES)
def test_golden(score, times, tmp_path):
    name = os.path.splitext(os.path.basename(score))[0]
    prefix = str(tmp_path / name)
    env = dict(os.environ, SCALE="1")
    subprocess.run([sys.executable, os.path.join(ROOT, score), prefix, ",".join(str(t) for t in times)],
                   cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    for t in times:
        got = f"{prefix}_{t:05.1f}.png"; gold = os.path.join(GOLD, f"{name}_{t:05.1f}.png")
        if os.environ.get("PIGMENT_GOLDEN_UPDATE") or not os.path.exists(gold):
            os.makedirs(GOLD, exist_ok=True); shutil.copy(got, gold); continue
        a = cv2.imread(got).astype(int); b = cv2.imread(gold).astype(int)
        assert a.shape == b.shape
        d = np.abs(a - b).max(-1)
        assert (d > 2).mean() <= 0.0005, f"{name} t={t}: {(d > 2).mean() * 100:.3f}% of pixels changed (max {d.max()})"
