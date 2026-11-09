"""
pigment.acting (v6.3): characters that act on cue.

Named gestures are keyframed limb poses. On a stage puppet:
    "gestures": [{"g": "bow", "t": "cue:c04", "dur": 1.6}, {"g": "point", "t": 9.0, "dur": 2.0, "hold": true},
                 {"g": "walk", "t": 3, "dur": 4, "to": 900}, {"g": "turn_head", "t": 6, "amount": -0.4}]
Each gesture eases from wherever the puppet is at t into its pose (attack ~30% of dur), holds, and eases back
(unless "hold": true, which keeps the pose); "amount" scales it (1 = the default pose, -1 the mirror). On a moving
layer (a creature or figure on its own sheet, with a "pivot"), "bow", "nod", "raise" and "turn_head" tilt the sheet.

GESTURES (puppet joints, radians; negative raises an arm forward):
  bow        torso and head bend forward                  point      front arm straight out
  raise_palm front forearm up, palm out (blessing)        offer      both arms forward and low (giving)
  turn_head  head turns (amount -1 looks back)            nod        a small dip of the head
  sit        the body lowers and settles (holds)          walk       walks to "to" (x) with a stride
  pray       both forearms up together                    lift       front arm rises high (lifting)

Speaking. A narration cue with "speaker": "<name>" makes that character move with the voice during its line: a
stage puppet (its "name", or its type) flaps its "jaw" part if it has one and otherwise nods its head; a moving layer
(the sheet a creature is drawn on) tilts about its pivot. Both follow the wav's loudness envelope (smoothed), so
the motion is subtle and in time with the words.
"""
import math
import numpy as np

GESTURES = {
    "bow": dict(torso=0.42, head=0.3, fupper=0.25),
    "point": dict(fupper=-1.45, ffore=-0.1, fhand=0.0),
    "raise_palm": dict(fupper=-0.55, ffore=-1.9, fhand=-0.5),
    "offer": dict(fupper=-0.75, ffore=-0.55, bupper=-0.7, bfore=-0.6, torso=0.12),
    "turn_head": dict(head=0.35),
    "nod": dict(head=0.16),
    "sit": dict(torso=0.08),
    "pray": dict(fupper=-0.35, ffore=-2.2, bupper=-0.35, bfore=-2.2, head=0.12),
    "lift": dict(fupper=-2.4, ffore=-0.3),
    "walk": dict(),
}
LAYER_GESTURES = {"bow": dict(rot=0.07, dy=4), "nod": dict(rot=0.035), "raise": dict(rot=-0.07, dy=-3), "turn_head": dict(rot=-0.05)}
DEFAULT_DUR = {"bow": 1.6, "point": 1.8, "raise_palm": 2.0, "offer": 2.0, "turn_head": 1.2, "nod": 0.7, "sit": 1.4, "pray": 2.2, "lift": 1.8, "walk": 3.0}
HOLDS = {"sit"}


def expand_puppet(P, pose_fn, height=150.0):
    """puppet spec with 'gestures' -> (keys, walks) with the gestures compiled into pose keys"""
    keys = [dict(k) for k in P["keys"]]; walks = [dict(w) for w in P.get("walk", [])]
    for g in sorted(P.get("gestures", []), key=lambda g: float(g["t"])):
        name = g["g"]; t0 = float(g["t"]); d = float(g.get("dur", DEFAULT_DUR.get(name, 1.6))); amt = float(g.get("amount", 1.0))
        if name == "walk":
            walks.append(dict(t0=t0, t1=t0 + d, to=g.get("to"), stride=g.get("stride", 0.7), bob=g.get("bob", 3.0), swing=g.get("swing", 0.3))); continue
        cur = pose_fn(sorted(keys, key=lambda k: k["t"]))(t0)
        peak = {j: float(cur.get(j, 0.0)) + v * amt for j, v in GESTURES[name].items()}
        if name == "sit": peak["y"] = float(cur.get("y", 640)) + 0.22 * height * float(cur.get("scale", 1.0)) * amt
        rest = {j: float(cur.get(j, 0.0)) if j != "y" else float(cur.get("y", 640)) for j in peak}
        hold = g.get("hold", name in HOLDS)
        a = min(0.45 * d, max(0.25, 0.3 * d))
        new = [dict(t=t0, **rest), dict(t=t0 + a, **peak)]
        if not hold: new += [dict(t=t0 + d - a, **peak), dict(t=t0 + d, **rest)]
        later = [k for k in keys if k["t"] > t0 + (d if not hold else a)]
        span_end = t0 + (d if not hold else a)
        keys = [k for k in keys if not (t0 <= k["t"] <= span_end and set(k) - {"t", "ease"} <= set(peak) | {"x", "scale", "flip", "rot", "depth", "opacity", "sx"})] + new
        if hold:                                   # later keys that do not set these joints keep the held pose
            for k in later:
                for j, v in peak.items(): k.setdefault(j, v)
    return sorted(keys, key=lambda k: k["t"]), walks


def layer_moves(gestures):
    """layer gestures -> [(t0, dur, dx, dy, rot)] pairs of moves (out, and back unless hold)"""
    out = []
    for g in sorted(gestures, key=lambda g: float(g["t"])):
        lg = LAYER_GESTURES.get(g["g"]);
        if lg is None: continue
        t0 = float(g["t"]); d = float(g.get("dur", DEFAULT_DUR.get(g["g"], 1.4))); amt = float(g.get("amount", 1.0))
        a = min(0.45 * d, max(0.25, 0.3 * d))
        out.append(dict(t0=t0, dur=a, dy=lg.get("dy", 0) * amt, rot=lg.get("rot", 0) * amt, back=not g.get("hold", False), t1=t0 + d - a, back_dur=a))
    return out


def envelope(path, fps=24.0):
    """a wav's loudness envelope at fps: 0..1, smoothed (attack fast, release slower)"""
    from scipy.io import wavfile
    sr, x = wavfile.read(path); x = x.astype(np.float64)
    if x.ndim == 2: x = x.mean(1)
    x /= (np.abs(x).max() + 1e-9)
    hop = int(sr / fps); n = max(1, len(x) // hop)
    e = np.sqrt(np.array([np.mean(x[i * hop:(i + 1) * hop] ** 2) for i in range(n)]))
    e = e / (np.percentile(e, 95) + 1e-9); e = np.clip(e, 0, 1.2)
    out = np.zeros_like(e); v = 0.0
    for i, s in enumerate(e):
        v = v + (s - v) * (0.6 if s > v else 0.25); out[i] = v
    return out


class Speech:
    """the voice envelopes of a scene's cues by speaker: speech(name, t) -> 0..1 (0 outside its lines)"""
    def __init__(self, items, fps=24.0):
        self.fps = fps; self.by = {}
        for it in items:
            try: env = envelope(it["wav"], fps)
            except Exception: continue
            self.by.setdefault(it["speaker"], []).append((float(it["t"]), env))

    def __call__(self, who, t):
        for t0, env in self.by.get(who, ()):
            i = (t - t0) * self.fps
            if 0 <= i < len(env) - 1:
                j = int(i); f = i - j; return float(env[j] * (1 - f) + env[j + 1] * f)
        return 0.0

    def __contains__(self, who): return who in self.by


def speaking_pose(pf, speech, who, has_jaw):
    """wrap a puppet pose function: jaw flap (or a head nod) with the voice"""
    def f(t):
        out = pf(t); e = speech(who, t)
        if e > 0:
            if has_jaw: out["jaw"] = out.get("jaw", 0.0) + 0.28 * e
            else: out["head"] = out.get("head", 0.0) + 0.06 * e * (0.6 + 0.4 * math.sin(t * 9.0))
        return out
    return f
