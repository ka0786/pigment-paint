"""
v5 test A — the whole frame is a shadow theatre (pigment.shadow).

The lamp is lit behind the cloth; Nachiketa and his father are drawn, washed, dyed and punched on screen;
the boy asks three times; the father turns and gives him to Death; the lamp gutters and Yama arrives as a
soft grey shadow from near the lamp that sharpens into colour as he is pressed to the cloth — and only then
do his perforations catch fire.

  python3 scores/shadow_theatre.py out.mp4            full render (25 s)
  python3 scores/shadow_theatre.py bench/sa 6,12,20    stills
"""
import sys, os, math, time
import numpy as np
ROOT = __file__.rsplit("/scores", 1)[0]
sys.path.insert(0, ROOT)
from pigment import *
from pigment.shadow import Stage, smooth
from pigment import puppets as PP

W, H, FLOOR = 1280, 720, 640
SCALE = int(os.environ.get("SCALE", "2"))
GOLD = (242, 198, 112)
DEV = "NotoSerifDevanagari.ttf"
DUR = 25.0
ss = lambda a, b, t: float(smooth(a, b, t))

cv = Canvas(W, H, paper=(0, 0, 0), seed=3, scale=SCALE)
p = Painter(cv, seed=3)
stage = Stage(W, H, scale=SCALE, lamp=(660, 300), floor=FLOOR, spread=900)
# the lamp is lit, steadies, gutters when Death is named, and comes back colder... then the house goes dark
stage.light_curve = lambda t: (ss(0.0, 1.6, t) * (1 - 0.45 * ss(16.0, 17.2, t) + 0.25 * ss(17.2, 19.5, t))
                               * (1 - ss(23.6, 25.0, t)))


def breathe(t, ph, a=0.012):
    return a * math.sin(t * 1.7 + ph)


def boy_pose(t):
    # three asks: the forearm opens, palm up, and falls back
    ask = sum(ss(a, a + 0.5, t) * (1 - ss(a + 1.2, a + 1.8, t)) for a in (8.4, 10.4, 12.4))
    look = ss(19.0, 20.0, t)                                  # he turns his head to the shadow
    return dict(x=360, y=FLOOR, scale=1.55, rot=breathe(t, 0), fupper=-0.35 - 0.55 * ask, ffore=-0.35 - 0.9 * ask,
                bupper=0.12, bfore=-0.15, head=-0.12 * ask - 0.18 * look + breathe(t, 1, 0.02))


def father_pose(t):
    # turned away while the boy asks; at 15 s he wheels round (a puppet turns by flipping) and points
    turn = ss(14.9, 15.15, t)
    sq = abs(1 - 2 * turn)                                    # squash through the turn, like a hide spun on its rod
    flip = turn > 0.5
    pt = ss(15.2, 15.6, t) * (1 - 0.4 * ss(19.0, 21.0, t))
    return dict(x=700, y=FLOOR, flip=flip, scale=1.45, sx=max(0.05, sq), rot=breathe(t, 2),
                fupper=0.08 - 1.45 * pt, ffore=-0.25 + 0.15 * pt, bupper=0.18, bfore=-0.35, head=0.05 * pt)


def yama_pose(t):
    k = ss(17.8, 23.0, t)                                     # from the lamp to the cloth
    return dict(x=1070 - 60 * (1 - k), y=FLOOR + 90 * (1 - k), flip=True, scale=1.3 + 0.7 * (1 - k),
                depth=1.0 - k, opacity=ss(17.6, 19.0, t), rot=breathe(t, 3, 0.008),
                fupper=-0.45, ffore=-1.15, staff=1.6, bupper=0.22, bfore=-0.5, head=0.04)


boy = PP.boy(boy_pose); father = PP.father(father_pose); yama = PP.yama(yama_pose)
e1 = boy.made(1.4, stagger=0.42)
e2 = father.made(2.0, stagger=0.42)
for i, n in enumerate(yama.order):                          # Death needs no making; only his light is lit
    yama.reveal[n] = (-9, 0.1, -9, 0.1, -9, 0.1, 22.4 + 0.06 * i, 1.4)
for pup in (father, boy, yama): stage.add(pup)
print("boy made by", round(e1, 2), "father by", round(e2, 2))
stage.full_frame(p)

# type
p.text("नचिकेता", 250, 110, 2.4, 7.4, size=46, font=DEV, color=GOLD, glow=0.5, fade=1.0, shade=0.0)
p.text("KAṬHA UPANIṢAD", 250, 158, 2.9, 7.4, size=20, font="Cormorant.ttf", color=(250, 236, 210), tracking=8, glow=0.2, fade=1.0)
cap = lambda s_, t0, t1: p.text(s_, W / 2, 682, t0, t1, size=26, font="EBGaramond-Italic.ttf", color=(244, 232, 214),
                                per_word=0.14, fade=0.4, fade_out=0.6)
cap("Father, to whom will you give me?", 8.2, 11.6)
cap("He asked a second time, and a third.", 11.9, 14.6)
cap("To Death I give you.", 15.3, 18.4)
cap("So the boy went to the house of Death.", 19.6, 23.4)

spec = dict(duration=DUR, fps=24, light=(-2.4, -1.5), elev=0.55, glow_cap=6.0, grain=0.0,
            encode=os.environ.get("ENC", "delivery"))
out = sys.argv[1]
prev = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
t = time.time()
p.render(out, spec, previews=prev)
print("render", round(time.time() - t, 1), "s")
