"""The Arsenal: one swatch sheet of every brush, medium and rule."""
import sys, math, numpy as np
sys.path.insert(0, __file__.rsplit("/scores", 1)[0])
from pigment import *
from pigment import rules as R
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 760
cv = Canvas(W, H, seed=4); p = Painter(cv, seed=4); rng = p.rng
def wave(x, y, w=110, amp=10, n=6):
    xs = np.linspace(x, x + w, n); return R.catmull(np.c_[xs, y + amp * np.sin(np.linspace(0, 3, n))], 8)

labels = []
OCHRE, UMBER, TEAL, IND = (205, 150, 70), (110, 70, 40), (40, 130, 125), (40, 52, 110)
brushes = [("Round", Round(9)), ("Flat", Flat(14)), ("Filbert", Filbert(12)), ("Rigger", Rigger(2.2)),
           ("Fan", Fan(14)), ("Sponge", Sponge(14)), ("Knife", Knife(16)), ("Mop", Mop(18))]
with p.passage("brushes", start=0.0, hands=8):
    for i, (nm, b) in enumerate(brushes):
        x = 40 + i * 152
        med = Watercolor(IND, strength=0.6) if nm == "Mop" else Oil(OCHRE if i % 2 else TEAL)
        if nm == "Sponge":
            for k in range(6): p.stroke([(x + 10 + k * 18, 120), (x + 12 + k * 18, 122)], b, Oil(TEAL), dur=0.1)
        else:
            p.stroke(wave(x, 120), b, med, dur=0.8, dry=0.5 if nm in ("Flat", "Fan") else 0.2,
                     drybrush=0.8 if nm == "Flat" else 0)
        labels.append((x, 160, nm))
with p.passage("media", start=0.2, hands=8):
    x = 40
    p.stroke(wave(x, 260, amp=6), Mop(22), Watercolor((200, 80, 60), strength=0.7)); labels.append((x, 300, "Watercolour"))
    x += 152; p.stroke(wave(x, 260), Round(5), Ink((25, 25, 40))); labels.append((x, 300, "Ink"))
    x += 152; p.stroke(wave(x, 260), Round(8), Charcoal((30, 30, 30)), drybrush=0.3); labels.append((x, 300, "Charcoal"))
    x += 152; p.stroke(wave(x, 260), Round(9), Gouache((230, 120, 60))); labels.append((x, 300, "Gouache"))
    x += 152; p.stroke(wave(x, 260), Filbert(12), Oil((60, 110, 190))); p.stroke(wave(x + 20, 266), Filbert(10), Oil((240, 230, 210), pickup=0.6)); labels.append((x, 300, "Oil, wet-in-wet"))
    x += 152; p.stroke(wave(x, 260, amp=3), Knife(22), Oil((220, 200, 160), body=2.5)); labels.append((x, 300, "Knife impasto"))
    x += 152
    p.stroke(wave(x, 255, amp=4), Mop(20), Watercolor((60, 90, 180), strength=0.6))
    p.stroke(wave(x + 30, 268, w=70, amp=4), Round(10), Watercolor((220, 160, 40), strength=0.6, water=1.0))
    labels.append((x, 300, "Wet-in-wet bloom"))
    x += 152; p.stroke(wave(x, 260, amp=4), Flat(20), Watercolor((90, 80, 70), strength=0.9)); labels.append((x, 300, "Granulating wash"))
with p.passage("ground", start=0.0, hands=1):
    for path in R.bands(30, W - 30, 360, 700, 9, rng, alternate=True):
        p.stroke(path, Mop(36), Watercolor((30, 40, 90), strength=0.7), dur=0.6)
with p.passage("dark", after="ground", gap=3.0, hands=8):
    x = 40
    p.stroke(wave(x, 440), Round(9), Chalk((235, 225, 200)), drybrush=0.2); labels.append((x, 480, "Chalk"))
    x += 152; p.stroke(wave(x, 440), Filbert(10), GoldLeaf()); labels.append((x, 480, "Gold leaf"))
    x += 152; p.stroke(wave(x, 440), Round(8), Light((255, 190, 110), intensity=0.25)); p.stroke(wave(x, 440), Rigger(1.6), Gouache((255, 240, 210))); labels.append((x, 480, "Light"))
    x += 152; p.stroke(wave(x, 440), Rigger(2.0), Gouache((240, 240, 235)), taper=(0.3, 0.6)); labels.append((x, 480, "Rigger line"))
    x += 152
    for pt in R.scatter(x + 55, 440, 50, 18, 40, rng):
        p.stroke([pt, pt + 0.5], Round(rng.uniform(0.8, 2.2)), Gouache((250, 245, 230)), dur=0.02)
    labels.append((x, 480, "Spatter (rule)"))
    x += 152
    m = R.poly_mask(W, H, R.catmull([(x, 420), (x + 110, 415), (x + 100, 465), (x + 10, 460)], closed=True))
    for path in R.fill_region(m, 4, -0.5, rng): p.stroke(path, Filbert(3), Gouache((90, 200, 180)), dur=0.05)
    labels.append((x, 480, "Fill region (rule)"))
    x += 152
    field = lambda X, Y: math.sin(X / 25) * 0.9 + math.cos(Y / 20) * 0.5
    for path in R.flow_strokes(field, [(x + rng.uniform(0, 60), 420 + rng.uniform(0, 40)) for _ in range(10)], 50):
        p.stroke(path, Rigger(1.4), Gouache((180, 170, 240)), dur=0.2)
    labels.append((x, 480, "Flow field (rule)"))
    x += 152
    N, P, rad = R.space_colonization((x + 55, 470), R.scatter(x + 55, 410, 50, 30, 120, rng), step=4, influence=40, kill=6, trunk_len=20)
    for pts, rr, d in R.limbs(N, P, rad):
        p.stroke(pts, Rigger(1), Oil((230, 180, 100)), radii=rr * 0.9 + 0.3, dur=0.15, taper=(0.0, 0.3), end_p=0.5)
    labels.append((x, 480, "Tree growth (rule)"))
spec = {"duration": p.ends["dark"] + 2.0, "fps": 24, "light": (-2.3, -2.3)}
print(p.log)
p.render("/tmp/arsenal", spec, previews=[spec["duration"] - 0.1])
im = Image.open(f"/tmp/arsenal_{spec['duration'] - 0.1:05.1f}.png"); d = ImageDraw.Draw(im)
f = ImageFont.load_default(15)
for x, y, t in labels:
    d.text((x, y + (0 if y < 400 else 0)), t, font=f, fill=(60, 50, 40) if y < 400 else (225, 215, 195))
ft = ImageFont.load_default(22)
d.text((40, 30), "PIGMENT · the arsenal", font=ft, fill=(60, 50, 40))
d.text((40, 70), "brushes (oil)", font=f, fill=(120, 100, 80)); d.text((40, 215), "media", font=f, fill=(120, 100, 80))
d.text((40, 540), "on a dark wash: opaque, metal, light, and rules", font=f, fill=(200, 190, 170))
im.save(sys.argv[1] if len(sys.argv) > 1 else "arsenal.png")
