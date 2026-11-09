"""
pigment.captions (v6.3): captions from the narration cues.

Every film render writes <out>.srt from the cues (in the language rendered). Burned-in captions are optional, per film:
audio.captions = true or {"style": "luminous", "size": 26, "band": "auto" | "bottom" | "top", "translit": true}.

The luminous style is painterly type in the udbhava manner: warm cream letters with a soft gold glow and a faint
brush grain, on no box. It sits in a safe area (inside 8% of the frame edges) and never on the art: for each line the
renderer looks at the film frames under the bottom band and the top band and puts the caption where the picture is
calmest (dark, few edges); if both are busy it keeps the calmer one and lays a soft shade under the words. A Sanskrit
line with "translit" and "gloss" shows the transliteration (italic) with the gloss in small capitals under it.
Captions are composited during the film assembly (one encode), so a second language re-uses the same scene renders.
"""
import os, re, subprocess
import numpy as np

STYLE = dict(size=26, color=(246, 236, 214), glow=(242, 198, 112), glow_k=0.55, shade=0.0, band="auto", translit=True,
             font_latin="EBGaramond-Italic.ttf", font_gloss="Cormorant.ttf", font_deva="NotoSerifDevanagari.ttf", max_width=0.74)
FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
BANDS = {"bottom": (0.875, 0.935), "top": (0.06, 0.13)}          # caption centre lines (fractions of height): 1 line, 2 lines


def _ts(t):
    t = max(0.0, t); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)) % 1000:03d}"


def lines_of(q, lang="en"):
    """the caption text of a cue: [line, (gloss line)]"""
    if q.get("caption") is False: return []
    txt = (q.get("text") or "").strip()
    if q.get("translit"):
        out = [q["translit"]]
        if q.get("gloss"): out.append(q["gloss"])
        return out
    return [txt] if txt else []


def spans(cues):
    """[(t0, t1, cue)] with each caption ending before the next one starts"""
    cs = sorted([q for q in cues if q.get("text")], key=lambda q: float(q["t"]))
    out = []
    for k, q in enumerate(cs):
        t0 = float(q["t"]); t1 = t0 + float(q.get("dur") or 3.0) + 0.3
        if k + 1 < len(cs): t1 = min(t1, float(cs[k + 1]["t"]) - 0.12)
        out.append((t0, max(t0 + 0.8, t1), q))
    return out


def write_srt(cues, path, lang="en"):
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for t0, t1, q in spans(cues):
            L = lines_of(q, lang)
            if not L: continue
            n += 1; f.write(f"{n}\n{_ts(t0)} --> {_ts(t1)}\n" + "\n".join(L) + "\n\n")
    return path


def _font(name, px):
    from PIL import ImageFont
    return ImageFont.truetype(os.path.join(FONTS, name), int(px))


def _wrap(txt, font, maxw, draw):
    words = txt.split(); lines, cur = [], ""
    for w in words:
        c = (cur + " " + w).strip()
        if cur and draw.textlength(c, font=font) > maxw: lines.append(cur); cur = w
        else: cur = c
    if cur: lines.append(cur)
    if len(lines) > 2:                                   # balance into two lines
        mid = len(words) // 2; lines = [" ".join(words[:mid]), " ".join(words[mid:])]
    return lines


def render_png(lines, W, H, band, st, path, shade=0.0, seed=0):
    """one caption as a full-frame RGBA png: luminous letters, soft glow, brush grain"""
    from PIL import Image, ImageDraw, ImageFilter
    s = H / 720.0
    deva = lambda x: bool(re.search(r"[\u0900-\u097F]", x))
    main, gloss = lines[0], (lines[1] if len(lines) > 1 else None)
    fm = _font(st["font_deva"] if deva(main) else st["font_latin"], st["size"] * s * (0.92 if deva(main) else 1.0))
    fg = _font(st["font_deva"] if gloss and deva(gloss) else st["font_gloss"], st["size"] * s * 0.62)
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    rows = [(r, fm) for r in _wrap(main, fm, W * st["max_width"], probe)]
    if gloss: rows += [(r, fg) for r in _wrap(gloss.upper() if not deva(gloss) else gloss, fg, W * st["max_width"], probe)]
    lh = [int((f.getbbox("Ag")[3] - f.getbbox("Ag")[1]) * (1.75 if f is fm else 1.6)) for _, f in rows]
    total = sum(lh); c = BANDS[band][0 if len(rows) == 1 else 1] * H if band == "bottom" else BANDS[band][0 if len(rows) == 1 else 1] * H
    y = c - total / 2 if band == "top" else min(H * 0.955 - total, c - total / 2)
    if band == "top": y = max(H * 0.045, y)
    A = Image.new("L", (W, H), 0); d = ImageDraw.Draw(A); boxes = []
    for (r, f), h in zip(rows, lh):
        tw = d.textlength(r, font=f)
        if f is fg and not deva(r):                       # small capitals: open tracking
            x = W / 2 - (tw + 0.12 * f.size * (len(r) - 1)) / 2
            for ch in r: d.text((x, y), ch, font=f, fill=200); x += d.textlength(ch, font=f) + 0.12 * f.size
        else: d.text((W / 2 - tw / 2, y), r, font=f, fill=255)
        boxes.append((W / 2 - tw / 2, y, W / 2 + tw / 2, y + h)); y += h
    a = np.asarray(A, np.float32) / 255
    g = np.random.default_rng(seed)
    grain = np.asarray(Image.fromarray((g.random((H // 3 + 1, W // 3 + 1)) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255
    a_core = a * (0.86 + 0.14 * grain)
    glow = np.asarray(A.filter(ImageFilter.GaussianBlur(5 * s)), np.float32) / 255
    halo = np.asarray(A.filter(ImageFilter.GaussianBlur(16 * s)), np.float32) / 255
    col = np.array(st["color"], np.float32) / 255; gcol = np.array(st["glow"], np.float32) / 255
    rgb = np.zeros((H, W, 3), np.float32); alpha = np.zeros((H, W), np.float32)
    if shade > 0:                                         # a soft shade under the words, only when the art there is busy
        sh = np.asarray(A.filter(ImageFilter.GaussianBlur(26 * s)), np.float32) / 255
        sa = np.clip(sh * 6, 0, 1) * shade; alpha = sa
    ga = np.clip(glow * st["glow_k"] * 1.6 + halo * 0.35, 0, 1)
    rgb = rgb * (1 - ga[..., None]) + gcol * ga[..., None]; alpha = alpha + ga * (1 - alpha)
    rgb = rgb * (1 - a_core[..., None]) + col * a_core[..., None]; alpha = alpha + a_core * (1 - alpha)
    rgb = np.where(alpha[..., None] > 1e-4, rgb * (1.0 if True else 1), 0)
    out = np.dstack([np.clip(rgb, 0, 1) * 255, np.clip(alpha, 0, 1) * 255]).astype(np.uint8)
    Image.fromarray(out, "RGBA").save(path, optimize=True)
    return boxes


def _frame(part, t, w=640, h=360):
    """one frame of a scene render, small, as float gray 0..1"""
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", part, "-frames:v", "1", "-vf", f"scale={w}:{h}",
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    if len(r.stdout) < w * h: return None
    return np.frombuffer(r.stdout[:w * h], np.uint8).reshape(h, w).astype(np.float32) / 255


def busyness(g, band):
    """how much art sits where a caption would go: brightness + edges inside the band (0 = empty night sky)"""
    import cv2
    h, w = g.shape; c = BANDS[band][1] * h; y0, y1 = int(max(0, c - 0.075 * h)), int(min(h, c + 0.075 * h))
    reg = g[y0:y1, int(0.14 * w):int(0.86 * w)]
    e = np.abs(cv2.Sobel(reg, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(reg, cv2.CV_32F, 0, 1))
    return float(np.percentile(reg, 90) * 0.8 + e.mean() * 4.0)


def overlays(cues, tl, parts, cap, lang="en", workdir="captions"):
    """-> ([(png, t0, t1, fade)], report) for the film assembly"""
    from .film import scene_at
    st = dict(STYLE); st.update(cap if isinstance(cap, dict) else {})
    os.makedirs(workdir, exist_ok=True)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", parts[0]],
                       capture_output=True, text=True)
    W, H = (int(v) for v in r.stdout.strip().split(",")[:2])
    out, rep = [], []
    for k, (t0, t1, q) in enumerate(spans(cues)):
        L = lines_of(q, lang)
        if not L: continue
        score = {}
        for b in ("bottom", "top"):
            vals = []
            for tt in (t0 + 0.2, (t0 + t1) / 2, t1 - 0.2):
                i, lt, w = max(scene_at(tl, tt), key=lambda x: x[2])
                g = _frame(parts[i], lt)
                if g is not None: vals.append(busyness(g, b))
            score[b] = max(vals) if vals else 0.0
        band = st["band"] if st["band"] in BANDS else ("bottom" if score["bottom"] <= score["top"] * 1.35 else "top")
        busy = score[band]; shade = 0.0 if busy < 0.18 else min(0.45, (busy - 0.18) * 1.5)
        png = os.path.join(workdir, f"cap_{k:02d}_{q.get('id', k)}.png")
        render_png(L, W, H, band, st, png, shade=shade, seed=k)
        out.append((png, t0, t1, 0.35)); rep.append(dict(id=q.get("id"), band=band, busy=round(busy, 3), other=round(score["top" if band == "bottom" else "bottom"], 3), shade=round(shade, 2), lines=L))
    return out, rep
