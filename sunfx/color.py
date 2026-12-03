r"""sunfx.color - colours and gradients, one way.

job: turn '#hex' / [r, g, b] into a colour; make a gradient image (named, 2-3 stops at any angle) or fit a picture as a fill
provides: rgb(c) · gradient(size, stops, angle=90) · picture_fill(path, size) · GRADIENTS · MOODS (colour -> bg deep/mid/glow, says, fits) · COMBOS (modern, creative, luxury, fresh, bold, soft)
use: from sunfx import color; img = color.gradient((400, 120), ["#fff2c4", "#e9b84c", "#9b5e1a"], 90)
needs: -
"""
from __future__ import annotations
import math

GRADIENTS = {"gold": ["#fff6cd", "#e9be5c", "#a06c24"], "silver": ["#ffffff", "#e1ecfa", "#aabed7"],
             "rose": ["#fff4f7", "#fac4d4", "#de82a0"], "plum": ["#f8e4fc", "#ba80d2", "#68348a"],
             "bronze": ["#d6a248", "#9e6822", "#623c10"], "sun": ["#ffeca0", "#f6b234", "#c46812"]}

# 2026-11-30 study (a "colour psychology in graphic design" sheet): what each colour says, a background
# set for it (deep, mid, glow) and what it fits. Song reels pick one with spec "mood" (lrc_mv --layout frame).
MOODS = {
    "red":    {"bg": ("#2a0606", "#a3201e", "#ff8a6a"), "says": "energy, passion, urgency", "fits": "festival, sale, party, food"},
    "orange": {"bg": ("#2e1204", "#c25a16", "#ffb36b"), "says": "fun, enthusiasm, confidence", "fits": "friends, youth, selling, social"},
    "yellow": {"bg": ("#2e2004", "#b9860f", "#ffe07a"), "says": "happiness, warmth, attention", "fits": "luck, kids, good news"},
    "green":  {"bg": ("#06210f", "#2f7a45", "#9fe6a8"), "says": "growth, health, freshness", "fits": "future, nature, wellness, money growth"},
    "blue":   {"bg": ("#06142e", "#1f4f9a", "#8cc4ff"), "says": "calm, trust, stability (sadness when deep)", "fits": "tears, night rain, tech, sleep"},
    "purple": {"bg": ("#160a30", "#5b2a9e", "#c79bff"), "says": "luxury, imagination, wisdom", "fits": "glamour, night city, memories, fantasy"},
    "pink":   {"bg": ("#3a0a2a", "#c2417f", "#ff9ccc"), "says": "love, kindness, softness", "fits": "crush, family love, beauty"},
    "brown":  {"bg": ("#1e1108", "#7a4a26", "#e8c08a"), "says": "stability, warmth, natural", "fits": "home, coffee, tradition, countryside"},
    "black":  {"bg": ("#050505", "#26221c", "#e6c36a"), "says": "power, elegance, authority", "fits": "wealth, ceremony, premium (gold on black)"},
    "white":  {"bg": ("#c9ccd2", "#eef0f3", "#ffffff"), "says": "purity, simplicity, modern", "fits": "clean tips, health, minimal"},
}
# Two-to-three colour combinations from the same sheet ("combine 2-3 colours smartly").
COMBOS = {"modern": ["#1f5fd6", "#ffffff", "#9aa3ad"], "creative": ["#e83fb6", "#7b3fe4", "#ff9a2e"],
          "luxury": ["#0b0b0b", "#c9a24a", "#f3e7c4"], "fresh": ["#2fa84f", "#ffffff", "#9ccfa8"],
          "bold": ["#e5262a", "#0b0b0b", "#ffffff"], "soft": ["#f6b3c8", "#ffffff", "#f4e3e8"]}


def rgb(c) -> tuple:
    """PURE. '#rrggbb' | 'rrggbb' | '#rgb' | [r, g, b(, a)] -> (r, g, b). Spaces around a string are ignored (v1.1)."""
    if isinstance(c, str):
        s = c.strip().lstrip("#")
        if len(s) == 3: s = "".join(ch * 2 for ch in s)            # v1.1: CSS shorthand '#fa0' = '#ffaa00'
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(int(v) for v in c[:3])


def gradient(size, stops, angle=90):
    """an RGB image: STOPS (a name from GRADIENTS or a list of colours) blended along ANGLE degrees (90 = top to bottom)."""
    import numpy as np
    from PIL import Image
    w, h = max(1, size[0]), max(1, size[1])
    cols = [np.array(rgb(c), float) for c in (GRADIENTS[stops] if isinstance(stops, str) else stops)]
    if len(cols) == 1: cols = cols * 2
    a = math.radians(angle); yy, xx = np.mgrid[0:h, 0:w]
    t = xx * math.cos(a) + yy * math.sin(a); t = (t - t.min()) / max(1e-6, float(np.ptp(t)))
    seg = t * (len(cols) - 1); i = np.clip(seg.astype(int), 0, len(cols) - 2); f = (seg - i)[..., None]
    c = np.stack(cols); return Image.fromarray((c[i] + (c[i + 1] - c[i]) * f).astype("uint8"))


def picture_fill(path, size):
    """a picture scaled to COVER size and centre-cropped - to pour into letters or a shape."""
    from PIL import Image
    w, h = max(1, size[0]), max(1, size[1]); im = Image.open(path).convert("RGB")
    s = max(w / im.width, h / im.height); im = im.resize((int(im.width * s) + 1, int(im.height * s) + 1))
    l, t = (im.width - w) // 2, (im.height - h) // 2; return im.crop((l, t, l + w, t + h))


def golden_cases():
    return {"color-gradient": gradient((32, 8), ["#000000", "#ff8000", "#ffffff"], 30), "color-rgb": [rgb("#1a2b3c"), rgb([9, 8, 7, 6])]}


def selftest() -> int:
    ok = [rgb("#ff8000") == (255, 128, 0), rgb([1, 2, 3, 4]) == (1, 2, 3)]
    g = gradient((40, 20), ["#000000", "#ffffff"], 0)            # 0 degrees = left to right
    ok += [g.getpixel((0, 10))[0] < 10, g.getpixel((39, 10))[0] > 245]
    v = gradient((20, 40), "gold", 90); ok += [v.getpixel((5, 0)) != v.getpixel((5, 39))]
    for i, x in enumerate(ok): print(f"  {'ok ' if x else 'FAIL'} color {i}")
    return 0 if all(ok) else 1
