r"""sunfx.glowfx - our own smooth, glossy overlay effects (bokeh, light leak, flare, sparkles, petals, snow, fireflies, gold dust, hearts) as transparent frames for glamour / greeting / family reels.

job: render one named glow effect at time t as a transparent RGBA frame (pure function of t, seeded, recolourable) and lay it on a picture
provides: names() -> [name] · info(name) -> {kind, loop, period|dur, about} · render(name, t, W, H, seed=1, palette=None, **opts) -> RGBA Image · place(base, layer, opacity=1.0, mode="over") -> RGB Image · apply(base, name, t, seed=1, palette=None, opacity=1.0, **opts) -> RGB Image
use: from sunfx import glowfx; fr = glowfx.render("bokeh", t, 1080, 1920, palette=["#ffd6e8", "#fff2c4"]); out = glowfx.place(img, fr, mode="screen")
needs: color, check

METHOD (copied from pixelfx, MIT, vendor/pixelfx - the method, not code): every effect is a PURE function of t;
looped effects use only whole cycles of their `period`, so the frame at t and at t + period is the same frame (a seamless
tile); light goes into a separate ADDITIVE buffer (numpy add, then clip); one seeded RNG per (effect, seed) makes every
frame reproducible; a palette ramp recolours. Particles render at half size (opts quality=0.5) and upscale smoothly;
a fixed dither breaks 8-bit banding in soft gradients.
opts (all optional): period (loops, seconds) · dur (one-shots) · density (count x) · size (size x) · intensity (x) ·
cx, cy (emitter for sparkle-burst / heart-burst / flare-sweep, fractions) · quality (render scale, 0.5)
kinds: light = additive glow (place with mode="screen" or "over") · cover = solid-ish things (petals, snow, hearts: "over")
"""
from __future__ import annotations
import math, zlib
import numpy as np
from PIL import Image

if __name__ == "__main__":                                       # run as a script: let the package import
    import sys as _sys; _sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from sunfx import color as _color


class GlowfxError(ValueError):
    pass


FX = {
    "bokeh":         {"kind": "light", "loop": True,  "period": 10.0, "about": "soft out-of-focus discs drifting, varied size and alpha",
                      "palette": ["#ffe7c2", "#ffc6dc", "#fff8ee", "#d9c6ff"]},
    "light-leak":    {"kind": "light", "loop": True,  "period": 8.0,  "about": "warm film light leak breathing in from the edges",
                      "palette": ["#5a0e04", "#e2380e", "#ff8a2a", "#ffd58f", "#fff4e2"]},
    "flare-sweep":   {"kind": "light", "loop": False, "dur": 1.4,     "about": "a lens flare + anamorphic streak crossing the frame once (cy = its height)",
                      "palette": ["#fff6e8", "#ffcf8a", "#8fd0ff", "#ff9fc8"]},
    "sparkle-burst": {"kind": "light", "loop": False, "dur": 1.8,     "about": "glitter burst from a point, twinkling 4-point stars that fade",
                      "palette": ["#ffffff", "#ffe9a8", "#ffd1e6", "#d7f0ff"]},
    "petals":        {"kind": "cover", "loop": True,  "period": 12.0, "about": "soft falling sakura petals, tumbling, depth of field by size",
                      "palette": ["#f28db3", "#ffc4d8", "#fff0f5"]},
    "snow-soft":     {"kind": "cover", "loop": True,  "period": 12.0, "about": "soft round snow at three depths",
                      "palette": ["#ffffff", "#eef6ff"]},
    "fireflies":     {"kind": "light", "loop": True,  "period": 10.0, "about": "glowing dots wandering and pulsing",
                      "palette": ["#fff7a8", "#e2ff86", "#ffd77a"]},
    "gold-dust":     {"kind": "light", "loop": True,  "period": 8.0,  "about": "fine gold particles drifting up with a shimmer",
                      "palette": ["#8a5a12", "#e9b84c", "#ffe7a0", "#fffaf0"]},
    "heart-burst":   {"kind": "cover", "loop": False, "dur": 2.2,     "about": "glossy hearts popping out of a point, floating up and fading",
                      "palette": ["#ff4f7b", "#ff8fb1", "#ffd0de"]},
}


def names() -> list:
    return list(FX)


def info(name: str) -> dict:
    if name not in FX: raise GlowfxError(f"unknown glow effect {name!r} (one of: {', '.join(FX)})")
    d = {k: v for k, v in FX[name].items() if k != "palette"}
    return d


# ---------------- small pure helpers ----------------
def _pal(palette, name):
    cols = palette or FX[name]["palette"]
    out = np.array([_color.rgb(c) for c in cols], np.float32) / 255.0
    return out if len(out) > 1 else np.vstack([out, out])


def _ramp(pal, v):
    """PURE. v (array 0..1) -> colours along the palette stops."""
    v = np.clip(np.asarray(v, np.float32), 0, 1); xs = np.linspace(0, 1, len(pal))
    return np.stack([np.interp(v, xs, pal[:, c]) for c in range(3)], -1).astype(np.float32)


def _rng(name, seed):
    return np.random.default_rng(zlib.crc32(name.encode()) * 7919 + int(seed))


def _ss(e0, e1, x):  # smoothstep
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


def _win(x, y, R, w, h):
    """the window of a sprite of radius R centred at (x, y) (float px), clipped; local dx, dy to the exact centre."""
    x0, y0 = max(int(math.floor(x - R)), 0), max(int(math.floor(y - R)), 0)
    x1, y1 = min(int(math.ceil(x + R)) + 1, w), min(int(math.ceil(y + R)) + 1, h)
    if x0 >= x1 or y0 >= y1: return None
    dx = (np.arange(x0, x1, dtype=np.float32) + 0.5 - x)[None, :]
    dy = (np.arange(y0, y1, dtype=np.float32) + 0.5 - y)[:, None]
    return (slice(y0, y1), slice(x0, x1)), dx, dy


def _add(L, sl, a, col):
    L[(slice(None),) + sl] += a[None] * _c(col)


def _over(C, A, sl, a, col):
    a3 = a[None]; ix = (slice(None),) + sl; C[ix] = C[ix] * (1 - a3) + a3 * _c(col); A[sl] = A[sl] + a * (1 - A[sl])


def _c(col):
    """a colour (3,) or a per-pixel colour (h, w, 3) -> planar, to broadcast on a (3, h, w) buffer."""
    col = np.asarray(col, np.float32)
    return col[:, None, None] if col.ndim == 1 else col.transpose(2, 0, 1)


def _gauss(dx, dy, s):
    return np.exp(-(dx * dx + dy * dy) / (2 * s * s))


def _star(dx, dy, r, thin):
    """a 4-point star: two crossing thin rays + a soft core, peak 1."""
    ax, ay = np.abs(dx), np.abs(dy)
    rx = np.exp(-(dy * dy) / (2 * thin * thin)) * np.clip(1 - ax / r, 0, 1) ** 2
    ry = np.exp(-(dx * dx) / (2 * thin * thin)) * np.clip(1 - ay / r, 0, 1) ** 2
    core = _gauss(dx, dy, max(thin * 1.6, 0.6))
    return np.clip(np.maximum(rx, ry) * 0.9 + core, 0, 1)


def _cyc(u, n, ph):  # PURE. a whole number n of cycles over the period -> seamless
    return np.sin(2 * np.pi * (n * u) + ph)


# ---------------- the effects: each fills C (cover colour, premultiplied), A (cover alpha), L (additive light) ----------------
def _bokeh(C, A, L, u, tt, rng, pal, o, S, w, h):
    n = max(1, int(round(30 * o["density"])))
    x0, y0 = rng.random(n), rng.random(n); ph = rng.random((n, 3)) * 6.283
    r = S * (0.035 + 0.11 * rng.random(n) ** 1.6) * o["size"]
    al = (0.16 + 0.34 * rng.random(n)) * o["intensity"]
    soft = 0.10 + 0.35 * rng.random(n); col = pal[rng.integers(0, len(pal), n)]
    ax, ay = 0.03 + 0.05 * rng.random(n), 0.03 + 0.06 * rng.random(n)
    for i in np.argsort(-r):
        x = (x0[i] + ax[i] * _cyc(u, 1, ph[i, 0])) * w; y = (y0[i] + ay[i] * _cyc(u, 1, ph[i, 1])) * h
        wv = _win(x, y, r[i] * 1.1, w, h)
        if wv is None: continue
        sl, dx, dy = wv; d = np.sqrt(dx * dx + dy * dy) / r[i]
        disc = 1 - _ss(1 - soft[i], 1.0, d)                       # flat disc, soft edge
        disc = disc * (0.8 + 0.35 * _ss(0.55, 0.95, d))          # slightly brighter rim (lens look)
        _add(L, sl, disc * al[i] * (0.75 + 0.25 * _cyc(u, 1, ph[i, 2])), col[i])


def _light_leak(C, A, L, u, tt, rng, pal, o, S, w, h):
    gw, gh = max(8, w // 6), max(8, h // 6)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32); xx = (xx + .5) / gw * w / S; yy = (yy + .5) / gh * h / S
    W_, H_ = w / S, h / S; ph = rng.random(6) * 6.283
    v = np.zeros((gh, gw), np.float32)
    # blob 1: left edge, sliding up and down; blob 2: top-right corner; band: a soft diagonal from the top-left
    bx, by = -0.12, H_ * (0.38 + 0.22 * math.sin(2 * math.pi * u + ph[0]))
    v += 1.15 * np.exp(-(((xx - bx) / 0.42) ** 2 + ((yy - by) / 0.75) ** 2))
    cx2, cy2 = W_ + 0.05, H_ * (0.12 + 0.08 * math.sin(2 * math.pi * u + ph[1]))
    v += 0.9 * np.exp(-(((xx - cx2) / 0.38) ** 2 + ((yy - cy2) / 0.45) ** 2))
    dpos = 0.55 + 0.25 * math.sin(2 * math.pi * u + ph[2])
    band = (xx + yy * 0.6) / (1 + 0.6) - dpos
    v += 0.35 * np.exp(-(band / 0.16) ** 2) * np.exp(-((xx + yy) / (W_ + H_) * 2.2) ** 2)
    breathe = 0.72 + 0.28 * math.sin(2 * math.pi * u + ph[3])
    v = v * breathe * o["intensity"]
    v = v * 1.45
    lite = _ramp(pal, np.clip(v, 0, 1) ** 0.7) * np.clip(v, 0, 1.3)[..., None] * 1.1
    try:
        import cv2
        L += cv2.resize(np.ascontiguousarray(lite), (w, h), interpolation=cv2.INTER_CUBIC).transpose(2, 0, 1)
    except ImportError:
        for c in range(3): L[c] += np.asarray(Image.fromarray(lite[..., c], "F").resize((w, h), Image.BICUBIC))


def _flare(C, A, L, u, tt, rng, pal, o, S, w, h):
    dur = o["dur"]
    if tt < 0 or tt >= dur: return
    p = tt / dur; env = math.sin(math.pi * p) ** 1.5 * o["intensity"]
    cy = o["cy"] * h; slope = 0.18 * h
    sx = (-0.25 + 1.5 * (p * p * (3 - 2 * p) * 0.6 + p * 0.4)) * w; sy = cy - slope * (0.5 - p)
    xs = (np.arange(w, dtype=np.float32) + .5)[None, :]; ys = (np.arange(h, dtype=np.float32) + .5)[:, None]
    c0, c1, c2 = pal[0], pal[1 % len(pal)], pal[2 % len(pal)]
    # anamorphic streak (separable) + wide warm haze + hot core
    streak = np.exp(-((ys - sy) ** 2) / (2 * (0.006 * S * o["size"]) ** 2)) * np.exp(-((xs - sx) ** 2) / (2 * (0.55 * w) ** 2))
    L += (streak * 0.9 * env)[None] * (c2 * 0.6 + c0 * 0.5)[:, None, None]
    haze = np.exp(-((ys - sy) ** 2) / (2 * (0.22 * S) ** 2)) * np.exp(-((xs - sx) ** 2) / (2 * (0.30 * S) ** 2))
    L += (haze * 0.45 * env)[None] * c1[:, None, None]
    wv = _win(sx, sy, 0.16 * S * o["size"], w, h)
    if wv:
        sl, dx, dy = wv; _add(L, sl, _star(dx, dy, 0.16 * S * o["size"], 0.012 * S) * env, c0)
        _add(L, sl, _gauss(dx, dy, 0.03 * S * o["size"]) * env, c0)
    # ghosts along the line from the source through the frame centre
    gx, gy = w / 2 - sx, h / 2 - sy
    for k, rr, a, ci in ((0.6, 0.035, .22, 1), (1.25, 0.06, .14, 2), (1.6, 0.025, .25, 3), (2.1, 0.09, .08, 1)):
        x, y = sx + gx * k, sy + gy * k; R = rr * S * o["size"]; wv = _win(x, y, R * 1.2, w, h)
        if not wv: continue
        sl, dx, dy = wv; d = np.sqrt(dx * dx + dy * dy) / R
        ring = (1 - _ss(0.8, 1.0, d)) * (0.55 + 0.45 * _ss(0.5, 0.95, d))
        _add(L, sl, ring * a * env, pal[ci % len(pal)])


def _sparkle(C, A, L, u, tt, rng, pal, o, S, w, h):
    dur = o["dur"]; n = max(1, int(round(110 * o["density"])))
    ang = rng.random(n) * 6.283; spd = (0.2 + 0.9 * rng.random(n) ** 0.7) * S
    life = dur * (0.55 + 0.45 * rng.random(n)); r = S * (0.02 + 0.05 * rng.random(n) ** 2) * o["size"]
    tw = 10 + 16 * rng.random(n); ph = rng.random(n) * 6.283; col = pal[rng.integers(0, len(pal), n)]
    if tt < 0 or tt >= dur: return
    cx, cy, k = o["cx"] * w, o["cy"] * h, 3.2
    if tt < 0.35:                                                 # the first flash at the emitter
        wv = _win(cx, cy, 0.18 * S, w, h)
        if wv:
            sl, dx, dy = wv; f = 1.3 * (1 - tt / 0.35) ** 2 * o["intensity"]
            _add(L, sl, _gauss(dx, dy, 0.05 * S) * f, pal[0]); _add(L, sl, _star(dx, dy, 0.18 * S, 0.008 * S) * f, pal[0])
    trav = (1 - math.exp(-k * tt)) / k
    for i in range(n):
        if tt >= life[i]: continue
        x = cx + math.cos(ang[i]) * spd[i] * trav; y = cy + math.sin(ang[i]) * spd[i] * trav + 0.12 * S * tt * tt
        fade = (1 - tt / life[i]) ** 1.4; twk = (0.45 + 0.55 * math.sin(tw[i] * tt + ph[i]) ** 2)
        a = 1.5 * fade * twk * o["intensity"]
        if a < 0.01: continue
        wv = _win(x, y, r[i], w, h)
        if not wv: continue
        sl, dx, dy = wv; st = _star(dx, dy, r[i], max(0.7, r[i] * 0.06))
        _add(L, sl, (st + _gauss(dx, dy, r[i] * 0.3) * 0.35) * a, col[i])


def _aa(f, soft_px):
    """PURE. An implicit shape f (< 0 inside) -> alpha with a smooth edge SOFT_PX pixels wide (f / |grad f| ~ distance)."""
    if min(f.shape) < 2: return (f < 0).astype(np.float32)
    gy, gx = np.gradient(f)
    d = f / (np.sqrt(gx * gx + gy * gy) + 1e-6)
    return np.clip(0.5 - d / max(soft_px, 0.5), 0, 1).astype(np.float32)


def _blur(a, sigma):
    """PURE. Gaussian blur of a small sprite (depth of field); cv2 when present, PIL otherwise."""
    if sigma < 0.6: return a
    try:
        import cv2
        return cv2.GaussianBlur(a, (0, 0), sigma)
    except ImportError:
        from PIL import ImageFilter
        return np.asarray(Image.fromarray(a, "F").filter(ImageFilter.GaussianBlur(sigma)), np.float32)


def _petal_alpha(dx, dy, r, ang, squash, soft):
    """a sakura petal: narrow at the base, wide at the tip with a small V notch; SQUASH (0..1) = turned edge-on."""
    ca, sa = math.cos(ang), math.sin(ang)
    px = (dx * ca + dy * sa) / r; py = (-dx * sa + dy * ca) / r
    b = 0.58 * (0.62 + 0.38 * np.clip(px, -1, 1)) * max(squash, 0.12)          # half-width grows toward the tip
    f1 = np.sqrt(px * px + (py / b) ** 2) - 1.0
    f2 = 1.3 * np.abs(py) / max(squash, 0.12) - (px - 0.8)                        # outside the notch when > 0
    f = np.maximum(f1, -f2 * 0.6)
    shade = 0.82 + 0.18 * _ss(-1, 0.6, -px)                                       # 1 at the base, 0.82 at the tip
    return _blur(_aa(f, 1.0), soft * r * 0.35), np.sqrt(px * px + py * py), shade


def _petals(C, A, L, u, tt, rng, pal, o, S, w, h):
    n = max(1, int(round(30 * o["density"])))
    z = rng.random(n); x0, y0 = rng.random(n), rng.random(n); ph = rng.random((n, 4)) * 6.283
    r = S * (0.022 + 0.055 * z ** 1.3) * o["size"]; fall = 1 + (z > 0.66).astype(int)        # near ones fall faster
    sway = 0.03 + 0.05 * rng.random(n); swn = rng.integers(1, 3, n)
    rot = rng.choice([-2, -1, 1, 2], n); flip = rng.integers(1, 4, n); cv = rng.random(n)
    span = 1 + 0.2
    for i in np.argsort(z):                                       # far first, near last
        y = ((y0[i] + fall[i] * u) % 1.0 * span - 0.1) * h
        x = (x0[i] + sway[i] * _cyc(u, swn[i], ph[i, 0])) * w
        ang = ph[i, 1] + 2 * math.pi * rot[i] * u; sq = 0.25 + 0.75 * abs(math.cos(2 * math.pi * flip[i] * u + ph[i, 2]))
        dof = abs(z[i] - 0.45) * 1.6                              # sharp in the middle depth, soft near and far
        soft = 0.06 + 0.5 * dof
        wv = _win(x, y, r[i] * 1.15 + 3 * soft * r[i] * 0.35 + 1, w, h)
        if not wv: continue
        sl, dx, dy = wv; a, d, shade = _petal_alpha(dx, dy, r[i], ang, sq, soft)
        a = a * (0.7 + 0.28 * (1 - min(dof, 1))) * (0.8 + 0.2 * sq) * o["intensity"]
        base = _ramp(pal, np.full(1, cv[i] * 0.6))[0]; tip = _ramp(pal, np.full(1, 0.6 + cv[i] * 0.4))[0]
        m = ((shade - 0.82) / 0.18)[..., None]                    # 1 at the base of the petal, 0 at the tip
        col = tip[None, None, :] * m + base[None, None, :] * (1 - m)
        col = np.clip(col * (0.85 + 0.15 * sq) + 0.06 * (1 - np.clip(d, 0, 1))[..., None], 0, 1)
        _over(C, A, sl, np.clip(a, 0, 1), col)


def _snow(C, A, L, u, tt, rng, pal, o, S, w, h):
    span = 1.15
    for cnt, rlo, rhi, alpha, fall, soft, swayA in ((70, .0028, .0045, .55, 1, .45, .012), (50, .006, .010, .85, 2, .35, .02),
                                                     (10, .018, .03, .5, 3, .85, .03)):
        n = max(1, int(round(cnt * o["density"])))
        x0, y0 = rng.random(n), rng.random(n); ph = rng.random(n) * 6.283; swn = rng.integers(1, 3, n)
        r = S * (rlo + (rhi - rlo) * rng.random(n)) * o["size"]; col = pal[rng.integers(0, len(pal), n)]
        for i in range(n):
            y = ((y0[i] + fall * u) % 1.0 * span - 0.075) * h
            x = (x0[i] + swayA * _cyc(u, swn[i], ph[i])) * w
            R = max(r[i], 0.9); wv = _win(x, y, R * 1.3, w, h)
            if not wv: continue
            sl, dx, dy = wv; d = np.sqrt(dx * dx + dy * dy) / R
            a = (1 - _ss(1 - soft, 1.15, d)) * alpha * o["intensity"]
            _over(C, A, sl, np.clip(a, 0, 1), col[i])


def _fireflies(C, A, L, u, tt, rng, pal, o, S, w, h):
    n = max(1, int(round(24 * o["density"])))
    x0, y0 = 0.08 + 0.84 * rng.random(n), 0.1 + 0.85 * rng.random(n); ph = rng.random((n, 5)) * 6.283
    m1, m2 = rng.integers(1, 3, n), rng.integers(2, 4, n); blink = rng.integers(2, 6, n)
    r = S * (0.008 + 0.007 * rng.random(n)) * o["size"]; col = pal[rng.integers(0, len(pal), n)]
    for i in range(n):
        x = (x0[i] + 0.07 * _cyc(u, m1[i], ph[i, 0]) + 0.025 * _cyc(u, m2[i], ph[i, 1])) * w
        y = (y0[i] + 0.05 * _cyc(u, m1[i], ph[i, 2]) + 0.02 * _cyc(u, m2[i], ph[i, 3])) * h
        b = (0.5 + 0.5 * _cyc(u, blink[i], ph[i, 4])) ** 2 * 0.9 + 0.1
        wv = _win(x, y, r[i] * 9, w, h)
        if not wv: continue
        sl, dx, dy = wv
        g = _gauss(dx, dy, r[i] * 0.7) * 1.6 + _gauss(dx, dy, r[i] * 3.2) * 0.55
        _add(L, sl, g * b * o["intensity"], col[i])


def _gold_dust(C, A, L, u, tt, rng, pal, o, S, w, h):
    n = max(1, int(round(150 * o["density"])))
    x0, y0 = rng.random(n), rng.random(n); ph = rng.random((n, 3)) * 6.283; rise = rng.integers(1, 3, n)
    r = S * (0.0022 + 0.005 * rng.random(n) ** 2) * o["size"]; shim = rng.integers(3, 10, n)
    glint = rng.random(n) < 0.12; cv = rng.random(n); span = 1.1
    cols = _ramp(pal, 0.35 + 0.65 * cv)
    for i in range(n):
        y = ((y0[i] - rise[i] * u) % 1.0 * span - 0.05) * h
        x = (x0[i] + 0.015 * _cyc(u, 1, ph[i, 0]) + 0.006 * _cyc(u, 3, ph[i, 1])) * w
        s = (0.5 + 0.5 * _cyc(u, shim[i], ph[i, 2])) ** 4
        b = (0.35 + 1.3 * s) * o["intensity"]
        R = r[i] * (7 if glint[i] else 2.6); wv = _win(x, y, R, w, h)
        if not wv: continue
        sl, dx, dy = wv
        g = _gauss(dx, dy, max(r[i], 0.55)) + _gauss(dx, dy, max(r[i], 0.55) * 2.4) * 0.25
        if glint[i]: g = g + _star(dx, dy, R, 0.5) * s * 0.8
        _add(L, sl, g * b, cols[i])


def _heart_alpha(dx, dy, r, soft):
    x = dx / r; y = -dy / r + 0.15                               # y up; nudge the centre
    f = (x * x + y * y - 1) ** 3 - x * x * y ** 3
    return _aa(f, 1.0 + soft * r)


def _hearts(C, A, L, u, tt, rng, pal, o, S, w, h):
    dur = o["dur"]; n = max(1, int(round(14 * o["density"])))
    ang = -math.pi / 2 + (rng.random(n) - 0.5) * 2.8; spd = (0.45 + 0.75 * rng.random(n)) * S
    r = S * (0.016 + 0.022 * rng.random(n)) * o["size"]; life = dur * (0.65 + 0.35 * rng.random(n))
    ph = rng.random(n) * 6.283; cv = rng.random(n); delay = rng.random(n) * 0.25
    if tt < 0 or tt >= dur: return
    cx, cy, k = o["cx"] * w, o["cy"] * h, 2.6
    for i in np.argsort(r):
        t2 = tt - delay[i]
        if t2 < 0 or t2 >= life[i]: continue
        trav = (1 - math.exp(-k * t2)) / k
        x = cx + math.cos(ang[i]) * spd[i] * trav + 0.02 * S * math.sin(5 * t2 + ph[i])
        y = cy + math.sin(ang[i]) * spd[i] * trav - 0.08 * S * t2
        grow = min(1.0, t2 / 0.18); grow = 1 + 0.25 * math.sin(math.pi * grow) if grow < 1 else 1.0
        rr = r[i] * min(1.0, t2 / 0.12 + 0.2) * grow
        fade = 1 - _ss(0.6, 1.0, np.float32(t2 / life[i]))
        wv = _win(x, y, rr * 1.4, w, h)
        if not wv: continue
        sl, dx, dy = wv; a = _heart_alpha(dx, dy, rr, 0.02) * 0.95 * float(fade) * o["intensity"]
        base = _ramp(pal, np.full(1, cv[i] * 0.5))[0]
        hl = _gauss(dx + rr * 0.35, dy + rr * 0.3, rr * 0.22)                # glossy highlight, upper left
        col = np.clip(base[None, None, :] * (0.85 + 0.15 * _ss(1.2, -0.6, dy / rr))[..., None] + hl[..., None] * 0.55, 0, 1)
        _over(C, A, sl, np.clip(a, 0, 1), col)
        _add(L, sl, _gauss(dx, dy, rr * 0.9) * 0.12 * float(fade), base)  # a little glow around it


_DRAW = {"bokeh": _bokeh, "light-leak": _light_leak, "flare-sweep": _flare, "sparkle-burst": _sparkle, "petals": _petals,
         "snow-soft": _snow, "fireflies": _fireflies, "gold-dust": _gold_dust, "heart-burst": _hearts}
_DITHER = {}


def _dither(h, w):
    k = (h, w)
    if k not in _DITHER:
        g = np.random.default_rng(12345); _DITHER.clear()
        _DITHER[k] = ((g.random((4, h, w)) - g.random((4, h, w))) * 0.5).astype(np.float32)   # triangular, +-0.5 level
    return _DITHER[k]


def _to_rgba(C, A, L, fill=(1.0, 1.0, 1.0), cover=True):
    """PURE. cover (premultiplied C, alpha A) under additive light L -> straight RGBA uint8. Clear pixels carry FILL as
    their colour (a tiny eps of it is mixed in), so a smooth upscale never pulls a dark fringe in from them."""
    h, w = A.shape; eps = 1e-3
    pa = np.maximum(np.maximum(L[0], L[1]), L[2]); np.clip(pa, 0, 1, out=pa)
    pre = np.minimum(L, 1.0)
    if cover:
        pre += C * (1 - pa)[None]; pa = pa + A * (1 - pa)
    pre += np.asarray(fill, np.float32)[:, None, None] * eps
    out = np.empty((4, h, w), np.float32)
    np.multiply(pre, (255.0 / (pa + eps))[None], out=out[:3])
    out[3] = pa * 255
    out += _dither(h, w); out += 0.5
    np.clip(out, 0, 255, out=out)
    return np.ascontiguousarray(out.astype(np.uint8).transpose(1, 2, 0))


def _upscale(px, W, H):
    """smooth resize of the half-size frame; cv2 when present (fast), PIL otherwise (same idea, slower)."""
    try:
        import cv2
        return cv2.resize(px, (W, H), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        return np.asarray(Image.fromarray(px, "RGBA").resize((W, H), Image.BILINEAR))


def render(name: str, t: float, W: int, H: int, seed: int = 1, palette=None, **opts) -> Image.Image:
    """PURE (cached dither aside). One frame of effect NAME at time t (seconds) as a transparent RGBA W x H image.
    Loops repeat exactly every opts['period']; one-shots (sparkle-burst, flare-sweep, heart-burst) are clear after 'dur'."""
    if name not in FX: raise GlowfxError(f"unknown glow effect {name!r} (one of: {', '.join(FX)})")
    if W < 1 or H < 1: raise GlowfxError(f"bad size {W}x{H}")
    spec = FX[name]
    o = {"density": 1.0, "size": 1.0, "intensity": 1.0, "cx": 0.5, "cy": 0.45, "quality": 0.5,
         "period": spec.get("period", 1.0), "dur": spec.get("dur", 1.0)}
    unknown = set(opts) - set(o)
    if unknown: raise GlowfxError(f"unknown option(s) {sorted(unknown)} for {name}")
    o.update({k: float(v) for k, v in opts.items()})
    q = min(1.0, max(0.1, o["quality"])); w, h = max(2, int(round(W * q))), max(2, int(round(H * q)))
    S = float(min(w, h))
    P = max(o["period"], 1e-3)
    u = (t % P) / P if spec["loop"] else 0.0
    C = np.zeros((3, h, w), np.float32); A = np.zeros((h, w), np.float32); L = np.zeros((3, h, w), np.float32)   # planar: fast broadcasts
    _DRAW[name](C, A, L, u, float(t), _rng(name, seed), _pal(palette, name), o, S, w, h)
    pal = _pal(palette, name)
    px = _to_rgba(C, A, L, pal.mean(0) if spec["kind"] == "cover" else pal[0], cover=spec["kind"] == "cover" or name == "heart-burst")
    if (w, h) != (W, H): px = _upscale(px, W, H)
    return Image.fromarray(px, "RGBA")


def place(base: Image.Image, layer: Image.Image, opacity: float = 1.0, mode: str = "over") -> Image.Image:
    """PURE. Lay an RGBA layer (same size; resized if not) on BASE. mode "over" = normal alpha blend; "screen" = the
    layer's light (rgb x alpha) screened on, never darkens. opacity 0 or a clear layer returns the base unchanged."""
    if mode not in ("over", "screen"): raise GlowfxError(f"bad mode {mode!r}")
    from PIL import ImageChops
    rgb = base.convert("RGB")
    if layer.size != base.size: layer = layer.resize(base.size, Image.BILINEAR)
    layer = layer.convert("RGBA"); al = layer.getchannel("A")
    if opacity < 1: al = al.point([int(round(v * max(0.0, float(opacity)))) for v in range(256)])
    if mode == "over":
        lay = layer.copy(); lay.putalpha(al)
        return Image.alpha_composite(rgb.convert("RGBA"), lay).convert("RGB")
    light = ImageChops.multiply(layer.convert("RGB"), Image.merge("RGB", (al, al, al)))   # rgb x alpha
    return ImageChops.screen(rgb, light)


def apply(base: Image.Image, name: str, t: float, seed: int = 1, palette=None, opacity: float = 1.0, **opts) -> Image.Image:
    """render + place in the effect's own mode (light -> screen, cover -> over)."""
    fr = render(name, t, base.width, base.height, seed, palette, **opts)
    return place(base, fr, opacity, "screen" if FX[name]["kind"] == "light" else "over")


def golden_cases():
    return {f"glowfx-{n}": render(n, 0.7, 36, 64, seed=2) for n in ("bokeh", "light-leak", "sparkle-burst", "petals", "gold-dust")}


def selftest() -> int:
    from sunfx import check as _check
    r = _check.Run(); W, H = 90, 160
    for n in FX:
        sp = FX[n]; t = 0.5 if not sp["loop"] else 1.3
        a = np.asarray(render(n, t, W, H))[..., 3]
        r.t(f"{n}: renders something at t={t}", a.max() > 20, f"max alpha {a.max()}")
        if sp["loop"]:
            P = sp["period"]
            f1, f2 = np.asarray(render(n, 2.25, W, H)), np.asarray(render(n, 2.25 + P, W, H))
            r.t(f"{n}: tiles seamlessly (t and t+period identical)", np.abs(f1.astype(int) - f2).max() <= 1)
            f3 = np.asarray(render(n, 2.25 + P / 3, W, H))
            r.t(f"{n}: it moves inside the period", np.abs(f1.astype(int) - f3).max() > 10)
        else:
            e = np.asarray(render(n, sp["dur"] + 0.01, W, H))[..., 3]
            r.t(f"{n}: one-shot is clear after its duration", e.max() == 0)
    p1 = np.asarray(render("bokeh", 1.0, W, H)).astype(int); p2 = np.asarray(render("bokeh", 1.0, W, H, palette=["#00ff00", "#00aa00"])).astype(int)
    m = p2[..., 3] > 30
    r.t("palette recolours (green palette -> green light)", m.any() and p2[m][:, 1].mean() > p2[m][:, 0].mean() + 60 and np.abs(p1 - p2).max() > 30)
    r.t("same seed = same frame; another seed = another frame",
        np.array_equal(np.asarray(render("petals", 3, W, H, seed=4)), np.asarray(render("petals", 3, W, H, seed=4)))
        and not np.array_equal(np.asarray(render("petals", 3, W, H, seed=4)), np.asarray(render("petals", 3, W, H, seed=5))))
    base = Image.fromarray((np.random.default_rng(0).random((H, W, 3)) * 255).astype(np.uint8))
    lay = render("light-leak", 1.0, W, H)
    r.known_positive("opacity 0 leaves the base unchanged (over + screen)",
                     place(base, lay, 0.0).tobytes() == base.tobytes() and place(base, lay, 0.0, "screen").tobytes() == base.tobytes())
    clear = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    r.known_positive("a clear layer leaves the base unchanged", place(base, clear).tobytes() == base.tobytes() and place(base, clear, 1, "screen").tobytes() == base.tobytes())
    r.t("a real layer changes the base", place(base, lay, 1.0, "screen").tobytes() != base.tobytes())
    sc = np.asarray(place(base, lay, 1.0, "screen")).astype(int)
    r.t("screen never darkens", (sc >= np.asarray(base).astype(int)).all())
    for bad in (lambda: render("nope", 0, W, H), lambda: render("bokeh", 0, W, H, speed=2), lambda: place(base, lay, 1, "add")):
        try: bad(); ok = False
        except GlowfxError: ok = True
        r.known_positive("a bad name / option / mode is refused", ok)
    return 0 if r.ok else 1


if __name__ == "__main__":
    _sys.exit(selftest())
