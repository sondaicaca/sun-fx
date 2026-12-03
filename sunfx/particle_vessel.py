#!/usr/bin/env python3
"""particle_vessel - thousands of small glowing dots living INSIDE a shape (any sketch, a built-in, or a turning
3D volume) for satisfying 9:16 clips: they pour in, jitter, kick on the beat, sort into colour bands, flow from one
shape into another, and spin in 3D. numpy + Pillow + scipy + opencv + ffmpeg.

usage:
  python -m sunfx.particle_vessel -o OUT.mp4 [--shape glass|heart|star|circle|teacup|lantern|tree|gift|vase|bottle|sphere | --sketch IMG]
      [--outline edge|ink|none] [--3d [revolve|extrude]] [--tilt 14] [--turns 1] [--depth .18]
      [--story "fill:4,jitter:2,beat:8"] [--seconds 12] [--loop]
      [--n 2500] [--palette pastel|candy|gold|ice|neon|"#hex,#hex"] [--size 1] [--speed 1] [--glow .08]
      [--music PATH --music-start S | none] [--still F.png --at S]
  acts: fill (pour, first) · jitter · beat (needs --music; librosa) · sort (colour bands) · morph:S:SHAPE · spin (3D)
  --loop: the last frame lands back on the first (a morph story must return to its first shape)
  python -m sunfx.particle_vessel --list | --selftest
"""

from __future__ import annotations
import argparse, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import cv2
from scipy.interpolate import PchipInterpolator

from sunfx import color, media, motion  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W0, H0 = 1080, 1920
SS = 3                     # supersample for the 2D line art


class InputError(ValueError):
    """a bad input the user can fix (blank sketch, unknown palette ...) - exit 2 with the message."""


# ---------------------------------------------------------------- palettes
PALETTES = {
    "pastel": ["#f79cc9", "#8fecc4", "#f7e27e", "#bba2f7", "#86c6fa", "#ffb38a"],   # the reference's mid pastels
    "candy": ["#ff7eb6", "#7afcff", "#feff9c", "#b28dff", "#ff9e7a"],
    "gold": ["#fff6dc", "#ffe9a8", "#ffd27a", "#ffb85c", "#fff0c4"],
    "ice": ["#ffffff", "#dff6ff", "#a8e1ff", "#b8c8ff", "#c9fff4"],
    "neon": ["#ff3df2", "#3dffe1", "#fff23d", "#7a5cff", "#ff8a3d"],
    "tet": ["#ff4b3e", "#ffd25a", "#ff8a5c", "#fff1b0", "#ff6f91"],
    "noel": ["#ff4d4d", "#4dd68c", "#ffffff", "#ffd25a", "#9fe6ff"],
}


def palette(spec) -> np.ndarray:
    """PURE. A palette name / hex list -> (C, 3) float colours 0..1. Unknown names are refused (InputError)."""
    s = (spec or "pastel").strip()
    if "," in s or s.startswith("#"):
        try: cols = [color.rgb(c) for c in s.split(",") if c.strip()]
        except ValueError: raise InputError(f"palette '{spec}': not a list of hex colours like '#ffb3d9,#a8f5d4'")
    elif s in PALETTES: cols = [color.rgb(c) for c in PALETTES[s]]
    elif s in color.MOODS:
        deep, mid, glow = (np.array(color.rgb(c), float) for c in color.MOODS[s]["bg"])
        cols = [tuple(mid), tuple(glow), tuple(glow * .5 + 127.5), tuple(mid * .4 + glow * .6)]
    elif s in color.COMBOS:
        cols = [color.rgb(c) for c in color.COMBOS[s] if sum(color.rgb(c)) > 120]   # black dots vanish on black
    else:
        raise InputError(f"unknown palette '{spec}': use one of {', '.join(PALETTES)}, a sunfx.color MOODS / COMBOS "
                         f"name ({', '.join(list(color.MOODS) + list(color.COMBOS))}) or a hex list '#..,#..'")
    if not cols: raise InputError(f"palette '{spec}' has no colour bright enough to show on the ground")
    return np.array(cols, np.float32) / 255.0


# ---------------------------------------------------------------- built-in shapes (unit coords, y down)
E = 0.16                   # ellipse squash of a rim seen from slightly above (the reference's look)
PROFILES = {               # (y, r) half-profile, r max = 1; open = draw a rim ellipse on top; foot = base ellipse
    "glass":   dict(pts=[(0, .62), (.1, .80), (.25, .95), (.42, 1.0), (.6, .93), (.75, .75), (.87, .45), (.95, .08),
                         (.98, .05), (1.32, .05), (1.38, .2), (1.44, .85)], open=True, foot=True, tall=2.2),
    "vase":    dict(pts=[(0, .46), (.05, .38), (.18, .30), (.32, .48), (.55, .86), (.72, 1.0), (.9, .80), (1.08, .52),
                         (1.16, .50)], open=True, foot=True, tall=1.7),
    "lantern": dict(pts=[(0, .16), (.06, .16), (.1, .55), (.25, .9), (.45, 1.0), (.65, .9), (.8, .55), (.84, .16),
                         (.9, .16)], open=False, foot=True, hang=True, tall=1.6, ribs=.34),
    "bottle":  dict(pts=[(0, .2), (.05, .17), (.3, .17), (.45, .5), (.55, .6), (1.3, .6), (1.36, .58)], open=True, foot=True, tall=2.0),
    "teacup":  dict(pts=[(0, 1.0), (.18, .96), (.4, .84), (.58, .64), (.68, .44), (.72, .36), (.76, .8), (.8, 1.25)],
                    open=True, foot=True, handle=True),
    "sphere":  dict(pts=[(1 - math.cos(a), math.sin(a)) for a in np.linspace(0.02, math.pi - .02, 40)], open=False, foot=False),
}
POLYS = ("heart", "star", "circle", "tree", "gift")
SHAPES = tuple(PROFILES) + POLYS


def profile_fn(name):
    pts = np.array(PROFILES[name]["pts"], float)
    pts[:, 1] /= pts[:, 1].max(); pts[:, 0] *= PROFILES[name].get("tall", 1.0)
    f = PchipInterpolator(pts[:, 0], pts[:, 1])
    return f, float(pts[0, 0]), float(pts[-1, 0])


def ellipse_pts(cx, cy, rx, ry, n=200):
    a = np.linspace(0, 2 * math.pi, n)
    return np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)]


def unit_shape(name):
    """(fills: [polygon (k,2)], strokes: [polyline (k,2)]) in unit coords for a built-in."""
    if name in PROFILES:
        P = PROFILES[name]; f, y0, y1 = profile_fn(name)
        ys = np.linspace(y0, y1, 300); rs = f(ys)
        sil = np.r_[np.c_[rs, ys], np.c_[-rs[::-1], ys[::-1]]]
        fills, strokes = [sil], []
        if P.get("open"):
            fills.append(ellipse_pts(0, y0, rs[0], rs[0] * E)); strokes.append(ellipse_pts(0, y0, rs[0], rs[0] * E))
        if P.get("foot"):
            fills.append(ellipse_pts(0, y1, rs[-1], rs[-1] * E)); strokes.append(ellipse_pts(0, y1, rs[-1], rs[-1] * E))
        if P.get("hang"):                                  # lantern: hook line + tassel threads
            strokes.append(np.array([(0, y0 - .28), (0, y0)]))
            for dx in (-.06, 0, .06): strokes.append(np.array([(0, y1), (dx * 2, y1 + .32)]))
            strokes.append(ellipse_pts(0, y0 - .3, .05, .05, 40))
        if P.get("handle"):                                # teacup: a ring on the right side
            a = np.linspace(-1.2, 1.2, 80); strokes.append(np.c_[.9 + .32 * np.cos(a), .3 + .22 * np.sin(a)])
            a = np.linspace(-1.1, 1.1, 80); strokes.append(np.c_[.9 + .20 * np.cos(a), .3 + .12 * np.sin(a)])
        return fills, strokes
    if name == "heart":
        t = np.linspace(0, 2 * math.pi, 400)
        x = 16 * np.sin(t) ** 3; y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        return [np.c_[x, y] / 16.0], []
    if name == "star":
        a = -math.pi / 2 + np.arange(10) * math.pi / 5; r = np.where(np.arange(10) % 2 == 0, 1.0, .45)
        return [np.c_[r * np.cos(a), r * np.sin(a)]], []
    if name == "circle":
        return [ellipse_pts(0, 0, 1, 1, 400)], []
    if name == "tree":
        tiers = [np.array([(0, 0), (.45, .45), (-.45, .45)]), np.array([(0, .25), (.7, .8), (-.7, .8)]),
                 np.array([(0, .55), (1.0, 1.2), (-1.0, 1.2)]), np.array([(.12, 1.2), (.12, 1.45), (-.12, 1.45), (-.12, 1.2)])]
        a = -math.pi / 2 + np.arange(10) * math.pi / 5; r = np.where(np.arange(10) % 2 == 0, .14, .06)
        return tiers, [np.r_[np.c_[r * np.cos(a), r * np.sin(a) - .06], [[0, -.2]]]]
    if name == "gift":
        box = np.array([(-.85, .4), (.85, .4), (.85, 1.5), (-.85, 1.5)]); lid = np.array([(-1, .15), (1, .15), (1, .42), (-1, .42)])
        bowl = ellipse_pts(-.28, 0, .3, .16, 120); bowr = ellipse_pts(.28, 0, .3, .16, 120)
        return [box, lid, bowl, bowr], [np.array([(0, .15), (0, 1.5)]), np.array([(-.85, .9), (.85, .9)])]
    raise InputError(f"unknown shape '{name}': use one of {', '.join(SHAPES)} or --sketch IMG")


# ---------------------------------------------------------------- 2D shape = mask + outline on the canvas
class Shape2D:
    """mask (H,W bool), line (H,W float 0..1), centroid, bbox; inside / snap / sample on canvas pixels."""
    def __init__(self, mask, line, name):
        self.mask, self.line, self.name = mask, line.astype(np.float32), name
        H, W = mask.shape
        ys, xs = np.nonzero(mask)
        if len(xs) < 50: raise InputError(f"{name}: the shape has no inside (fewer than 50 pixels)")
        self.ys, self.xs = ys, xs
        self.c = np.array([xs.mean(), ys.mean()], np.float32)
        ly = np.nonzero(line.max(1) > .02)[0] if line.any() else ys
        self.rows = (int(min(ys.min(), ly.min())), int(max(ys.max(), ly.max())) + 1)
        lx = np.nonzero(line.max(0) > .02)[0] if line.any() else xs
        self.cols = (int(min(xs.min(), lx.min())), int(max(xs.max(), lx.max())) + 1)
        self.bbox = (xs.min(), ys.min(), xs.max(), ys.max())
        _, ind = ndimage.distance_transform_edt(~mask, return_indices=True)
        self.near = ind.astype(np.int32)                         # nearest inside pixel for any pixel

    def inside(self, P):
        H, W = self.mask.shape
        xi = np.rint(P[:, 0]).astype(np.int64); yi = np.rint(P[:, 1]).astype(np.int64)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out = np.zeros(len(P), bool); out[ok] = self.mask[yi[ok], xi[ok]]
        return out

    def snap(self, P):
        """PURE. Points outside -> the nearest inside pixel (points inside unchanged)."""
        H, W = self.mask.shape
        bad = ~self.inside(P)
        if bad.any():
            xi = np.clip(np.rint(P[bad, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(P[bad, 1]).astype(int), 0, H - 1)
            P = P.copy(); P[bad, 0] = self.near[1, yi, xi]; P[bad, 1] = self.near[0, yi, xi]
        return P

    def sample(self, n, rng):
        k = rng.integers(0, len(self.xs), n)
        return np.c_[self.xs[k] + rng.uniform(-.45, .45, n), self.ys[k] + rng.uniform(-.45, .45, n)].astype(np.float32)

    def band_sample(self, n, band, bands, rng):
        """n points inside, in horizontal band `band` of `bands` equal-area bands (top = 0)."""
        order = np.argsort(self.ys, kind="stable")
        lo, hi = len(order) * band // bands, len(order) * (band + 1) // bands
        k = order[rng.integers(lo, max(lo + 1, hi), n)]
        return np.c_[self.xs[k] + rng.uniform(-.45, .45, n), self.ys[k] + rng.uniform(-.45, .45, n)].astype(np.float32)


def _fit(ext, W, H, box=(.80, .70), cy=.48):
    """unit extents (x0,y0,x1,y1) -> (scale px/unit, offset) so the shape fits the box, centred at (W/2, cy*H)."""
    x0, y0, x1, y1 = ext
    s = min(box[0] * W / (x1 - x0), box[1] * H / (y1 - y0))
    return s, np.array([W / 2 - s * (x0 + x1) / 2, cy * H - s * (y0 + y1) / 2])


def _finish(mask3, strokes3, W, H, origin, lw, outline, name):
    """3x local mask + stroke image -> Shape2D on the full canvas (outline anti-aliased by 3x3 averaging)."""
    h3, w3 = mask3.shape; h3 -= h3 % SS; w3 -= w3 % SS
    mask3, strokes3 = mask3[:h3, :w3], strokes3[:h3, :w3]
    edge3 = mask3 & ~ndimage.binary_erosion(mask3, iterations=max(1, int(round(lw * SS))), border_value=0)
    lines3 = (edge3 | strokes3) if outline == "edge" else (strokes3 if outline == "ink" else np.zeros_like(mask3))
    m1 = mask3.reshape(h3 // SS, SS, w3 // SS, SS).mean((1, 3)) > .5
    l1 = lines3.reshape(h3 // SS, SS, w3 // SS, SS).mean((1, 3)).astype(np.float32)
    mask = np.zeros((H, W), bool); line = np.zeros((H, W), np.float32)
    ox, oy = int(origin[0]), int(origin[1])
    ys0, xs0 = max(0, -oy), max(0, -ox)
    ye, xe = min(m1.shape[0], H - oy), min(m1.shape[1], W - ox)
    mask[oy + ys0:oy + ye, ox + xs0:ox + xe] = m1[ys0:ye, xs0:xe]
    line[oy + ys0:oy + ye, ox + xs0:ox + xe] = l1[ys0:ye, xs0:xe]
    return Shape2D(mask, np.clip(line * 1.15, 0, 1), name)


def builtin_2d(name, W=W0, H=H0, lw=2.2, outline="edge", box=(.80, .70), cy=.48):
    fills, strokes = unit_shape(name)
    allp = np.vstack(fills + strokes)
    ext = (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max())
    s, off = _fit(ext, W, H, box, cy)
    pad = int(lw * 4 + 4)
    origin = np.floor(off + s * np.array(ext[:2])) - pad
    size = (int(s * (ext[2] - ext[0])) + 2 * pad + 2, int(s * (ext[3] - ext[1])) + 2 * pad + 2)
    to3 = lambda P: [tuple(q) for q in ((off + s * P - origin) * SS)]
    mi = Image.new("L", (size[0] * SS, size[1] * SS), 0); md = ImageDraw.Draw(mi)
    for P in fills: md.polygon(to3(P), fill=255)
    si = Image.new("L", mi.size, 0); sd = ImageDraw.Draw(si)
    for P in strokes: sd.line(to3(P), fill=255, width=max(1, int(round(lw * SS))), joint="curve")
    if outline == "ink": outline = "edge"                       # built-ins have no ink: their lines are the edge
    return _finish(np.array(mi) > 127, np.array(si) > 127, W, H, origin, lw, outline, name)


def sketch_mask(img: Image.Image):
    """PURE. A line drawing / silhouette -> (filled bool mask, ink bool mask) at the image's size.
    Refuses a blank picture (InputError)."""
    a = np.asarray(img.convert("L"), np.float32)
    if a.max() - a.min() < 24: raise InputError("sketch is blank: no line or shape found (the picture is one flat tone)")
    border = np.r_[a[0], a[-1], a[:, 0], a[:, -1]]
    light_ground = np.median(border) > 127
    hist, edges = np.histogram(a, 256, (0, 256))                  # Otsu threshold
    p = hist / hist.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    top = np.flatnonzero(sb >= np.nanmax(sb) * .999)            # a two-tone picture has a flat plateau: take its middle
    thr = (top[0] + top[-1]) / 2 + .5
    ink = a < thr if light_ground else a > thr
    if ink.sum() < 0.0005 * a.size: raise InputError("sketch is blank: almost no ink found (draw darker lines or a filled shape)")
    r = max(1, int(round(min(a.shape) * 0.008)))                  # close small gaps in the line
    st = ndimage.generate_binary_structure(2, 1)
    closed = ndimage.binary_closing(ink, st, iterations=r, border_value=0)
    filled = ndimage.binary_fill_holes(closed)
    lab, n = ndimage.label(filled)
    if n == 0: raise InputError("sketch is blank: no closed region found")
    sizes = ndimage.sum(filled, lab, range(1, n + 1))
    keep = lab == (int(np.argmax(sizes)) + 1)
    if keep.sum() < 0.002 * a.size: raise InputError("sketch has no closed shape big enough to fill (close the outline)")
    return keep, ink & ndimage.binary_dilation(keep, iterations=2)


def sketch_2d(path, W=W0, H=H0, lw=2.2, outline="edge", box=(.80, .70), cy=.48):
    try: img = Image.open(path)
    except Exception as e: raise InputError(f"sketch {path}: cannot open ({e})")
    fill, ink = sketch_mask(img)
    ys, xs = np.nonzero(fill)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    s, off = _fit((x0, y0, x1, y1), W, H, box, cy)
    pad = int(lw * 4 + 4)
    origin = np.floor(off + s * np.array([x0, y0])) - pad
    w3, h3 = int(round((x1 - x0) * s * SS)), int(round((y1 - y0) * s * SS))
    def up(m, blur):
        im = Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((w3, h3), Image.BILINEAR)
        f = ndimage.gaussian_filter(np.asarray(im, np.float32) / 255, blur)
        out = np.zeros((h3 + 2 * pad * SS, w3 + 2 * pad * SS), bool); out[pad * SS:pad * SS + h3, pad * SS:pad * SS + w3] = f > .5
        return out
    mask3 = up(fill, 1.5 * SS / 3 + .8)
    ink3 = up(ink, .6) if outline == "ink" else np.zeros_like(mask3)
    return _finish(mask3, ink3, W, H, origin, lw, outline, Path(path).stem)


def make_2d(spec, W=W0, H=H0, outline="edge"):
    """a built-in name or a sketch path -> Shape2D."""
    if spec in SHAPES: return builtin_2d(spec, W, H, outline=outline)
    if Path(spec).exists(): return sketch_2d(spec, W, H, outline=outline)
    raise InputError(f"unknown shape '{spec}': use one of {', '.join(SHAPES)} or a sketch picture path")


# ---------------------------------------------------------------- 3D volumes (units: max radius 1, y down, centred)
class Volume:
    """revolve: profile r(y); extrude: a Shape2D mask with thickness. inside / snap / sample / wire points."""
    def __init__(self, kind, name, ys=None, rs=None, shape2d=None, depth=.18, flags=None):
        self.kind, self.name, self.flags = kind, name, flags or {}
        if kind == "revolve":
            self.ys, self.rs = ys.astype(np.float64), rs.astype(np.float64)
            self.y0, self.y1 = float(ys[0]), float(ys[-1])
        else:
            m = shape2d.mask; self.s2 = shape2d
            ys_, xs_ = np.nonzero(m)
            self.cpx = np.array([(xs_.min() + xs_.max()) / 2, (ys_.min() + ys_.max()) / 2])
            self.R = max(xs_.max() - xs_.min(), 1) / 2
            self.t = depth * max((ys_.max() - ys_.min()) / 2 / self.R, 1.0)
            self.y0, self.y1 = (ys_.min() - self.cpx[1]) / self.R, (ys_.max() - self.cpx[1]) / self.R

    def r_at(self, y): return np.interp(y, self.ys, self.rs, left=0, right=0)

    def inside(self, P):
        if self.kind == "revolve":
            y = P[:, 1]
            return (y >= self.y0) & (y <= self.y1) & (P[:, 0] ** 2 + P[:, 2] ** 2 <= self.r_at(y) ** 2)
        px = np.c_[self.cpx[0] + P[:, 0] * self.R, self.cpx[1] + P[:, 1] * self.R]
        return self.s2.inside(px) & (np.abs(P[:, 2]) <= self.t)

    def snap(self, P):
        P = P.copy()
        if self.kind == "revolve":
            P[:, 1] = np.clip(P[:, 1], self.y0, self.y1)
            rl = self.r_at(P[:, 1]) * .98; rho = np.hypot(P[:, 0], P[:, 2]) + 1e-9
            k = np.where(rho > rl, rl / rho, 1.0); P[:, 0] *= k; P[:, 2] *= k
            return P
        px = self.s2.snap(np.c_[self.cpx[0] + P[:, 0] * self.R, self.cpx[1] + P[:, 1] * self.R])
        P[:, 0] = (px[:, 0] - self.cpx[0]) / self.R; P[:, 1] = (px[:, 1] - self.cpx[1]) / self.R
        P[:, 2] = np.clip(P[:, 2], -self.t, self.t)
        return P

    def sample(self, n, rng):
        if self.kind == "extrude":
            q = self.s2.sample(n, rng)
            return np.c_[(q[:, 0] - self.cpx[0]) / self.R, (q[:, 1] - self.cpx[1]) / self.R,
                         rng.uniform(-self.t, self.t, n)].astype(np.float32)
        out = []
        while sum(len(o) for o in out) < n:
            m = n * 3
            P = np.c_[rng.uniform(-1, 1, m), rng.uniform(self.y0, self.y1, m), rng.uniform(-1, 1, m)]
            out.append(P[self.inside(P)])
        return np.vstack(out)[:n].astype(np.float32)

    def band_sample(self, n, band, bands, rng):
        P = self.sample(n * bands * 2 + 200, rng)
        order = np.argsort(P[:, 1]); lo, hi = len(P) * band // bands, len(P) * (band + 1) // bands
        return P[order[lo:hi]][rng.integers(0, hi - lo, n)]

    @property
    def c(self): return np.zeros(3, np.float32)

    def wire(self, px=450.0):
        """object-space line points (k,3) + base brightness (k,) - rims and faint meridians / front+back contours."""
        pts, br = [], []
        if self.kind == "revolve":
            def ring(y, r, b, n=None):
                n = n or max(60, int(2 * math.pi * r * px * 1.4)); a = np.linspace(0, 2 * math.pi, n, endpoint=False)
                pts.append(np.c_[r * np.cos(a), np.full(n, y), r * np.sin(a)]); br.append(np.full(n, b))
            if self.flags.get("open", True) and self.rs[0] > .05: ring(self.y0, self.rs[0], .95)
            if self.flags.get("foot", True) and self.rs[-1] > .05: ring(self.y1, self.rs[-1], .95)
            for k in range(10):                                   # faint meridians: they show the turn
                a = 2 * math.pi * k / 10; ys = np.linspace(self.y0, self.y1, int((self.y1 - self.y0) * px * 1.2)); r = self.r_at(ys)
                pts.append(np.c_[r * math.cos(a), ys, r * math.sin(a)]); br.append(np.full(len(ys), self.flags.get("ribs", .12)))
            if self.flags.get("hang"):                            # lantern: hook line above, tassel threads below
                def seg(p0, p1, b):
                    n = int(np.linalg.norm(np.subtract(p1, p0)) * px * 1.3) + 2
                    pts.append(np.linspace(p0, p1, n)); br.append(np.full(n, b))
                span = self.y1 - self.y0
                seg((0, self.y0 - .22 * span, 0), (0, self.y0, 0), .8)
                for dx, dz in ((-.08, 0), (.08, 0), (0, -.08), (0, .08), (0, 0)): seg((0, self.y1, 0), (dx, self.y1 + .3 * span, dz), .6)
        else:
            edge = self.s2.mask & ~ndimage.binary_erosion(self.s2.mask)
            ey, ex = np.nonzero(edge)
            for z, b in ((self.t, .9), (-self.t, .9)):
                pts.append(np.c_[(ex - self.cpx[0]) / self.R, (ey - self.cpx[1]) / self.R, np.full(len(ex), z)]); br.append(np.full(len(ex), b))
        return np.vstack(pts).astype(np.float32), np.concatenate(br).astype(np.float32)


def make_3d(spec, kind=None, depth=.18, W=W0, H=H0):
    """a built-in / sketch -> Volume. kind None = revolve for profile built-ins, extrude for the rest."""
    if spec in PROFILES and kind in (None, "revolve"):
        f, y0, y1 = profile_fn(spec); ys = np.linspace(y0, y1, 400); rs = np.clip(f(ys), 0, None)
        return Volume("revolve", spec, ys - (y0 + y1) / 2, rs, flags=PROFILES[spec])
    s2 = make_2d(spec, W, H)
    if kind == "revolve":                                         # symmetric sketch: its width per row is the profile
        rows = np.nonzero(s2.mask.any(1))[0]
        hw = np.array([np.ptp(np.nonzero(s2.mask[r])[0]) / 2 + .5 for r in rows])
        R = hw.max(); ys = (rows - rows.mean()) / R
        return Volume("revolve", s2.name, ys, ndimage.uniform_filter1d(hw / R, 5), flags={"open": False, "foot": False})
    return Volume("extrude", s2.name, shape2d=s2, depth=depth)


# ---------------------------------------------------------------- motion
def simulate(shape, homes, n_frames, rng, sigma, damp=.86, tether=.018, gravity=0.0, burn=45):
    """tethered random walk with wall bounce: a step that would leave the shape is refused and the velocity flips.
    Returns (n_frames, N, d) float32. Every stored point is inside (it starts inside and never takes an outside step)."""
    P = homes.astype(np.float64).copy(); V = np.zeros_like(P)
    out = np.empty((n_frames,) + P.shape, np.float32)
    for f in range(-burn, n_frames):
        V = V * damp + rng.normal(0, sigma, P.shape) + tether * (homes - P)
        if gravity: V[:, 1] += gravity
        Q = P + V; ok = shape.inside(Q)
        P = np.where(ok[:, None], Q, P); V = np.where(ok[:, None], V, -V * .7)
        if f >= 0: out[f] = P
    return out


def looped(shape, homes, F, rng, sigma, **kw):
    """(F+1) frames whose last == first: two walks cross-faded, the second one's time shifted by the loop length."""
    sim = simulate(shape, homes, 2 * F + 1, rng, sigma, **kw)
    w = motion.ease(np.arange(F + 1) / F)[:, None, None] if hasattr(motion.ease(.5), "__len__") else \
        np.array([motion.ease(i / F) for i in range(F + 1)], np.float32)[:, None, None]
    tr = (1 - w) * sim[F:2 * F + 1] + w * sim[0:F + 1]       # frame F: w=1 -> sim[F] = frame 0's (1-0)*sim[F]
    tr = np.stack([shape.snap(t) for t in tr]).astype(np.float32)
    tr[-1] = tr[0]
    return tr


def match(A, B):
    """PURE. A permutation p so B[p[i]] is the 'same place' in B as A[i] is in A: both sorted into rows by y, each row
    by x (rank by rank). Keeps neighbours together, so the flow reads as one shape becoming another."""
    n = len(A); rows = max(1, int(round(math.sqrt(n * .6))))
    def order(P):
        P = (P - P.mean(0)) / (P.std(0) + 1e-9)
        oy = np.argsort(P[:, 1], kind="stable"); out = []
        for r in np.array_split(oy, rows): out.append(r[np.argsort(P[r, 0], kind="stable")])
        return np.concatenate(out)
    oa, ob = order(A[:, :2]), order(B[:, :2])
    p = np.empty(n, int); p[oa] = ob
    return p


def smooth(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def parse_story(text, seconds, is3d):
    acts, t = [], 0.0
    for part in [p.strip() for p in (text or "").split(",") if p.strip()]:
        bits = part.split(":")
        kind = bits[0].lower()
        if kind not in ("fill", "jitter", "beat", "sort", "morph", "spin"):
            raise InputError(f"story act '{kind}' unknown: use fill, jitter, beat, sort, morph, spin")
        try: d = float(bits[1])
        except (IndexError, ValueError): raise InputError(f"story act '{part}': give seconds, e.g. {kind}:4")
        arg = ":".join(bits[2:]) or None
        if kind == "morph" and not arg: raise InputError("morph needs a target: morph:3:heart or morph:3:sketch.png")
        if kind == "morph" and is3d: raise InputError("morph is 2D only (a 3D volume spins instead)")
        if kind == "spin" and not is3d: raise InputError("spin needs --3d")
        if kind == "fill" and acts: raise InputError("fill must be the first act (the vessel starts empty)")
        acts.append(dict(kind=kind, a=t, b=t + d, arg=arg)); t += d
    if not acts: acts = [dict(kind="spin" if is3d else "jitter", a=0.0, b=float(seconds), arg=None)]
    return acts


# ---------------------------------------------------------------- render (soft-dot splat)
def kernel_bank(radii, size, phases=4, halo=.20):
    half = size // 2; g = np.arange(size) - half
    K = np.zeros((len(radii), phases, phases, size, size), np.float32)
    for b, R in enumerate(radii):
        for py in range(phases):
            for px in range(phases):
                r = np.hypot(g[None, :] - px / phases, g[:, None] - py / phases)
                K[b, py, px] = (1 / (1 + np.exp((r - R) / .42)) + halo * np.exp(-(r / (1.9 * R)) ** 2))                     * np.clip(half + .5 - r, 0, 1)                    # taper to 0 at the window: no square edge
    return K


DOT_R = (2.0, 2.45, 2.9, 3.35, 3.9)


class Splat:
    """accumulate soft dots into a (rows, W, 3) float band: per kernel offset one fancy-index add, done in groups of
    unique base pixels so two dots on the same pixel both count."""
    def __init__(self, W, size_scale=1.0):
        self.W = W
        self.dots = kernel_bank([r * size_scale for r in DOT_R], 9 if size_scale <= 1.1 else 13)
        self.lines = kernel_bank([.7], 3, halo=.10)

    def add(self, acc, r0, c0, xs, ys, cols, amp, bank, b=None):
        """acc = the (rows, cols, 3) region whose top-left canvas pixel is (c0, r0)."""
        P = bank.shape[1]; S = bank.shape[-1]; half = S // 2
        rows, W = acc.shape[0], acc.shape[1]
        ix = np.floor(xs).astype(np.int64); iy = np.floor(ys).astype(np.int64)
        keep = (ix - c0 >= half) & (ix - c0 < W - half) & (iy - r0 >= half) & (iy - r0 < rows - half) & (amp > 1e-3)
        if not keep.any(): return
        ix, iy, xs, ys, cols, amp = ix[keep], iy[keep], xs[keep], ys[keep], cols[keep], amp[keep]
        b = np.zeros(len(ix), int) if b is None else b[keep]
        phx = np.minimum(((xs - ix) * P).astype(int), P - 1); phy = np.minimum(((ys - iy) * P).astype(int), P - 1)
        Kw = bank[b, phy, phx].reshape(len(ix), -1)                      # (n, S*S)
        base = (iy - r0 - half) * W + (ix - c0 - half)
        off = (np.arange(S)[:, None] * W + np.arange(S)[None, :]).ravel()
        flat = acc.reshape(-1, 3)
        ca = cols * amp[:, None]                                         # (n, 3)
        todo = np.arange(len(base))
        while len(todo):
            _, first = np.unique(base[todo], return_index=True)
            grp = todo[first]; todo = np.setdiff1d(todo, grp, assume_unique=True)
            bg, kg, cg = base[grp], Kw[grp], ca[grp]
            for j, o in enumerate(off):
                flat[bg + o] += kg[:, j:j + 1] * cg


# ---------------------------------------------------------------- the engine
class Vessel:
    def __init__(self, a):
        self.a = a; self.W, self.H = a.W, a.H; self.fps = a.fps
        self.rng = np.random.default_rng(a.seed)
        self.is3d = a.three_d is not None
        self.acts = parse_story(a.story, a.seconds, self.is3d)
        self.L = self.acts[-1]["b"]; self.F = int(round(self.L * self.fps))
        self.pal = palette(a.palette)
        self.bg = np.array(color.rgb(a.bg), np.float32) / 255; self.linec = np.array(color.rgb(a.line), np.float32) / 255
        N = self.N = a.n
        self.col_i = self.rng.integers(0, len(self.pal), N)
        self.cols = self.pal[self.col_i]
        self.b0 = self.rng.uniform(.75, 1.0, N).astype(np.float32)
        self.size_b = self.rng.choice(len(DOT_R), N, p=[.12, .3, .3, .18, .1])
        self.tw_k = self.rng.integers(1, 4, N); self.tw_ph = self.rng.uniform(0, 2 * math.pi, N)
        self.splat = Splat(self.W, a.size)
        # shapes along the timeline
        src = a.sketch or a.shape
        if self.is3d:
            self.shapes = [make_3d(src, None if a.three_d == "auto" else a.three_d, a.depth, self.W, self.H)]
            self.unit_px = self._fit3d()
        else:
            self.shapes = [make_2d(src, self.W, self.H, a.outline)]
            for act in self.acts:
                if act["kind"] == "morph":
                    self.shapes.append(make_2d(act["arg"] if act["arg"] in SHAPES or Path(act["arg"]).exists() else
                                               act["arg"], self.W, self.H, a.outline))
            self.unit_px = 1.0
        if a.loop and len(self.shapes) > 1 and self.shapes[-1].name != self.shapes[0].name:
            raise InputError("--loop with a morph: the story must morph back to the first shape (e.g. ...,morph:3:glass)")
        sigma = .55 * a.speed / self.unit_px; tether = .018 / max(a.wander, .05) ** 2
        self.trajs, self.homes = [], []
        for s in self.shapes:
            h = s.sample(N, self.rng); self.homes.append(h)
            kw = dict(tether=tether, gravity=a.gravity / self.unit_px)
            tr = looped(s, h, self.F, self.rng, sigma, **kw) if a.loop else simulate(s, h, self.F + 1, self.rng, sigma, **kw)
            self.trajs.append(tr)
        # morph segments: which shape + which index map per time
        self.idx = [np.arange(N)]
        k = 0
        for act in self.acts:
            if act["kind"] == "morph":
                fa, fb = self._f(act["a"]), self._f(act["b"])
                pA = self.trajs[k][fa, self.idx[k]]; pB = self.trajs[k + 1][fb]
                self.idx.append(match(pA, pB)); k += 1
                act["k"] = k
                act["stagger"] = smooth((pA[:, 1] - pA[:, 1].min()) / (np.ptp(pA[:, 1]) + 1e-9)) * .45
                act["swirl"] = self.rng.uniform(-1, 1, N) * 90
        # sort targets per shape
        self.sort_t = {}
        for act in self.acts:
            if act["kind"] == "sort":
                k = self._seg_at(act["a"])
                s = self.shapes[k]; T = np.zeros_like(self.homes[k])
                for c in range(len(self.pal)):
                    who = np.nonzero(self.col_i[self.idx[k]] == c)[0] if False else np.nonzero(self.col_i == c)[0]
                    if len(who) == 0: continue
                    T[who] = s.band_sample(len(who), c, len(self.pal), self.rng)
                    hx = self.homes[k][self.idx[k][who]]                  # keep left-right order: less crossing
                    order_p = who[np.argsort(hx[:, 0])]; order_t = np.argsort(T[who][:, 0])
                    T[order_p] = T[who][order_t]
                act["T"] = T
        # fill: landing order (bottom first)
        for act in self.acts:
            if act["kind"] == "fill":
                fl = self._f(act["a"]) + 1
                land_y = self.trajs[0][min(fl, self.F), :, 1]
                rank = np.argsort(np.argsort(-land_y)) / N
                act["t_land"] = act["a"] - .45 + (act["b"] - act["a"] + .25) * rank   # pre-roll: frame 0 already pours + self.rng.uniform(0, .04, N)
                act["wob"] = self.rng.normal(0, 1, (N, 3)).astype(np.float32)
        # beats
        self.beats, self.strong = [], []
        if any(x["kind"] == "beat" for x in self.acts):
            self.beats, self.strong = self._beats()
        self.yaw_of = self._yaw_table()

    # -- helpers
    def _f(self, t): return int(round(t * self.fps))

    def _seg_at(self, t):
        k = 0
        for act in self.acts:
            if act["kind"] == "morph" and t >= act["b"]: k = act["k"]
        return k

    def _fit3d(self):
        v = self.shapes[0]; th = math.radians(self.a.tilt)
        h = (v.y1 - v.y0) * math.cos(th) + 2 * math.sin(th)
        s = min(.80 * self.W / 2, .70 * self.H / h) / 1.12
        self.cxy = np.array([self.W / 2, .48 * self.H]); self.S = s; self.D = 5.0
        return s

    def _beats(self):
        a = self.a
        if a.music_path:
            from sunfx import beats as beat_template
            bt, tempo = beat_template.beat_times(str(a.music_path), a.music_start, self.L)
            try:
                import librosa
                y, sr = librosa.load(str(a.music_path), sr=22050, mono=True, offset=a.music_start, duration=self.L)
                env = librosa.onset.onset_strength(y=y, sr=sr); tt = librosa.times_like(env, sr=sr)
                st = np.interp(bt, tt, env)
            except Exception:
                st = np.ones(len(bt))
        else:
            print("  note: no music - beats on a steady 120 bpm grid")
            bt = list(np.arange(.25, self.L, .5)); st = np.ones(len(bt))
        bt = np.array(bt); st = np.array(st)
        inside = np.zeros(len(bt), bool)
        for act in self.acts:
            if act["kind"] == "beat": inside |= (bt >= act["a"]) & (bt < act["b"])
        bt, st = bt[inside], st[inside]
        strong = [float(bt[int(np.argmax(st))])] if len(bt) else []
        return [float(x) for x in bt], strong

    def _yaw_table(self):
        if not self.is3d: return None
        spin = [x for x in self.acts if x["kind"] == "spin"] or [dict(a=0.0, b=self.L)]
        total = sum(x["b"] - x["a"] for x in spin)
        f = np.arange(self.F + 1) / self.fps
        done = np.zeros_like(f)
        for x in spin: done += np.clip(f - x["a"], 0, x["b"] - x["a"])
        return 2 * math.pi * self.a.turns * done / max(total, 1e-9)

    # -- state at frame f: (positions (N,d), alpha (N,), brightness gain (N,), free mask)
    def state(self, f):
        t = f / self.fps; acts = self.acts
        k = self._seg_at(t)
        fsrc = f
        if self.strong:
            fsrc = int(round(motion.hitstop_src(t, self.strong, .1, "sync") * self.fps))
        fsrc = min(max(fsrc, 0), self.F)
        P = self.trajs[k][fsrc, self.idx[k]].copy()
        alpha = np.ones(self.N, np.float32); free = np.ones(self.N, bool)
        gain = 1.0
        for act in acts:
            if not (act["a"] <= t < act["b"] or (act["kind"] == "fill" and t < act["b"])): continue
            kind = act["kind"]
            if kind == "morph":
                kk = act["k"]; fa, fb = self._f(act["a"]), self._f(act["b"])
                u = (f - fa) / max(fb - fa, 1)
                e = smooth((u * 1.45 - act["stagger"]) / 1.0)
                A = self.trajs[kk - 1][fsrc, self.idx[kk - 1]]; B = self.trajs[kk][fsrc, self.idx[kk]]
                d = B - A; n = np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-6
                perp = np.c_[-d[:, 1], d[:, 0]] / n
                P = A + (B - A) * e[:, None] + perp * (np.sin(math.pi * e) * act["swirl"])[:, None]
                if (e >= 1).any(): P[e >= 1] = B[e >= 1]
                free[:] = False          # A and B points are already inside their own shapes; the rest are in flight
            elif kind == "fill":
                tl = act["t_land"]; fall = .55
                s = self.shapes[k]
                top = (s.rows[0] if not self.is3d else None)
                u = (t - (tl - fall)) / fall
                alpha = np.where(u >= 0, 1.0, 0.0).astype(np.float32)
                falling = (u >= 0) & (u < 1)
                free &= ~falling & (u >= 1)
                if falling.any():
                    target = self.trajs[k][np.minimum((tl[falling] * self.fps).astype(int), self.F), np.nonzero(falling)[0]]
                    uf = u[falling][:, None]
                    if self.is3d:
                        spout = np.array([0, self.shapes[0].y0 - .7, 0], np.float32)
                        wob = act["wob"][falling] * .02
                    else:
                        spout = np.array([s.c[0], top - .16 * self.H], np.float32)
                        wob = act["wob"][falling][:, :2] * 3.0
                    Pf = np.empty_like(target)
                    side = smooth((uf - .8) / .2)                       # straight down the middle, then out sideways
                    Pf[:] = spout + wob + (target - spout - wob) * side
                    Pf[:, 1:2] = spout[1] + (target[:, 1:2] - spout[1]) * np.minimum(uf / .8, 1) ** 2
                    P[falling] = Pf
            elif kind == "sort":
                u = (t - act["a"]) / (act["b"] - act["a"])
                w = smooth(u / .4) * (1 - smooth((u - .6) / .4))
                T = act["T"] + (P - self.homes[k][self.idx[k]])
                P = P + (T - P) * w
            elif kind == "beat":
                env = 0.0
                for b in self.beats:
                    if b <= t < b + .6: x = (t - b) / .07; env += x * math.exp(1 - x)
                c = self.shapes[k].c
                d = P - c; d[:, 1] *= .6
                n = np.linalg.norm(d, axis=1)[:, None] + 1e-6
                kick = (14.0 / self.unit_px) * env
                P = P + d / n * kick * (.6 + .4 * self.b0[:, None])
                gain = 1.0 + .45 * min(env, 1.5)
                if self.strong and motion.impact_flash(t, self.strong, self.fps): gain = 2.2
        if free.any():
            P[free] = self.shapes[k].snap(P[free])
        return P, alpha, gain, k

    # -- draw one frame -> HxWx3 uint8 (only the region with dots / lines is recomputed)
    def frame(self, f):
        t = f / self.fps
        P, alpha, gain, k = self.state(f)
        tw = .86 + .14 * np.sin(2 * math.pi * self.tw_k * t / self.L + self.tw_ph)
        amp = self.b0 * tw * alpha * gain
        W, H = self.W, self.H
        if not self.is3d:
            vis = alpha > 0
            xs, ys = P[:, 0], P[:, 1]
            lines = self._line_at(t)
            r0, r1, c0, c1 = H, 0, W, 0
            if vis.any():
                r0, r1 = int(ys[vis].min()) - 8, int(ys[vis].max()) + 9; c0, c1 = int(xs[vis].min()) - 8, int(xs[vis].max()) + 9
            for s_, _w in lines:
                r0, r1 = min(r0, s_.rows[0] - 2), max(r1, s_.rows[1] + 2); c0, c1 = min(c0, s_.cols[0] - 2), max(c1, s_.cols[1] + 2)
            r0, c0, r1, c1 = max(0, r0), max(0, c0), min(H, r1), min(W, c1)
            acc = self._buf(r1 - r0, c1 - c0)
            lg = 1.0 + (gain - 1) * .5
            lines = [(s_, w_) for s_, w_ in lines if w_ > 1e-3]
            if not lines: acc.fill(0)
            for j, (s_, wgt) in enumerate(lines):                  # the line layer is cached as RGB per shape
                if not hasattr(s_, "rgb"):
                    s_.rgb = s_.line[:, :, None] * self.linec
                    if self.a.glow > 0:                              # a soft lit interior (frame 0 reads as lit)
                        g = ndimage.gaussian_filter(s_.mask.astype(np.float32), 40) * s_.mask
                        s_.rgb += (g / max(g.max(), 1e-6))[:, :, None] * (self.pal.mean(0) * self.a.glow)
                reg = s_.rgb[r0:r1, c0:c1]
                if j == 0: np.multiply(reg, wgt * lg, out=acc)
                else: acc += reg * (wgt * lg)
            self.splat.add(acc, r0, c0, xs, ys, self.cols, amp, self.splat.dots, self.size_b)
        else:
            acc, r0, r1, c0, c1 = self._draw3d(P, amp, f, gain)
        if not hasattr(self, "_out"):
            self._bg8 = (self.bg * 255 + .5).astype(np.uint8)
            self._out = np.empty((H, W, 3), np.uint8); self._out[:] = self._bg8; self._prev = (0, 0, 0, 0)
        pr = self._prev; self._out[pr[0]:pr[1], pr[2]:pr[3]] = self._bg8
        if self.bg.any(): acc += self.bg
        self._out[r0:r1, c0:c1] = cv2.convertScaleAbs(acc, alpha=255.0)     # x255, round, saturate in one pass
        self._prev = (r0, r1, c0, c1)
        return self._out

    def _buf(self, R, C):
        """a reusable contiguous (R, C, 3) float32 work area (no fresh page faults every frame)."""
        R, C = max(R, 1), max(C, 1)
        if not hasattr(self, "_flat") or self._flat.size < R * C * 3: self._flat = np.empty(R * C * 3, np.float32)
        return self._flat[:R * C * 3].reshape(R, C, 3)

    def _line_at(self, t):
        """[(shape, weight)] - the line(s) to draw; two during a morph (cross-fade)."""
        if self.a.outline == "none": return []
        for act in self.acts:
            if act["kind"] == "morph" and act["a"] <= t < act["b"]:
                u = (t - act["a"]) / (act["b"] - act["a"])
                return [(self.shapes[act["k"] - 1], float(1 - smooth(u / .45))), (self.shapes[act["k"]], float(smooth((u - .55) / .45)))]
        return [(self.shapes[self._seg_at(t)], 1.0)]

    def _silhouette(self):
        """revolve: the outline seen from the camera (the same at every yaw) as a cached RGB layer + its bbox.
        Per height, the leftmost and rightmost projected point of that ring; resampled to ~0.6 px steps."""
        v = self.shapes[0]
        if v.kind != "revolve": return None, (self.H, 0, self.W, 0)
        ys = np.linspace(v.y0, v.y1, int((v.y1 - v.y0) * self.S * 1.5)); a = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        rs = v.r_at(ys)
        P = np.c_[(rs[:, None] * np.cos(a)).ravel(), np.repeat(ys, len(a)), (rs[:, None] * np.sin(a)).ravel()]
        X, Y, _, _ = self.project(P, 0.0); X = X.reshape(len(ys), -1); Y = Y.reshape(len(ys), -1)
        L = np.argmin(X, 1); R = np.argmax(X, 1); i = np.arange(len(ys))
        layer = np.zeros((self.H, self.W, 3), np.float32)
        for xs_, ys_ in ((X[i, L], Y[i, L]), (X[i, R], Y[i, R])):
            d = np.r_[0, np.cumsum(np.hypot(np.diff(xs_), np.diff(ys_)))]
            u = np.arange(0, d[-1], .6)
            px, py = np.interp(u, d, xs_), np.interp(u, d, ys_)
            self.splat.add(layer, 0, 0, px, py, np.tile(self.linec, (len(px), 1)), np.full(len(px), .5, np.float32), self.splat.lines)
        if self.a.glow > 0:                                  # a soft light inside the volume (a lit lantern / glass)
            m = Image.new("L", (self.W, self.H), 0)
            ImageDraw.Draw(m).polygon([tuple(q) for q in np.r_[np.c_[X[i, L], Y[i, L]], np.c_[X[i, R], Y[i, R]][::-1]]], fill=255)
            m = np.asarray(m, np.float32) / 255; g = ndimage.gaussian_filter(m, 40) * m
            layer += (g / max(g.max(), 1e-6))[:, :, None] * (self.pal.mean(0) * self.a.glow * 1.4)
        nz = np.nonzero(layer.max(2) > .01)
        return layer, (int(nz[0].min()), int(nz[0].max()) + 1, int(nz[1].min()), int(nz[1].max()) + 1)

    def project(self, P, yaw):
        th = math.radians(self.a.tilt); cy, sy = math.cos(yaw), math.sin(yaw)
        x = P[:, 0] * cy + P[:, 2] * sy; z = -P[:, 0] * sy + P[:, 2] * cy
        y2 = P[:, 1] * math.cos(th) - z * math.sin(th); z2 = P[:, 1] * math.sin(th) + z * math.cos(th)
        p = self.D / (self.D + z2)
        return self.cxy[0] + self.S * x * p, self.cxy[1] + self.S * y2 * p, z2, p

    def _draw3d(self, P, amp, f, gain):
        yaw = float(self.yaw_of[min(f, self.F)])
        X, Y, Z, p = self.project(P, yaw)
        front = np.clip(.5 - Z / 2.2, 0, 1)                           # 1 = nearest
        if not hasattr(self, "_wire"): self._wire = self.shapes[0].wire(self.S); self._sil = self._silhouette()
        wp, wb = self._wire
        WX, WY, WZ, _ = self.project(wp, yaw)
        wf = np.clip(.5 - WZ / 2.2, 0, 1)
        sl, (sr0, sr1, sc0, sc1) = self._sil
        r0 = int(max(0, min(Y.min(), WY.min(), sr0) - 10)); r1 = int(min(self.H, max(Y.max(), WY.max(), sr1) + 10))
        c0 = int(max(0, min(X.min(), WX.min(), sc0) - 10)); c1 = int(min(self.W, max(X.max(), WX.max(), sc1) + 10))
        accb = self._buf(r1 - r0, c1 - c0); accb.fill(0); accf = np.zeros_like(accb)
        b = np.clip(np.rint(self.size_b + (front - .5) * 3 + (p - 1) * 6), 0, len(DOT_R) - 1).astype(int)
        a2 = amp * (.42 + .58 * front)
        cols = self.cols * (.75 + .25 * front[:, None]) + (1 - front[:, None]) * .06   # far dots: a little hazier
        back = Z > 0
        self.splat.add(accb, r0, c0, X[back], Y[back], cols[back], a2[back], self.splat.dots, b[back])
        self.splat.add(accf, r0, c0, X[~back], Y[~back], cols[~back], a2[~back], self.splat.dots, b[~back])
        cover = cv2.cvtColor(accf, cv2.COLOR_RGB2GRAY)                  # near dots hide what is behind them
        np.minimum(cover * 1.2, 1.0, out=cover); cover *= -.55; cover += 1
        accb *= cover[:, :, None]; accb += accf; acc = accb
        lw = wb * (.35 + .65 * wf) * (1.0 + (gain - 1) * .5)
        if sl is not None: acc += sl[r0:r1, c0:c1] * (1.0 + (gain - 1) * .5)
        self.splat.add(acc, r0, c0, WX, WY, np.tile(self.linec, (len(WX), 1)), lw, self.splat.lines)
        return acc, r0, r1, c0, c1


# ---------------------------------------------------------------- run
def resolve_music(a):
    a.music_path = None
    m = (a.music or "none").strip()
    if m == "none":
        return "silent (no --music)"
    if m.startswith("auto"):
        if not (Path(__file__).parent / "bed_rotate.py").is_file():   # 2026-12-03: optional, so the tool also runs on its own
            raise InputError("--music auto needs a bed library (bed_rotate.py); pass --music PATH or none")
        import bed_rotate
        group = m.split(":", 1)[1] if ":" in m else None
        need = (parse_story(a.story, a.seconds, a.three_d is not None)[-1]["b"])
        bed = bed_rotate.pick(bed_rotate.load_beds(), bed_rotate.load_usage(), need, group)
        if not bed: raise InputError(f"no bed of >= {need:.0f} s in group {group or 'any'} (bed_rotate pool)")
        a.music_path = bed_rotate.BEDS / bed["clip"]; a.music_start = 0.0
        return f"bed {bed['clip']} ({bed['group']}, {bed['bpm']} bpm)"
    if not Path(m).exists(): raise InputError(f"music {m}: not found")
    a.music_path = Path(m)
    return f"music {m} from {a.music_start:.1f} s"


def render(a) -> int:
    note = resolve_music(a)
    v = Vessel(a)
    if a.still:
        f = min(v.F, int(round(a.at * a.fps)))
        Image.fromarray(v.frame(f).copy()).save(a.still); print(f"{a.still}  frame {f}"); return 0
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    vid = tmp / "v.mp4"
    w = media.FrameWriter(vid, v.W, v.H, a.fps, crf=18, preset="veryfast")
    n = v.F if a.loop else v.F + 1                                      # a loop drops the repeat of frame 0
    tr = 0.0
    for f in range(n):
        t0 = time.perf_counter(); fr = v.frame(f); tr += time.perf_counter() - t0
        w.write(fr.tobytes())
    if w.close(): print("encode failed"); return 1
    ms = tr / n * 1000
    stage = tmp / "a.mp4"
    if v.a.music_path:
        L = n / a.fps
        media.ff("-i", vid, "-ss", f"{a.music_start:.3f}", "-t", f"{L:.3f}", "-i", v.a.music_path, "-map", "0:v", "-map", "1:a",
                 "-c:v", "copy", "-af", media.audio_filter(L, .3, 1.2), "-c:a", "aac", "-b:a", "192k", "-shortest", stage)
    else:
        media.ff("-i", vid, "-c", "copy", stage)
    labeller = Path(__file__).parent / "ai_clip_label.py"
    if a.raw or not labeller.is_file():                                # no labeller next to it = plain output
        if not a.raw: a.raw = True; print("  note: no ai_clip_label.py here - writing without a label")
        media.ff("-i", stage, "-c", "copy", "-movflags", "+faststart", out)
    else:
        r = subprocess.run([sys.executable, str(Path(__file__).parent / "ai_clip_label.py"), str(stage), str(out), "--lang", a.lang],
                           capture_output=True, text=True)
        if r.returncode: print("label failed:", r.stdout[-400:], r.stderr[-400:]); return 1
    print(f"{out}  {n} frames {n / a.fps:.1f} s  {v.N} dots  render {ms:.1f} ms/frame  {note}"
          f"{'  (label: ai_clip_label)' if not a.raw else '  (raw: no label)'}")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", "--out"); ap.add_argument("--shape", default="glass"); ap.add_argument("--sketch")
    ap.add_argument("--outline", default="edge", choices=["edge", "ink", "none"])
    ap.add_argument("--3d", dest="three_d", nargs="?", const="auto", choices=["auto", "revolve", "extrude"])
    ap.add_argument("--depth", type=float, default=.18); ap.add_argument("--tilt", type=float, default=14.0)
    ap.add_argument("--turns", type=float, default=1.0)
    ap.add_argument("--story"); ap.add_argument("--seconds", type=float, default=12.0); ap.add_argument("--loop", action="store_true")
    ap.add_argument("--n", type=int, default=2500); ap.add_argument("--palette", default="pastel")
    ap.add_argument("--size", type=float, default=1.0); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--wander", type=float, default=1.0); ap.add_argument("--gravity", type=float, default=0.0)
    ap.add_argument("--glow", type=float, default=.08)
    ap.add_argument("--bg", default="#000000"); ap.add_argument("--line", default="#f4f1ea")
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--music", default="none"); ap.add_argument("--music-start", type=float, default=0.0)
    ap.add_argument("--raw", action="store_true"); ap.add_argument("--lang", default="en")
    ap.add_argument("--still"); ap.add_argument("--at", type=float, default=0.0)
    ap.add_argument("--W", type=int, default=W0); ap.add_argument("--H", type=int, default=H0)
    return ap


# ---------------------------------------------------------------- selftest
def selftest() -> int:
    from sunfx import check
    r = check.Run(); rng = np.random.default_rng(1)
    W, H = 360, 640
    # sketch path: a dark ring drawn on white -> a filled disc + an outline
    im = Image.new("L", (300, 300), 255); ImageDraw.Draw(im).ellipse((50, 60, 250, 240), outline=0, width=5)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ring.png"; im.save(p)
        s = sketch_2d(p, W, H)
        r.t("sketch -> filled interior (not just the line)", s.mask.sum() > .5 * math.pi * (.4 * W) ** 2 * .5, f"{s.mask.sum()} px")
        r.t("sketch -> an outline on its edge", s.line.sum() > 100 and s.line[s.mask & ~ndimage.binary_erosion(s.mask, iterations=3)].mean() > .3)
        inv = Image.eval(im, lambda v: 255 - v); inv.save(Path(td) / "inv.png")
        s2 = sketch_2d(Path(td) / "inv.png", W, H)
        r.t("light-on-dark sketch reads the same", abs(int(s2.mask.sum()) - int(s.mask.sum())) < .03 * s.mask.sum())
        Image.new("L", (200, 200), 255).save(Path(td) / "blank.png")
        try: sketch_2d(Path(td) / "blank.png", W, H); refused = False
        except InputError as e: refused = "blank" in str(e)
        r.t("KNOWN NEGATIVE: a blank sketch is refused with a clear message", refused)
    try: palette("no-such-palette"); refused = False
    except InputError as e: refused = "unknown palette" in str(e)
    r.t("KNOWN NEGATIVE: an unknown palette name is refused", refused)
    r.t("palettes: built-in, MOODS, hex list", palette("pastel").shape[1] == 3 and len(palette("pink")) == 4 and len(palette("#ff0000,#00ff00")) == 2)
    g = builtin_2d("glass", W, H)
    h0 = g.sample(800, rng)
    tr = simulate(g, h0, 300, rng, 1.2, tether=0.0)
    r.t("2D: no dot leaves the glass in 300 free steps", all(g.inside(tr[i]).all() for i in range(0, 300, 7)) and g.inside(tr[-1]).all())
    r.t("2D: the dots do move", float(np.abs(tr[-1] - tr[0]).mean()) > 2)
    for name in SHAPES: builtin_2d(name, W, H)
    r.t("every built-in shape builds", True)
    v = make_3d("vase")
    hv = v.sample(600, rng); tv = simulate(v, hv, 300, rng, .01, tether=0.0)
    r.t("3D: points stay inside the vase volume", v.inside(tv[-1].astype(np.float64)).all() and v.inside(tv[150].astype(np.float64)).all())
    ve = make_3d("heart", "extrude", W=W, H=H)
    r.t("3D extrude: samples inside", ve.inside(ve.sample(300, rng).astype(np.float64)).all())
    base = dict(W=W, H=H, n=600, fps=30, seed=3, palette="pastel", size=.5, speed=1.0, wander=1.0, gravity=0.0, bg="#000",
                line="#fff", glow=.08, outline="edge", sketch=None, shape="glass", three_d=None, depth=.18, tilt=14, turns=1,
                seconds=2.0, music="none", music_start=0.0, music_path=None)
    def mk(**kw):
        ns = argparse.Namespace(**{**base, **kw}); return Vessel(ns)
    for story in ("jitter:2", "jitter:1,sort:2"):
        vv = mk(story=story, loop=True)
        a0, _, _, _ = vv.state(0); a1, _, _, _ = vv.state(vv.F)
        r.t(f"--loop: last frame == first ({story})", np.allclose(a0, a1, atol=1e-3), f"max {np.abs(a0 - a1).max():.4f}")
    vn = mk(story="jitter:2", loop=False); b0, _, _, _ = vn.state(0); b1, _, _, _ = vn.state(vn.F)
    r.known_positive("without --loop the ends differ (the loop test can fail)", not np.allclose(b0, b1, atol=1e-3))
    vm = mk(story="jitter:.5,morph:2:heart,jitter:.5", loop=False)
    pm, _, _, _ = vm.state(vm._f(2.5) - 1)
    frac = vm.shapes[1].inside(pm).mean()
    r.t("morph glass -> heart ends with >= 95% of dots inside the heart", frac >= .95, f"{frac:.3f}")
    vb = mk(story="jitter:.5,morph:2:heart,jitter:.5,morph:2:glass,jitter:.5", loop=True)
    late = vb.state(vb._f(4.9))[0]; gl = vb.shapes[2]; top = gl.rows[0] + .2 * (gl.rows[1] - gl.rows[0])
    fin = (late[:, 1] < top).mean()          # 2026-12-03 bug: arrived dots were snapped back into the heart -> 0.0 here
    r.t("late in the morph back, arrived dots fill the glass top (not held to the heart)", fin >= .1, f"{fin:.3f}")
    try: mk(story="jitter:1,morph:1:heart", loop=True); refused = False
    except InputError: refused = True
    r.t("KNOWN NEGATIVE: --loop with a one-way morph is refused", refused)
    v3 = mk(story="spin:2", three_d="auto", shape="lantern", loop=True)
    p0 = v3.state(0)[0]; p1 = v3.state(v3.F)[0]
    r.t("3D spin loop: positions + yaw close", np.allclose(p0, p1, atol=1e-4) and abs(v3.yaw_of[-1] - 2 * math.pi) < 1e-6)
    fr = mk(story="jitter:1", loop=False).frame(0)
    r.t("a frame renders: lit dots + line on black", fr.shape == (H, W, 3) and (fr.max(2) > 60).mean() > .01)
    vf = mk(story="fill:2,jitter:1", loop=False)
    a_start = vf.state(0)[1].mean(); a_end = vf.state(vf._f(2.0))[1].mean()
    r.t("fill: a stream already falling at frame 0, full when the pour ends", 0 < a_start < .6 and a_end > .99, f"{a_start:.2f} -> {a_end:.2f}")
    return r.done("particle_vessel")


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(selftest())
    if "--list" in sys.argv:
        print("shapes :", ", ".join(SHAPES), "(3D revolve:", ", ".join(PROFILES), "; others extrude)")
        print("palettes:", ", ".join(PALETTES), "+ MOODS", ", ".join(color.MOODS), "+ COMBOS", ", ".join(color.COMBOS))
        print("acts   : fill, jitter, beat, sort, morph:S:TARGET, spin"); sys.exit(0)
    args = build_parser().parse_args()
    if not args.out and not args.still: print("give -o OUT.mp4 (or --still F.png)"); sys.exit(2)
    try: sys.exit(render(args))
    except InputError as e: print(f"refused: {e}"); sys.exit(2)
