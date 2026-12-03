#!/usr/bin/env python3
"""fx_overlay - lay effects on a clip or a picture: smooth glow effects (glow/bokeh, glow/light-leak,
glow/flare-sweep, glow/sparkle-burst, glow/petals, glow/snow-soft, glow/fireflies, glow/gold-dust, glow/heart-burst)
and, optionally, the 246 pixel-art effects of patch-gg/pixelfx (MIT; clone it into vendor/pixelfx, needs node >= 18).
Sound is left untouched.

usage:
  python -m sunfx.fx_overlay --list [glow|weather|impacts|ui|...]
  python -m sunfx.fx_overlay IN.mp4 OUT.mp4 --add glow/light-leak,0,0.5,0.5,1,loop --add glow/sparkle-burst,2,0.5,0.6,1
  python -m sunfx.fx_overlay IN.jpg OUT.mp4 --dur 6 --add glow/petals,0,0.5,0.5,1,loop
     --add ID,START,CX,CY,SCALE[,loop|SECONDS]   CX/CY = centre or emitter (fractions); SCALE = size
     --palette "#hex,#hex" · --opacity 0.9 · --seed 3 · --fps 30
  python -m sunfx.fx_overlay --selftest
"""

from __future__ import annotations
import argparse, sys, tempfile
from pathlib import Path
from PIL import Image
import numpy as np

from sunfx import media, pixelfx, glowfx  # noqa: E402


def parse_add(spec: str) -> dict:
    """PURE. 'id,start,cx,cy,scale[,loop|seconds]' -> layer dict."""
    p = [x.strip() for x in spec.split(",")]
    if len(p) < 5:
        raise ValueError(f"--add needs ID,START,CX,CY,SCALE: {spec!r}")
    glow = p[0][5:] if p[0].startswith("glow/") else None
    L = {"id": p[0], "start": float(p[1]), "cx": float(p[2]), "cy": float(p[3]),
         "scale": float(p[4]) if glow else int(p[4]), "until": None, "loop": False}
    if glow: L["glow"] = glow
    if len(p) > 5:
        if p[5] == "loop": L["loop"] = True
        else: L["until"] = L["start"] + float(p[5]); L["loop"] = True
    return L


def frame_index(t: float, L: dict, n: int, fps: int):
    """PURE. Which effect frame shows at time t (None = not on screen). A once-effect plays once from its start; a looped
    one repeats until `until` (or the end)."""
    if t < L["start"] or (L["until"] is not None and t >= L["until"]): return None
    k = int(round((t - L["start"]) * fps))
    if L["loop"]: return k % n
    return k if k < n else None


def glow_time(t: float, L: dict, dur: float, native_loop: bool):
    """PURE. The effect-local time of a glow layer at time t (None = not on screen). A full-frame loop runs from its
    start to `until` (or the end); a one-shot plays once, or repeats every `dur` when the layer says loop."""
    if t < L["start"] or (L["until"] is not None and t >= L["until"]): return None
    tt = t - L["start"]
    if native_loop: return tt
    if L["loop"]: return tt % dur
    return tt if tt < dur else None


def compose(base: Image.Image, t: float, layers, fps: int, opacity=1.0) -> Image.Image:
    for L in layers:
        if L.get("glow"):
            inf = glowfx.info(L["glow"])
            tt = glow_time(t, L, inf.get("dur", 0.0), inf["loop"])
            if tt is not None:
                fr = glowfx.render(L["glow"], tt, base.width, base.height, L.get("seed") or 1, L.get("palette"),
                                   cx=L["cx"], cy=L["cy"], size=L["scale"])
                base = glowfx.place(base, fr, opacity, "screen" if inf["kind"] == "light" else "over")
            continue
        k = frame_index(t, L, len(L["frames"]), fps)
        if k is not None:
            base = pixelfx.place(base, L["frames"][k], L["cx"], L["cy"], L["scale"], opacity)
    return base


def main(a) -> int:
    layers = [parse_add(s) for s in a.add]
    if not layers: print("nothing to add (--add)"); return 2
    pal = [c.strip() for c in a.palette.split(",")] if a.palette else None
    for L in layers:
        if L.get("glow"):
            glowfx.info(L["glow"]); L["palette"], L["seed"] = pal, a.seed; continue   # unknown name -> GlowfxError
        L["frames"], native_loop = pixelfx.frames(L["id"], pal, a.seed, a.fps)
        if L["loop"] and not native_loop: print(f"  note: {L['id']} is a once-effect; looping it repeats the whole play")
    fps = a.fps
    still = Path(a.inp).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    if still:
        img = Image.open(a.inp).convert("RGB"); W, H = img.size; n = int(round(a.dur * fps)); src = (img for _ in range(n))
    else:
        from sunfx import hit_stop
        src, W, H, n = hit_stop.read_frames(a.inp, fps)
    tmpv = Path(tempfile.mkdtemp()) / "v.mp4"
    w = media.FrameWriter(tmpv, W - W % 2, H - H % 2, fps)
    for i, fr in enumerate(src):
        im = compose(fr, i / fps, layers, fps, a.opacity)
        w.write(im.crop((0, 0, W - W % 2, H - H % 2)))
    if w.close(): print("encode failed"); return 1
    if not still and media.has_audio(a.inp):
        media.ff("-i", tmpv, "-i", a.inp, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", a.out)
    else:
        media.ff("-i", tmpv, "-c", "copy", "-movflags", "+faststart", a.out)
    print(f"{a.out}  {len(layers)} effect(s): " + ", ".join(f"{L['id']}@{L['start']}s" for L in layers))
    return 0


def selftest() -> int:
    ok = []
    L = parse_add("weather/snow,1,0.5,0.3,8,loop")
    ok.append(("parses a looped layer", L["id"] == "weather/snow" and L["loop"] and L["until"] is None and L["scale"] == 8))
    L2 = parse_add("impacts/hit-spark,2,0.5,0.5,4")
    ok.append(("once-effect: before start nothing, plays, then gone", frame_index(1.9, L2, 10, 30) is None and
               frame_index(2.0, L2, 10, 30) == 0 and frame_index(2.2, L2, 10, 30) == 6 and frame_index(2.4, L2, 10, 30) is None))
    ok.append(("loop wraps", frame_index(1 + 11 / 30, L, 10, 30) == 1))
    L3 = parse_add("ui/level-up,0,0.5,0.5,2,1.5")
    ok.append(("timed loop stops at its end", frame_index(1.4, L3, 10, 30) is not None and frame_index(1.5, L3, 10, 30) is None))
    try: parse_add("x,1"); bad = False
    except ValueError: bad = True
    ok.append(("KNOWN NEGATIVE: a short spec is refused", bad))
    base = Image.new("RGB", (40, 40), "black"); dot = Image.new("RGBA", (1, 1), (255, 0, 0, 255))
    out = compose(base, 0.0, [{"frames": [dot], "cx": .5, "cy": .5, "scale": 2, "start": 0, "until": None, "loop": True}], 30)
    ok.append(("composes the frame onto the picture", out.getpixel((20, 20)) == (255, 0, 0)))
    G = parse_add("glow/sparkle-burst,1,0.4,0.6,1.5")
    ok.append(("glow id: float scale, emitter kept", G.get("glow") == "sparkle-burst" and G["scale"] == 1.5 and G["cx"] == 0.4))
    ok.append(("glow one-shot: before start none, plays, then gone", glow_time(0.9, G, 1.8, False) is None and
               glow_time(1.5, G, 1.8, False) == 0.5 and glow_time(2.85, G, 1.8, False) is None))
    GL = parse_add("glow/bokeh,0.5,0,0,1"); GT = parse_add("glow/petals,0,0,0,1,2")
    ok.append(("glow loop runs to the end; a timed one stops", glow_time(50, GL, 0, True) == 49.5 and glow_time(2.0, GT, 0, True) is None))
    ok.append(("glow one-shot with ,loop repeats", glow_time(1 + 1.8 + 0.25, parse_add("glow/sparkle-burst,1,0.5,0.5,1,loop"), 1.8, False) is not None))
    gb = Image.new("RGB", (36, 64), (40, 30, 60))
    lay = {**GL, "start": 0.0}
    ok.append(("glow layer composes (bokeh brightens the picture)", int(np.asarray(compose(gb, 1.0, [lay], 30)).sum()) > int(np.asarray(gb).sum())))
    ok.append(("KNOWN NEGATIVE: glow at opacity 0 leaves the picture unchanged", compose(gb, 1.0, [lay], 30, 0.0).tobytes() == gb.tobytes()))
    try: compose(gb, 1.0, [parse_add("glow/nope,0,0,0,1")], 30); badg = False
    except glowfx.GlowfxError: badg = True
    ok.append(("KNOWN NEGATIVE: an unknown glow id is refused", badg))
    for n, v in ok: print(f"  {'ok  ' if v else 'FAIL'} {n}")
    print("SELFTEST", "PASS" if all(v for _, v in ok) else "FAIL")
    return 0 if all(v for _, v in ok) else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(selftest())
    if "--list" in sys.argv:
        cat = sys.argv[sys.argv.index("--list") + 1] if len(sys.argv) > sys.argv.index("--list") + 1 else ""
        if cat in ("", "glow"):
            for n in glowfx.names():
                i = glowfx.info(n); print(f"{'glow/' + n:32} {'loop' if i['loop'] else 'once'} {i.get('period', i.get('dur')):>4}s  {i['kind']:5}  {i['about'][:80]}")
            if cat == "glow": sys.exit(0)
        for r in pixelfx.effects(cat): print(f"{r['id']:32} {'loop' if r['loop'] else 'once'} {r['dur']:>4}s {r['w']}x{r['h']}  {r['about'][:90]}")
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--palette", default=""); ap.add_argument("--opacity", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dur", type=float, default=6.0)
    sys.exit(main(ap.parse_args()))
