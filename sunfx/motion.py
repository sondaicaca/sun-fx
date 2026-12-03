r"""sunfx.motion - where a moving layer is at time t: easing, drift, scale, bob, sway, fade-in, scattered copies.

job: the state of one layer (centre, width, angle, opacity) at time t, from a few numbers
provides: ease(t) · layer_state(L, t, dur, k=0) -> {x, y, w, a, op} · spring(t, overshoot=0.18, wobbles=1.5) -> 0..1 with one overshoot · hitstop_src(t, hits, hold=0.1, mode="sync") -> source time · impact_flash(t, hits, fps=30, frames=1) -> bool
use: from sunfx import motion; st = motion.layer_state({"x": .5, "y": .3, "w": .4, "drift": [.1, 0]}, t, 12)
needs: -
"""
from __future__ import annotations
import math, random


def ease(t):  # PURE. smooth 0..1
    t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)


def layer_state(L: dict, t: float, dur: float, k: int = 0) -> dict:
    """PURE. Where one layer (copy k) is at time t: centre x/y (fractions), width fraction, angle, opacity."""
    rnd = random.Random(L.get("seed", 1) * 1000 + k)
    sx, sy = L.get("spread", [0, 0])
    ox = (rnd.random() - 0.5) * sx if L.get("copies", 1) > 1 else 0.0
    oy = (rnd.random() - 0.5) * sy if L.get("copies", 1) > 1 else 0.0
    ph = rnd.random() * 6.28
    p = t / dur if dur else 0
    dx, dy = L.get("drift", [0, 0]); s0, s1 = L.get("scale", [1, 1])
    ba, bp = L.get("bob", [0, 1]); sa, sp = L.get("sway", [0, 1])
    sizek = 1.0 if L.get("copies", 1) <= 1 else 0.7 + 0.6 * rnd.random()
    op = L.get("opacity", 1.0)
    fi = L.get("fade_in")
    if fi: op *= ease((t - fi[0]) / max(fi[1], 1e-6))
    return {"x": L["x"] + ox + dx * p, "y": L["y"] + oy + dy * p + ba * math.sin(2 * math.pi * t / bp + ph),
            "w": L["w"] * sizek * (s0 + (s1 - s0) * ease(p)), "a": sa * math.sin(2 * math.pi * t / sp + ph), "op": op}


def spring(t, overshoot=0.18, wobbles=1.5):  # PURE. 0..1 that passes 1, comes back and settles (squash/overshoot feel)
    t = min(max(t, 0.0), 1.0)
    if t >= 1.0: return 1.0
    k = -math.log(max(overshoot, 1e-6)) / math.pi          # damping so the first peak is 1 + overshoot
    w = math.pi * (wobbles + 0.5)
    return 1.0 - math.exp(-k * w * t) * math.cos(w * t) * (1.0 - t)


def hitstop_src(t, hits, hold=0.1, mode="sync"):
    """PURE. Which SOURCE time to show at output time t when the picture freezes for `hold` s on every hit.
    mode "sync": the output keeps the source length (the frozen span is skipped after it), so music stays on the beat.
    mode "extend": the output is longer by hold per hit; source time pauses then resumes where it stopped."""
    hs = sorted(h for h in hits if h >= 0)
    if mode == "sync":
        for h in hs:
            if h <= t < h + hold: return h
        return t
    shift = 0.0
    for h in hs:
        if t < h + shift: break
        if t < h + shift + hold: return h
        shift += hold
    return t - shift


def impact_flash(t, hits, fps=30, frames=1):
    """PURE. True on the first `frames` frames of each hit: the frame to invert (or flash white) so the hit lands."""
    return any(h - 1e-6 <= t < h + frames / fps - 1e-6 for h in hits)


def golden_cases():
    L = {"x": .5, "y": .4, "w": .3, "drift": [.1, -.02], "scale": [1, 1.05], "bob": [.01, 4], "sway": [2, 6], "fade_in": [0, 1],
         "copies": 3, "spread": [.4, .2], "seed": 7}
    return {"motion-states": [[round(v, 9) for v in layer_state(L, t, 10, k).values()] for t in (0, 2.5, 5, 10) for k in range(3)]}


def selftest() -> int:
    L = {"x": 0.5, "y": 0.5, "w": 0.2, "drift": [0.1, 0], "fade_in": [0, 1], "copies": 3, "spread": [0.4, 0.4]}
    s0, s1 = layer_state(L, 0, 10, 0), layer_state(L, 10, 10, 0)
    ok = [ease(0) == 0 and ease(1) == 1 and ease(.5) == .5, abs((s1["x"] - s0["x"]) - 0.1) < 1e-6, s0["op"] == 0,
          layer_state(L, 5, 10, 1)["x"] != layer_state(L, 5, 10, 2)["x"],
          # spring: starts 0, ends 1, peaks above 1 (the overshoot), never wildly
          spring(0) == 0 and spring(1) == 1 and 1.05 < max(spring(i / 200) for i in range(201)) < 1.35,
          # hit-stop sync: frozen on the hit, same length after; KNOWN NEGATIVE: no hit = no freeze
          hitstop_src(2.05, [2.0], .1) == 2.0 and hitstop_src(2.2, [2.0], .1) == 2.2 and hitstop_src(2.05, [], .1) == 2.05,
          # hit-stop extend: frozen on the hit, then resumes where it stopped (shifted by the hold)
          hitstop_src(2.05, [2.0], .1, "extend") == 2.0 and abs(hitstop_src(2.3, [2.0], .1, "extend") - 2.2) < 1e-9,
          # flash: exactly one frame at 30 fps, nothing before or after
          impact_flash(2.0, [2.0]) and not impact_flash(2.034, [2.0]) and not impact_flash(1.99, [2.0])]
    for i, v in enumerate(ok): print(f"  {'ok ' if v else 'FAIL'} motion {i}")
    return 0 if all(ok) else 1
