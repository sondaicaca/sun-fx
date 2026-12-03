r"""sunfx.pixelfx - the 246 pixel-art effects of patch-gg/pixelfx (MIT, vendored at vendor/pixelfx) as RGBA frames we can lay on any picture or clip.

job: list the effects; render one (optionally recoloured, seeded) to transparent RGBA frames; place a frame on a picture, scaled crisp
provides: effects(category="") -> [{id, loop, dur, w, h, actor, about}] · frames(fx_id, palette=None, seed=None, fps=30) -> (list[RGBA Image], loop: bool) · place(base, fx_frame, cx, cy, scale=4, opacity=1.0) -> Image
use: from sunfx import pixelfx; fr, loop = pixelfx.frames("weather/snow"); out = pixelfx.place(img, fr[k % len(fr)], .5, .3, 6)
needs: -
License: pixelfx is MIT (c) 2026 Patch; parts adapt Sprite Fusion (MIT, Hugo Duprez) and Hollow Crown (MIT). Keep
vendor/pixelfx/LICENSE + NOTICE.md. Its gallery FONT is not MIT - never ship it.
"""
from __future__ import annotations
import hashlib, json, re, subprocess
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "pixelfx"
CACHE = ROOT / ".cache" / "pixelfx"


class PixelfxError(RuntimeError):
    pass


_LINE = re.compile(r"^(\S+/\S+)\s+(loop|once)\s+([\d.]+)s\s+(\d+)x(\d+)\s+(actor)?\s*(.*)$")


def parse_list(text: str) -> list:
    """PURE. `node tools/list.mjs` output -> effect rows."""
    out = []
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m:
            out.append({"id": m[1], "loop": m[2] == "loop", "dur": float(m[3]), "w": int(m[4]), "h": int(m[5]),
                        "actor": bool(m[6]), "about": m[7].strip()})
    return out


def _node(*args) -> str:
    if not (VENDOR / "tools" / "render.mjs").is_file():
        raise PixelfxError("vendor/pixelfx missing: git clone --depth 1 https://github.com/patch-gg/pixelfx.git vendor/pixelfx")
    r = subprocess.run(["node", *args], cwd=VENDOR, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise PixelfxError(f"pixelfx: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def effects(category: str = "") -> list:
    """Every effect (or one category: fire, weather, magic, ui, transition...)."""
    rows = parse_list(_node("tools/list.mjs"))
    return [r for r in rows if not category or r["id"].split("/")[0] == category]


def slice_sheet(sheet: Image.Image, meta: dict) -> list:
    """PURE. A sprite sheet + its Aseprite-style JSON -> the RGBA frames in order."""
    fr = meta["frames"]
    fr = fr if isinstance(fr, list) else list(fr.values())
    return [sheet.crop((f["frame"]["x"], f["frame"]["y"], f["frame"]["x"] + f["frame"]["w"], f["frame"]["y"] + f["frame"]["h"]))
            for f in fr]


def frames(fx_id: str, palette=None, seed=None, fps: int = 30):
    """(RGBA frames, loops?) for one effect, rendered once and cached by its settings. No character, no background."""
    if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", fx_id or ""):
        raise PixelfxError(f"bad effect id: {fx_id!r} (category/name, see effects())")
    opts = {"palette": palette} if palette else None
    key = hashlib.sha1(json.dumps([fx_id, opts, seed, fps]).encode()).hexdigest()[:10]
    out = CACHE / key; name = fx_id.split("/")[1]
    png, js = out / fx_id / f"{name}.png", out / fx_id / f"{name}.json"
    if not (png.is_file() and js.is_file()):
        args = ["tools/render.mjs", fx_id, "--sheet", "--no-actor", "--bg", "none", "--fps", str(fps), "--out", str(out)]
        if seed is not None: args += ["--seed", str(seed)]
        if opts: args += ["--opts", json.dumps(opts)]
        _node(*args)
    meta = json.loads(js.read_text(encoding="utf-8"))
    lf = out / "loop.txt"
    if not lf.is_file():
        lf.write_text("1" if next((r["loop"] for r in effects() if r["id"] == fx_id), False) else "0")
    return slice_sheet(Image.open(png).convert("RGBA"), meta), lf.read_text() == "1"


def place(base: Image.Image, fx: Image.Image, cx: float, cy: float, scale: int = 4, opacity: float = 1.0) -> Image.Image:
    """PURE. Lay one effect frame on `base`, its centre at (cx, cy) as fractions, scaled by an integer with NEAREST
    so the pixels stay crisp. Returns a new RGB image the size of base."""
    W, H = base.size
    f = fx.resize((fx.width * scale, fx.height * scale), Image.NEAREST)
    if opacity < 1:
        a = f.getchannel("A").point(lambda v: int(v * opacity)); f.putalpha(a)
    out = base.convert("RGBA")
    out.paste(f, (int(cx * W - f.width / 2), int(cy * H - f.height / 2)), f)   # off-edge parts are cut
    return out.convert("RGB")


def golden_cases():
    txt = ("fire/torch                     loop 2s     72x120          A torch flame.\n"
           "magic/portal                   once 1.5s   96x96    actor  A portal opens.\n")
    return {"pixelfx-parse": parse_list(txt)}


def selftest() -> int:
    ok = []
    rows = parse_list("weather/snow                   loop 3s     160x120         Soft snow.\nnot a row\n")
    ok.append(("parses a row, skips junk", rows == [{"id": "weather/snow", "loop": True, "dur": 3.0, "w": 160, "h": 120, "actor": False, "about": "Soft snow."}]))
    sheet = Image.new("RGBA", (4, 2)); sheet.putpixel((2, 0), (255, 0, 0, 255))
    fr = slice_sheet(sheet, {"frames": [{"frame": {"x": 0, "y": 0, "w": 2, "h": 2}}, {"frame": {"x": 2, "y": 0, "w": 2, "h": 2}}]})
    ok.append(("slices frames in order", len(fr) == 2 and fr[1].getpixel((0, 0)) == (255, 0, 0, 255) and fr[0].getpixel((0, 0))[3] == 0))
    base = Image.new("RGB", (20, 20), "black")
    dot = Image.new("RGBA", (1, 1), (255, 255, 255, 255))
    p = place(base, dot, .5, .5, 4)
    ok.append(("places crisp + scaled at the centre", p.getpixel((10, 10)) == (255, 255, 255) and p.getpixel((7, 7)) == (0, 0, 0)))
    clear = Image.new("RGBA", (2, 2), (255, 255, 255, 0))
    ok.append(("KNOWN NEGATIVE: a clear frame changes nothing", place(base, clear, .5, .5, 4).tobytes() == base.tobytes()))
    try:
        frames("../etc"); bad = False
    except PixelfxError:
        bad = True
    ok.append(("refuses a bad id (no path tricks)", bad))
    for n, v in ok: print(f"  {'ok  ' if v else 'FAIL'} pixelfx {n}")
    return 0 if all(v for _, v in ok) else 1
