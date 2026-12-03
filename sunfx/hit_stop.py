#!/usr/bin/env python3
"""hit_stop - make the hits of a video LAND: on each hit the picture freezes a few frames, the first frame flips
(colour invert or white flash) and the frame punches in a little, then springs back. Sound is left untouched.

Anime and fighting games sell an impact with hit-stop (a held frame) + a one-frame impact flash + a squash-and-
overshoot. This applies it to any clip, on given times or on the beats of the clip's own music.

usage:
  python -m sunfx.hit_stop IN.mp4 OUT.mp4 --hits 2.4,5.1          # seconds in IN
  python -m sunfx.hit_stop IN.mp4 OUT.mp4 --beats [--every 4]     # beats of IN's own audio (needs librosa)
  options: --hold 0.1 · --flash invert|white|none · --punch 0.06 · --mode sync|extend · --fps 30
  python -m sunfx.hit_stop --selftest
Run it BEFORE any logo or watermark: the flash inverts whatever is on the frame.
"""

from __future__ import annotations
import argparse, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

from sunfx import media, motion  # noqa: E402


def punch_scale(t, hits, punch, settle=0.35):
    """PURE. Zoom factor at output time t: jumps to 1+punch on a hit, springs back to 1 over `settle` s."""
    s = 1.0
    for h in hits:
        if h <= t < h + settle:
            s = max(s, 1.0 + punch * (1.0 - motion.spring((t - h) / settle)))
    return s


def render(frames, fps, hits, hold=0.1, flash="invert", punch=0.06, mode="sync", n_src=None):
    """Yields the new frames. `frames` = any iterator of PIL images at fps (a list or a decoder stream); source time
    only moves forward, so one held frame is all that is kept in memory."""
    it = iter(frames)
    if n_src is None:
        frames = list(it); n_src = len(frames); it = iter(frames)
    dur = n_src / fps
    out_dur = dur + (len(hits) * hold if mode == "extend" else 0)
    hits_out = sorted(h + (i * hold if mode == "extend" else 0) for i, h in enumerate(sorted(hits)))
    cur, cur_i = None, -1
    for i in range(int(round(out_dur * fps))):
        t = i / fps
        j = min(n_src - 1, max(0, int(round(motion.hitstop_src(t, hits, hold, mode) * fps))))
        while cur_i < j:
            nxt = next(it, None)
            if nxt is None: break
            cur, cur_i = nxt, cur_i + 1
        im = cur; W, H = im.size
        s = punch_scale(t, hits_out, punch) if punch else 1.0
        if s > 1.0001:
            w, h = int(W * s), int(H * s)
            im = im.resize((w, h), Image.BICUBIC).crop(((w - W) // 2, (h - H) // 2, (w - W) // 2 + W, (h - H) // 2 + H))
        if flash != "none" and motion.impact_flash(t, hits_out, fps):
            im = ImageOps.invert(im.convert("RGB")) if flash == "invert" else Image.new("RGB", (W, H), "white")
        yield im


def read_frames(path, fps):
    """(frame stream, W, H, n): decodes one frame at a time from ffmpeg."""
    p = media.probe(path); W, H = p["width"], p["height"]
    n = int(round(p["duration"] * fps))
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE)
    def gen():
        sz = W * H * 3
        while True:
            b = proc.stdout.read(sz)
            if len(b) < sz: break
            yield Image.frombytes("RGB", (W, H), b)
        proc.wait()
    return gen(), W, H, n


def main(a) -> int:
    fps = a.fps
    frames, W, H, n = read_frames(a.inp, fps)
    if a.beats:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from sunfx import beats as beat_template
        tmp = Path(tempfile.mkdtemp()) / "a.wav"; media.ff("-i", a.inp, "-vn", "-ac", "1", tmp)
        bt, _tempo = beat_template.beat_times(str(tmp), 0, n / fps)
        hits = [float(b) for b in bt][:: max(1, a.every)]
    else:
        hits = [float(x) for x in a.hits.split(",") if x.strip()]
    if not hits:
        print("no hits given (--hits or --beats)"); return 2
    new = render(frames, fps, hits, a.hold, a.flash, a.punch, a.mode, n_src=n)
    tmpv = Path(tempfile.mkdtemp()) / "v.mp4"
    w = media.FrameWriter(tmpv, W, H, fps)
    for im in new: w.write(im)
    if w.close(): print("encode failed"); return 1
    if a.mode == "sync" and media.has_audio(a.inp):
        media.ff("-i", tmpv, "-i", a.inp, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", a.out)
    else:
        media.ff("-i", tmpv, "-c", "copy", a.out)
    print(f"{a.out}  hits {len(hits)} ({', '.join(f'{h:.2f}' for h in hits[:8])}{' ...' if len(hits) > 8 else ''})  mode {a.mode}")
    return 0


def selftest() -> int:
    ok = []
    fr = [Image.new("RGB", (40, 30), (10 * k % 255, 50, 100)) for k in range(60)]   # 2 s at 30 fps, each frame distinct
    o = list(render(fr, 30, [1.0], hold=0.1, flash="invert", punch=0.0, mode="sync"))
    ok.append(("sync keeps the length", len(o) == 60))
    ok.append(("frame 30 is the hit, inverted", o[30].getpixel((0, 0)) == ImageOps.invert(fr[30]).getpixel((0, 0))))
    ok.append(("frames 31-32 hold the hit frame (not inverted)", o[31].getpixel((0, 0)) == fr[30].getpixel((0, 0)) == o[32].getpixel((0, 0))))
    ok.append(("after the hold it is back on the source clock", o[34].getpixel((0, 0)) == fr[34].getpixel((0, 0))))
    e = list(render(fr, 30, [1.0], hold=0.1, flash="none", punch=0.0, mode="extend"))
    ok.append(("extend adds the hold", len(e) == 63))
    n = list(render(iter(fr), 30, [], hold=0.1, flash="invert", punch=0.06, n_src=60))
    ok.append(("KNOWN NEGATIVE: no hits = frames unchanged", all(a.tobytes() == b.tobytes() for a, b in zip(n, fr))))
    ok.append(("punch springs back to 1", abs(punch_scale(1.5, [1.0], .06) - 1) < 1e-9 and punch_scale(1.0, [1.0], .06) > 1.05))
    for name, v in ok: print(f"  {'ok  ' if v else 'FAIL'} {name}")
    print("SELFTEST", "PASS" if all(v for _, v in ok) else "FAIL")
    return 0 if all(v for _, v in ok) else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(selftest())
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--hits", default=""); ap.add_argument("--beats", action="store_true"); ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--hold", type=float, default=0.1); ap.add_argument("--flash", default="invert", choices=["invert", "white", "none"])
    ap.add_argument("--punch", type=float, default=0.06); ap.add_argument("--mode", default="sync", choices=["sync", "extend"])
    ap.add_argument("--fps", type=int, default=30)
    sys.exit(main(ap.parse_args()))
