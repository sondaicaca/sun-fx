r"""sunfx.media - run ffmpeg/ffprobe the one way: probe a file, cut a song window, pipe frames into a video.

job: read a media file's facts; cut an audio window with fades + loudness; run ffmpeg; write RGB frames to an mp4
provides: x264(crf=19, preset="veryfast", faststart=True, audio_kbps=192) -> [ffmpeg args] · vf_cover(W, H) -> filter str · xfade_chain(durs, fade=0.8, transition="fade", labels=None) -> (graph, total_s, offsets) · duration(path, default=None, timeout=None) -> float · has_audio(path) -> bool · probe(path) -> {duration, width, height, fps, audio} · ff(*args) · audio_cut(src, start, dur, out, ...) · FrameWriter(out, W, H, fps)
use: from sunfx import media; media.audio_cut("T01.mp3", 51.6, 45, "a.wav")  # fade 0.3 in / 1.2 out, -14 LUFS, 44.1 kHz
needs: -
"""
from __future__ import annotations
import json, subprocess


def ff(*args) -> None:
    """ffmpeg, quiet, overwrite; raises CalledProcessError with ffmpeg's own words on failure."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], capture_output=True, text=True)
    if r.returncode: raise subprocess.CalledProcessError(r.returncode, "ffmpeg", r.stdout, r.stderr.strip()[-600:])


def duration(path, default=None, timeout=None) -> float:
    """seconds of a media file. default=None raises on an unreadable file;
    a number (e.g. 0.0) is returned instead, for tools that treated "unknown" as zero."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, timeout=timeout)   # timeout (v1.2, additive): seconds, None = wait
    try: return float(r.stdout.strip())
    except ValueError:
        if default is None: raise ValueError(f"no duration for {path}: {r.stderr.strip()[-200:]}")
        return default


def probe(path) -> dict:
    """duration (s), width, height, fps of the first video stream, and whether an audio stream exists."""
    j = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate", "-of", "json", str(path)]))
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    num, _, den = (v.get("r_frame_rate") or "0/1").partition("/")
    return {"duration": float(j.get("format", {}).get("duration", 0) or 0), "width": v.get("width"), "height": v.get("height"),
            "fps": (float(num) / float(den or 1)) if float(den or 1) else 0.0,
            "audio": any(s.get("codec_type") == "audio" for s in j.get("streams", []))}


def has_audio(path) -> bool:
    """True when the file carries at least one audio stream (the silent-ship guard). One quick ffprobe, no decode."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def audio_filter(dur, fade_in=.3, fade_out=1.2, lufs=-14) -> str:
    """PURE. The filter chain for a song window: fade in, fade out ending at DUR, loudness to LUFS (peak -1.5)."""
    return (f"afade=t=in:d={fade_in},afade=t=out:st={max(dur - fade_out, 0):.2f}:d={fade_out},"
            f"loudnorm=I={lufs}:TP=-1.5:LRA=11")


def audio_cut(src, start, dur, out, fade_in=.3, fade_out=1.2, lufs=-14, rate=44100) -> None:
    """the window [start, start+dur) of SRC, faded and loudness-matched, written to OUT (wav/mp3/m4a by extension)."""
    ff("-ss", start, "-t", dur, "-i", src, "-af", audio_filter(dur, fade_in, fade_out, lufs), "-ar", rate, out)


def x264(crf=19, preset="veryfast", faststart=True, audio_kbps=192) -> list:
    """PURE. The one H.264 + AAC output setting.
    Use: media.ff("-i", src, *media.x264(), out). faststart moves the index to the front so phones start playing at once."""
    a = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", f"{audio_kbps}k"]
    return a + (["-movflags", "+faststart"] if faststart else [])


def vf_cover(W, H) -> str:
    """PURE. ffmpeg filter: scale to COVER a WxH frame (no bars) and centre-crop the overflow - the frame.cover brick's
    ffmpeg twin."""
    return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1"


def xfade_chain(durs, fade=0.8, transition="fade", labels=None) -> tuple:
    """PURE. Crossfade N video streams of lengths DURS into one: returns (filter_graph, total_seconds, offsets).
    Offsets are the arithmetic everyone gets wrong: offset_k = sum(durs[:k]) - k*fade. Inputs are [0:v]..[n-1:v]
    unless LABELS gives your own; the last output is [v]."""
    n = len(durs)
    if n < 2: raise ValueError("xfade_chain needs 2+ clips")
    if any(d <= fade for d in durs): raise ValueError("every clip must be longer than the fade")
    lab = labels or [f"{k}:v" for k in range(n)]
    parts, prev, offs, t = [], lab[0], [], durs[0]
    for k in range(1, n):
        off = round(t - fade, 3); offs.append(off)
        out = "v" if k == n - 1 else f"x{k}"
        parts.append(f"[{prev}][{lab[k]}]xfade=transition={transition}:duration={fade}:offset={off}[{out}]")
        prev, t = out, t + durs[k] - fade
    return ";".join(parts), round(t, 3), offs


class FrameWriter:
    """pipe RGB frames (PIL images or raw bytes) into an H.264 mp4: with FrameWriter(out, W, H, 30) as w: w.write(img)."""
    def __init__(self, out, W, H, fps=30, crf=18, preset="medium"):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
                                   "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame if isinstance(frame, (bytes, bytearray)) else frame.convert("RGB").tobytes())

    def close(self) -> int:
        self.p.stdin.close(); return self.p.wait()

    def __enter__(self): return self

    def __exit__(self, *exc): self.close()


def golden_cases():
    return {"media-audio-filter": audio_filter(10) + "|" + audio_filter(1, .5, 2, -16),
            "media-video-recipes": " ".join(x264()) + "|" + vf_cover(1080, 1920) + "|" + xfade_chain([13.6, 14.8, 31.4], 0.8)[0]}


def selftest() -> int:
    import tempfile
    from pathlib import Path
    ok = []
    f = audio_filter(10)
    ok += ["st=8.80" in f and "I=-14" in f, "st=0.00" in audio_filter(1)]          # the fade-out ends at the window's end
    ok += ["+faststart" in x264(), "+faststart" not in x264(faststart=False), "yuv420p" in x264()]
    ok += [vf_cover(1080, 1920).startswith("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920")]
    g, tot, offs = xfade_chain([13.6, 14.8, 31.4], 0.8)
    ok += [offs == [12.8, 26.8], tot == 58.2, g.endswith("[v]")]                   # KNOWN POSITIVE: today's hand-made reel math
    try: xfade_chain([1.0], .5); ok.append(False)
    except ValueError: ok.append(True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ff("-f", "lavfi", "-i", "sine=frequency=440:duration=6", td / "s.wav")
        audio_cut(td / "s.wav", 1, 3, td / "c.wav")
        ok += [abs(probe(td / "c.wav")["duration"] - 3) < .1, probe(td / "c.wav")["audio"]]
        ok += [abs(duration(td / "c.wav") - 3) < .1, duration(td / "nope.wav", 0.0) == 0.0]
        try: duration(td / "nope.wav"); ok.append(False)                     # default=None must raise
        except ValueError: ok.append(True)
        from PIL import Image
        with FrameWriter(td / "v.mp4", 64, 48, 10) as w:
            for i in range(10): w.write(Image.new("RGB", (64, 48), (i * 20, 0, 0)))
        pv = probe(td / "v.mp4"); ok += [pv["width"] == 64 and pv["height"] == 48, abs(pv["duration"] - 1) < .15]
        ok += [has_audio(td / "c.wav"), not has_audio(td / "v.mp4")]          # KNOWN POSITIVE: a silent video reads False
        g2, tot2, _ = xfade_chain([1.0, 1.0], 0.4)                              # real render: 2 clips crossfaded = 1.6 s
        ff("-i", td / "v.mp4", "-i", td / "v.mp4", "-filter_complex", g2 + ";[v]" + vf_cover(32, 32) + "[o]", "-map", "[o]",
           *x264(crf=30)[:8], "-an", "-movflags", "+faststart", td / "x.mp4")
        px = probe(td / "x.mp4"); ok += [abs(px["duration"] - tot2) < .15, px["width"] == 32 and px["height"] == 32]
        try: ff("-i", td / "missing.wav", td / "x.wav"); ok.append(False)       # a failure must raise, not pass quietly
        except subprocess.CalledProcessError: ok.append(True)
    for i, v in enumerate(ok): print(f"  {'ok ' if v else 'FAIL'} media {i}")
    return 0 if all(ok) else 1
