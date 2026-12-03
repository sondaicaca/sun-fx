---
name: sun-fx
description: "Sun FX - video effects in plain Python + ffmpeg: hit-stop on hits or beats, smooth overlay effects (light leak, bokeh, sparkles, petals, snow, fireflies, gold dust, hearts) on any clip or picture, and particle vessels (glowing dots inside any sketch or 3D shape that pour, sort, morph and spin). Use when asked to add effects to a video or make a satisfying particle clip."
license: MIT
---

# Sun FX

Run the tools from the folder that holds `sunfx/` (the package), with numpy, Pillow and ffmpeg installed.

## hit_stop
- Times known: `python -m sunfx.hit_stop IN.mp4 OUT.mp4 --hits 2.4,5.1`
- On the music: `python -m sunfx.hit_stop IN.mp4 OUT.mp4 --beats --every 4` (needs librosa; every 4th beat is a good default, every beat is too busy)
- Softer: `--flash white` or `--flash none`, `--punch 0.03`; longer freeze: `--hold 0.15`
- `--mode sync` (default) keeps the length so the music stays on the beat; `--mode extend` makes the clip longer and drops the audio.
- Apply it BEFORE adding a logo or captions: the flash inverts the whole frame.
- Check: `python -m sunfx.hit_stop --selftest` must print `SELFTEST PASS`.

## fx_overlay
- List: `python -m sunfx.fx_overlay --list glow`
- `--add glow/NAME,START,CX,CY,SCALE[,loop|SECONDS]`; full-frame glows (bokeh, light-leak, petals, snow-soft, fireflies, gold-dust) ignore CX/CY; bursts and flares use CX/CY as the emitter - keep it off faces (CY 0.6-0.75 in portraits).
- Light effects are weak on white/very bright pictures; pick a mid or dark picture, or raise `intensity`.

## particle_vessel
- Built-in shape: `python -m sunfx.particle_vessel -o OUT.mp4 --shape heart --story "fill:4,jitter:4,sort:4" --loop`
- From a drawing: `--sketch drawing.png --outline ink` (dark-on-light or light-on-dark, auto)
- 3D: `--shape lantern --3d --turns 1`; morph: `--story "jitter:3,morph:3:heart,jitter:3,morph:3:glass" --loop`
- `beat` needs `--music PATH` (and librosa).

Before handing a result over, look at a few frames around one hit (e.g. `ffmpeg -ss T -i OUT.mp4 -vf "scale=216:-1,tile=10x1" -frames:v 1 sheet.jpg`).
