# Sun FX

Small, dependable video effects in plain Python (numpy + Pillow + ffmpeg), MIT licensed. Each tool runs on its own from
the command line, and the folder `skills/sun-fx/` makes them a Claude Code skill.

| Tool | What it does |
|---|---|
| `hit_stop` | On each hit: freeze a few frames, flash one frame, punch in and spring back. Keeps the music on the beat. |
| `fx_overlay` | Lay effects on a clip or picture: 9 smooth glow effects (bokeh, light leak, flare sweep, sparkle burst, petals, soft snow, fireflies, gold dust, heart burst), plus 246 optional pixel-art effects. |
| `particle_vessel` | Thousands of glowing dots inside any sketch, a built-in shape or a turning 3D volume: pour, jitter, beat, colour sort, morph, spin. |

## Install
```
pip install numpy pillow scipy opencv-python   # + librosa for beat features
# ffmpeg and ffprobe on PATH
# optional pixel-art effects: git clone --depth 1 https://github.com/patch-gg/pixelfx.git vendor/pixelfx   (MIT, node >= 18)
```

## Use
```
python -m sunfx.hit_stop in.mp4 out.mp4 --hits 1.2,3.4
python -m sunfx.fx_overlay photo.jpg out.mp4 --dur 6 --add glow/light-leak,0,0.5,0.5,1,loop --add glow/sparkle-burst,2,0.5,0.7,1
python -m sunfx.particle_vessel -o glass.mp4 --shape glass --story "fill:4,jitter:4,sort:4" --loop
python -m sunfx.particle_vessel -o cat.mp4 --sketch my-drawing.png --outline ink --palette candy
```
Each tool has `--selftest`.

## As a Claude Code skill
Copy `skills/sun-fx` into your project's `.claude/skills/` (and this folder next to it), then ask Claude, for example:
"use sun-fx to add hit-stop on the drum hits of video.mp4".

## Licence
MIT, see LICENSE.
