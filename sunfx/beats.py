"""beats - beat times of a music file (librosa), a steady 100 bpm grid when none are found."""
from __future__ import annotations


def beat_times(music, start, length):
    """(beats in seconds from `start`, tempo) over `length` seconds."""
    import librosa, numpy as np
    y, sr = librosa.load(music, sr=22050, mono=True, offset=start, duration=length)
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr)
    bt = librosa.frames_to_time(frames, sr=sr); tempo = float(np.atleast_1d(tempo)[0])
    if len(bt) < 4: tempo = 100.0; bt = np.arange(0.0, length, 0.6)
    return [float(x) for x in bt], tempo
