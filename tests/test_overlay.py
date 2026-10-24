"""The overlay and the pipeline's small pieces. No model is loaded: these run in seconds."""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from overlay import SIGNAL, _overlaps, draw  # noqa: E402
from track import probe_fps  # noqa: E402


def blank(w=1920, h=1080):
    return np.zeros((h, w, 3), dtype=np.uint8)


def signal_pixels(img):
    b, g, r = SIGNAL[2], SIGNAL[1], SIGNAL[0]
    return np.all(img == [b, g, r], axis=-1)


def test_draws_a_box_in_the_signal_colour():
    out = draw(blank(), [{"id": "7", "cls": "car", "box": [400, 400, 600, 520]}], {"car": 1, "bus": 0, "truck": 0})
    mask = signal_pixels(out)
    assert mask[400:404, 450:550].any(), "the top edge of the box"
    assert not mask[440:480, 450:550].any(), "the box is an outline, not a fill"


def test_leaves_the_frame_untouched_where_nothing_is_drawn():
    frame = blank()
    out = draw(frame, [], {"car": 0, "bus": 0, "truck": 0})
    assert out.shape == frame.shape
    assert (out[600:, 600:] == 0).all()


def test_labels_never_cover_each_other():
    # Ten cars bunched together: some labels must be left out, but none may overlap.
    tracks = [{"id": str(i), "cls": "car", "box": [500 + i * 12, 500, 600 + i * 12, 560]} for i in range(10)]
    placed = []
    import overlay

    original = overlay.ImageDraw.ImageDraw.rounded_rectangle

    def spy(self, xy, *a, **k):
        if k.get("fill") == SIGNAL + (255,):
            placed.append(list(xy))
        return original(self, xy, *a, **k)

    overlay.ImageDraw.ImageDraw.rounded_rectangle = spy
    try:
        draw(blank(), tracks, {"car": 10, "bus": 0, "truck": 0})
    finally:
        overlay.ImageDraw.ImageDraw.rounded_rectangle = original
    assert 0 < len(placed) < len(tracks)
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            assert not _overlaps(a, b, gap=0)


def test_reads_the_frame_rate_with_ffprobe(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x36:r=30000/1001:d=0.2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    assert abs(probe_fps(str(clip), 30000.0) - 29.97) < 0.01


def test_falls_back_when_the_rate_cannot_be_read():
    assert probe_fps("/no/such/file.mp4", 25.0) == 25.0
    assert probe_fps("/no/such/file.mp4", 30000.0) == 30.0
