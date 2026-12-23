import cv2
import numpy as np
import pytest

track = pytest.importorskip("track")


def test_without_ffprobe_the_frame_rate_comes_from_the_frames_own_times(tmp_path, monkeypatch):
    clip = tmp_path / "clip.avi"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(50):
        out.write(np.full((48, 64, 3), i, np.uint8))
    out.release()
    monkeypatch.setattr(track.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no ffprobe")))
    # What OpenCV says of some WebM files, whatever their rate.
    assert track.probe_fps(str(clip), 30000.0) == pytest.approx(25, abs=0.05)
