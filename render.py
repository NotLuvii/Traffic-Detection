"""Draw the overlay onto a video from a saved tracks file, without detecting again.

    python render.py <video> <tracks.json> <output.mp4> [--frames-dir DIR] [--every N] [--width W]

Writes an H.264 MP4 through ffmpeg. With --frames-dir, also saves every Nth annotated frame as an image
(resized to --width), for use as stills or an image sequence.
"""

import argparse
import json
import os
import subprocess

import cv2

from overlay import draw


def render(video, tracks_path, output, frames_dir=None, every=1, width=None, max_frames=None):
    data = json.load(open(tracks_path))
    cap = cv2.VideoCapture(video)
    fps = data["fps"] or cap.get(cv2.CAP_PROP_FPS)
    w, h = data["width"], data["height"]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output],
        stdin=subprocess.PIPE,
    )
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
    for i, f in enumerate(data["frames"]):
        if max_frames is not None and i >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break
        out = draw(frame, f["tracks"], f["counts"])
        ff.stdin.write(out.tobytes())
        if frames_dir and i % every == 0:
            img = out if not width else cv2.resize(out, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(frames_dir, f"{i:05d}.png"), img)
    ff.stdin.close()
    ff.wait()
    cap.release()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("tracks")
    a.add_argument("output")
    a.add_argument("--frames-dir")
    a.add_argument("--every", type=int, default=1)
    a.add_argument("--width", type=int)
    a.add_argument("--max-frames", type=int)
    args = a.parse_args()
    render(args.video, args.tracks, args.output, args.frames_dir, args.every, args.width, args.max_frames)
