# Vehicle counter

Counts the cars, buses and trucks in a traffic video and writes an annotated copy: YOLOv8l finds the
vehicles (COCO classes car, bus and truck), DeepSORT follows each one from frame to frame, and every
confirmed track ID is counted once, under the type it was first confirmed with.

> **Redesign, October 2026** (branch `redesign-2026`): a new overlay and a split pipeline. Detection,
> tracking and counting are unchanged.
> - `track.py` detects, tracks and counts, and saves every frame's tracks and running totals to a JSON
>   file, so the overlay can be redrawn without detecting again.
> - `overlay.py` draws thin rounded boxes and small labels in one colour (#d4ff3a), keeps labels from
>   covering one another (a label that would is left out; its box stays), and shows the totals in a
>   panel at the top left.
> - `render.py` draws the overlay from a tracks file and writes H.264 with ffmpeg, at the source's
>   resolution.
> - `app.py` runs both. It no longer opens a window unless you pass `--show`.
> - The frame rate is read with ffprobe: OpenCV reads rates like 30000/1001 as 30000.

## Run it

```
pip install ultralytics deep-sort-realtime pillow "setuptools<81"
python app.py --input traffic.mp4 --output output_traffic.mp4 --tracks tracks.json
python render.py traffic.mp4 tracks.json output_traffic.mp4   # redraw the overlay only
python -m pytest tests                                           # the overlay's tests, no model needed
```

Needs ffmpeg on the PATH. YOLOv8l weights (`yolov8l.pt`) are in the repo.

## Sample footage

The portfolio's recording uses
[“Intersection Pie-IX-Sherbrooke”](https://commons.wikimedia.org/wiki/File:Intersection_Pie-IX-Sherbrooke.webm)
by Thomas1313 (Montreal, July 2017), licensed CC BY-SA 4.0. Annotated versions of it are shared under
the same licence.

## Limitations

- It counts each confirmed track ID once, so a vehicle whose ID switches (after being hidden, or in
  dense traffic) can be counted twice, and one the model mislabels is counted under the wrong type.
- Counting doesn't use a line or a zone: every vehicle tracked anywhere in the frame counts.
