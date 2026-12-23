# Vehicle counter

Counts the cars, buses and trucks in a traffic video and writes an annotated copy: YOLOv8l finds the
vehicles (COCO classes car, bus and truck), DeepSORT follows each one from frame to frame, and every
confirmed track ID is counted once, under the type it was first confirmed with.

Then it opens a report: the video with a box on each vehicle, the totals as they grow, a line for how long
each vehicle was in view, and a log with a picture of every one. Choose a vehicle in the log to see it.

Counting this way makes mistakes, so the log says where to look for them. It flags a vehicle that may have
been counted twice, one that mostly looked like another type, and one seen for under half a second. The
totals stay as counted.

- `track.py` detects, tracks and counts, and saves every frame's tracks and running totals to a JSON file.
- `report.py` turns that file into the page (`report_page/` is its HTML, CSS and JavaScript). It needs no
  server, and rebuilding it doesn't detect again.
- `render.py` and `overlay.py` write an annotated copy of the video, if you ask for one.

## Run it

```
pip install ultralytics deep-sort-realtime pillow "setuptools<81"
python app.py --input traffic.mp4                      # count, then open the report
python report.py traffic.mp4 tracks.json               # rebuild the report only
python app.py --input traffic.mp4 --output copy.mp4    # also write an annotated video (needs ffmpeg)
python -m pytest tests                                 # no model needed; one test needs ffmpeg
```

YOLOv8l weights (`yolov8l.pt`) are in the repo. If a recent PyTorch refuses to load the tracker's own weights (`Weights only load failed`), install an older one (`pip install "torch<2.6"`), or load them once with `weights_only=False` and save them again. The page's typeface is Overpass (SIL Open Font License 1.1).

## Sample footage

The portfolio's recording uses
[“Intersection Pie-IX-Sherbrooke”](https://commons.wikimedia.org/wiki/File:Intersection_Pie-IX-Sherbrooke.webm)
by Thomas1313 (Montreal, July 2017), licensed CC BY-SA 4.0. Annotated versions of it are shared under
the same licence.

## Limitations

- It counts each confirmed track ID once, so a vehicle whose ID switches (after being hidden, or in
  dense traffic) can be counted twice, and one the model mislabels is counted under the wrong type.
- Counting doesn't use a line or a zone: every vehicle tracked anywhere in the frame counts.
