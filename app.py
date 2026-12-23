"""Count the cars, buses and trucks in a traffic video, and show how it got there.

    python app.py [--input traffic.mp4] [--report report] [--output annotated.mp4]

1. track.py detects and tracks the vehicles (YOLOv8l + DeepSORT) and counts each confirmed track once.
   Every frame's tracks and running totals are saved to --tracks.
2. report.py writes a page that plays the video with its boxes, running totals and a log of every
   vehicle, and opens it.
3. With --output, render.py also writes an annotated copy of the video (this needs ffmpeg).

To rebuild the page without detecting again: python report.py <video> <tracks.json>.
"""

import argparse
import webbrowser
from pathlib import Path

from render import render
from report import write_report
from track import track_video


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--input", default="traffic.mp4")
    a.add_argument("--report", default="report", help="folder for the page")
    a.add_argument("--output", help="also write an annotated copy of the video here")
    a.add_argument("--tracks", default="tracks.json")
    a.add_argument("--model", default="yolov8l.pt")
    a.add_argument("--no-open", action="store_true", help="don't open the page when it's ready")
    args = a.parse_args()

    data = track_video(args.input, args.tracks, model_name=args.model)
    print(f"Tracked {len(data['frames'])} frames; totals {data['frames'][-1]['counts'] if data['frames'] else {}}")
    page = write_report(args.input, args.tracks, args.report)
    print(f"Report: {page}")
    if args.output:
        render(args.input, args.tracks, args.output)
        print(f"Annotated video: {args.output}")
    if not args.no_open:
        webbrowser.open(Path(page).resolve().as_uri())


if __name__ == "__main__":
    main()
