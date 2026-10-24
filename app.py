"""Count the cars, buses and trucks in a traffic video, and write an annotated copy.

    python app.py [--input traffic.mp4] [--output output_traffic.mp4] [--tracks tracks.json] [--show]

1. track.py detects and tracks the vehicles (YOLOv8l + DeepSORT) and counts each confirmed track once.
   Every frame's tracks and running totals are saved to --tracks.
2. render.py draws the overlay (overlay.py) from that file and writes an H.264 video with ffmpeg.

To redraw the overlay without detecting again: python render.py <video> <tracks.json> <output.mp4>.
--show opens a preview window while rendering, as the first version did.
"""

import argparse

import cv2

from overlay import draw
from render import render
from track import track_video


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--input", default="traffic.mp4")
    a.add_argument("--output", default="output_traffic.mp4")
    a.add_argument("--tracks", default="tracks.json")
    a.add_argument("--model", default="yolov8l.pt")
    a.add_argument("--show", action="store_true", help="preview the annotated frames in a window")
    args = a.parse_args()

    data = track_video(args.input, args.tracks, model_name=args.model)
    print(f"Tracked {len(data['frames'])} frames; totals {data['frames'][-1]['counts'] if data['frames'] else {}}")
    render(args.input, args.tracks, args.output)
    print(f"Processing complete! Check the output video: {args.output}")

    if args.show:
        cap = cv2.VideoCapture(args.input)
        for f in data["frames"]:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Traffic Analysis", draw(frame, f["tracks"], f["counts"]))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
