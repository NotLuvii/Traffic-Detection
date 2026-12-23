"""Write the report: a page that plays the video with its boxes, running totals and a log of every vehicle.

    python report.py <video> <tracks.json> [--out report] [--credit "..."] [--link https://...]

The page needs no server: open report/index.html. It changes no counts. It lists each one, and flags those
worth a second look, using only what the tracker saved:
- repeat: a vehicle of the same type vanished where this one appears, given how it was moving, or has its
          box on this one for most of the time;
- type:   it was counted as one type, but most frames saw another;
- brief:  it was in view for under half a second.
"""

import argparse
import base64
import json
import shutil
from collections import Counter
from pathlib import Path

PAGE = Path(__file__).with_name("report_page")
REPEAT_WITHIN = 2.5  # seconds between vanishing and coming back
BRIEF = 0.5  # seconds in view


def vehicles(data):
    """One entry per counted vehicle, in the order they were counted."""
    fps, width, height = data["fps"], data["width"], data["height"]
    log, by_id, number = [], {}, Counter()
    for f, frame in enumerate(data["frames"]):
        for t in frame["tracks"]:
            if not t.get("seen", True) and t["id"] in by_id:
                continue  # only a prediction: a gap in what was seen
            v = by_id.get(t["id"])
            if v is None:
                number[t["cls"]] += 1
                v = by_id[t["id"]] = {"id": t["id"], "cls": t["cls"], "number": number[t["cls"]], "from": f, "boxes": [], "seen": Counter()}
                log.append(v)
            x1, y1, x2, y2 = t["box"]
            v["boxes"] += [None] * (f - v["from"] - len(v["boxes"])) + [[x1, y1, x2 - x1, y2 - y1]]
            v["seen"][t["cls"]] += 1
            v["to"] = f
    for i, v in enumerate(log):
        v["check"] = _check(v, log[:i], fps, width, height)
    for v in log:
        del v["seen"]
    return log


def _check(v, earlier, fps, width, height):
    x, y, w, h = v["boxes"][0]
    for other in reversed(earlier):
        gap = v["from"] - other["to"]
        if other["cls"] != v["cls"] or not 0 < gap <= REPEAT_WITHIN * fps:
            continue
        ox, oy, ow, oh = other["boxes"][-1]
        # Where it would be by now, if it kept moving as it was.
        earlier_box = next((b for b in other["boxes"][-10:] if b), other["boxes"][-1])
        steps = min(9, len(other["boxes"]) - 1) or 1
        dx, dy = ((ox + ow / 2) - (earlier_box[0] + earlier_box[2] / 2)) / steps * gap, ((oy + oh / 2) - (earlier_box[1] + earlier_box[3] / 2)) / steps * gap
        if ox <= 0.01 * width or oy <= 0.01 * height or ox + ow >= 0.99 * width or oy + oh >= 0.99 * height:
            continue  # it drove out of the picture
        near = abs((x + w / 2) - (ox + ow / 2 + dx)) < 0.8 * max(w, ow) and abs((y + h / 2) - (oy + oh / 2 + dy)) < 0.8 * max(h, oh)
        if near and 0.5 < (w * h) / max(1, ow * oh) < 2:
            return {"kind": "repeat", "of": other["id"]}
    for other in earlier:
        together = [_overlap(b, other["boxes"][v["from"] + i - other["from"]]) for i, b in enumerate(v["boxes"])
                    if b and 0 <= v["from"] + i - other["from"] < len(other["boxes"]) and other["boxes"][v["from"] + i - other["from"]]]
        if sum(o > 0.6 for o in together) > 0.5 * sum(b is not None for b in v["boxes"]):
            return {"kind": "repeat", "of": other["id"]}
    most, _ = v["seen"].most_common(1)[0]
    if most != v["cls"]:
        return {"kind": "type", "seen": most}
    if (v["to"] - v["from"] + 1) / fps < BRIEF:
        return {"kind": "brief"}
    return None


def _overlap(a, b):
    """The share of two boxes' joint area that both cover."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / max(1, a[2] * a[3] + b[2] * b[3] - both)


def pictures(video, log, size=(144, 96)):
    """A small picture of each vehicle, from the frame where it's largest without being cut off."""
    import cv2

    wanted = {}
    cap = cv2.VideoCapture(str(video))
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    def showing(b):
        whole = b[0] > 2 and b[1] > 2 and b[0] + b[2] < W - 2 and b[1] + b[3] < H - 2
        return whole, b[2] * b[3]

    for v in log:
        best = max((i for i, b in enumerate(v["boxes"]) if b), key=lambda i: showing(v["boxes"][i]))
        wanted.setdefault(v["from"] + best, []).append((v, v["boxes"][best]))
    for f in range(max(wanted, default=-1) + 1):
        if not cap.grab():
            break
        if f not in wanted:
            continue
        _, frame = cap.retrieve()
        height, width = frame.shape[:2]
        for v, (x, y, w, h) in wanted[f]:
            # A little road around it, in the picture's proportions.
            half_w = max(w * 1.15, h * 1.15 * size[0] / size[1]) / 2
            half_h = half_w * size[1] / size[0]
            cx = min(max(x + w / 2, half_w), max(half_w, width - half_w))
            cy = min(max(y + h / 2, half_h), max(half_h, height - half_h))
            crop = frame[max(0, int(cy - half_h)):int(cy + half_h), max(0, int(cx - half_w)):int(cx + half_w)]
            if crop.size:
                ok, jpg = cv2.imencode(".jpg", cv2.resize(crop, size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
                v["picture"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    cap.release()


def write_report(video, tracks_path, out="report", credit="", link=""):
    data = json.loads(Path(tracks_path).read_text())
    log = vehicles(data)
    pictures(video, log)
    out = Path(out)
    shutil.copytree(PAGE, out, dirs_exist_ok=True)
    clip = "clip" + Path(video).suffix
    shutil.copyfile(video, out / clip)
    page = {k: data[k] for k in ("fps", "width", "height", "model")}
    page |= {"length": len(data["frames"]), "clip": clip, "name": Path(video).name, "credit": credit, "link": link, "vehicles": log}
    (out / "data.js").write_text("window.REPORT = " + json.dumps(page, separators=(",", ":")).replace("</", "<\\/") + ";\n")
    return out / "index.html"


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video")
    a.add_argument("tracks")
    a.add_argument("--out", default="report")
    a.add_argument("--credit", default="", help="who filmed it, shown under the video")
    a.add_argument("--link", default="", help="where the footage is from")
    args = a.parse_args()
    print(write_report(args.video, args.tracks, args.out, args.credit, args.link))
