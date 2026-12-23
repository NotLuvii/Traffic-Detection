from report import vehicles


def frames(*tracks, n=60):
    """tracks: (id, class per frame or one class, first frame, last frame, box at a frame)."""
    out = []
    counts = {"car": 0, "bus": 0, "truck": 0}
    seen = set()
    for f in range(n):
        shown = []
        for tid, cls, a, b, box in tracks:
            if a <= f <= b:
                c = cls(f) if callable(cls) else cls
                if tid not in seen:
                    seen.add(tid)
                    counts[c] += 1
                shown.append({"id": tid, "cls": c, "box": box(f)})
        out.append({"tracks": shown, "counts": dict(counts)})
    return {"fps": 10, "width": 1000, "height": 500, "frames": out}


def still(x, y=200, w=100, h=60):
    return lambda f: [x, y, x + w, y + h]


def test_every_counted_vehicle_is_in_the_log_once_and_numbered_like_the_total():
    data = frames(("7", "car", 0, 50, still(100)), ("9", "bus", 5, 50, still(400)), ("12", "car", 20, 50, still(700)))
    log = vehicles(data)
    assert [(v["cls"], v["number"], v["from"]) for v in log] == [("car", 1, 0), ("bus", 1, 5), ("car", 2, 20)]
    totals = data["frames"][-1]["counts"]
    for cls, total in totals.items():
        assert sum(v["cls"] == cls for v in log) == total


def test_a_vehicle_that_vanishes_and_comes_back_beside_itself_is_flagged_as_a_possible_repeat():
    data = frames(("1", "car", 0, 20, still(400)), ("2", "car", 25, 50, still(410)))
    first, second = vehicles(data)
    assert first["check"] is None
    assert second["check"] == {"kind": "repeat", "of": first["id"]}


def test_leaving_the_picture_then_another_arriving_elsewhere_is_not_a_repeat():
    data = frames(("1", "car", 0, 20, still(400)), ("2", "car", 25, 50, still(800)))
    assert [v["check"] for v in vehicles(data)] == [None, None]
    # Nor is a car that drove off the edge, with the next one arriving at the same edge.
    data = frames(("1", "car", 0, 20, still(0)), ("2", "car", 25, 50, still(2)))
    assert [v["check"] for v in vehicles(data)] == [None, None]


def test_a_vehicle_mostly_seen_as_another_type_is_flagged_but_keeps_the_type_it_was_counted_as():
    data = frames(("1", lambda f: "car" if f < 5 else "truck", 0, 50, still(400)))
    (v,) = vehicles(data)
    assert v["cls"] == "car" and v["check"] == {"kind": "type", "seen": "truck"}


def test_a_vehicle_seen_for_under_half_a_second_is_flagged():
    data = frames(("1", "car", 10, 12, still(400)))
    assert vehicles(data)[0]["check"] == {"kind": "brief"}


def test_a_gap_in_a_track_is_kept_as_a_gap():
    data = frames(("1", "car", 0, 5, still(400)))
    data["frames"][8]["tracks"].append({"id": "1", "cls": "car", "box": [400, 200, 500, 260]})
    (v,) = vehicles(data)
    assert v["to"] == 8 and v["boxes"][6] is None and v["boxes"][8] == [400, 200, 100, 60]


def test_an_empty_road_has_an_empty_log():
    assert vehicles(frames(n=3)) == []


def test_a_moving_vehicle_that_comes_back_further_along_is_a_possible_repeat():
    data = frames(("1", "car", 0, 20, lambda f: [100 + 12 * f, 200, 200 + 12 * f, 260]), ("2", "car", 30, 50, lambda f: [100 + 12 * f, 200, 200 + 12 * f, 260]))
    assert vehicles(data)[1]["check"] == {"kind": "repeat", "of": "1"}


def test_two_boxes_on_one_vehicle_are_flagged():
    data = frames(("1", "car", 0, 50, still(400)), ("2", "car", 10, 40, still(408)))
    assert [v["check"] for v in vehicles(data)] == [None, {"kind": "repeat", "of": "1"}]


def test_a_position_the_tracker_only_predicted_is_not_a_sighting():
    data = frames(("1", "car", 0, 20, still(400)))
    for f in range(11, 21):
        data["frames"][f]["tracks"][0]["seen"] = False
    (v,) = vehicles(data)
    assert v["to"] == 10 and len(v["boxes"]) == 11
