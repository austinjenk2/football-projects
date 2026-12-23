"""Measure a back's alignment from one pre-snap image (broadcast or All-22).

Read pixel positions off the image, put them in a JSON file and run:
    python src/measure_screenshot.py play.json

Field coordinates are in yards. x grows toward the offense's goal. y = 0 is the near hash.
College: far hash y = 13.33, far sideline y = 33.33. NFL: far hash y = 6.17.
Give at least 4 field points that are not all on one line; 8 or more is better.
Use the point where each foot meets the grass. See example_play.json.
"""
import json
import sys

import numpy as np


def fit_homography(points):
    rows = []
    for px, py, x, y in points:
        px, py, x, y = px / 1000, py / 1000, x / 10, y / 10
        rows.append([px, py, 1, 0, 0, 0, -x * px, -x * py, -x])
        rows.append([0, 0, 0, px, py, 1, -y * px, -y * py, -y])
    return np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)


def to_field(h, p):
    v = h @ np.array([p[0] / 1000, p[1] / 1000, 1])
    return v[:2] / v[2] * 10


def measure(play):
    h = fit_homography(play["field_points"])
    error = max(np.hypot(*(to_field(h, (a, b)) - [x, y])) for a, b, x, y in play["field_points"])
    ball = to_field(h, play["ball"])
    qb = np.mean([to_field(h, p) for p in play["qb_feet"]], axis=0)
    back = np.mean([to_field(h, p) for p in play["back_feet"]], axis=0)
    return {"width_from_qb": abs(back[1] - qb[1]), "width_from_ball": abs(back[1] - ball[1]),
            "behind_qb": qb[0] - back[0], "qb_depth": ball[0] - qb[0], "worst_field_point_error": error}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        for name, value in measure(json.load(f)).items():
            print(f"{name:>24}: {value:.2f} yds")
