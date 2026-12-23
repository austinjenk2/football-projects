"""Fit the movement model on 2021 film grades and test it on weeks it has not seen.

Usage: python src/check_movement.py path/to/nfl-big-data-bowl-2023.zip (or an unzipped folder)
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import KEYS, flip_field
from movement import END_EVENTS, MAX_FRAMES, features, fit

HB = ["HB", "HB-L", "HB-R"]


def build(read):
    scout, plays = read("pffScoutingData.csv"), read("plays.csv")
    rows = []
    for week in range(1, 9):
        t = read(f"week{week}.csv")[KEYS + ["nflId", "frameId", "x", "y", "event", "playDirection", "team"]]
        t = flip_field(t, [("x", "y")])
        snap = t[t["event"].isin(["ball_snap", "autoevent_ballsnap"])].groupby(KEYS)["frameId"].min().rename("snap")
        end = t[t["event"].isin(END_EVENTS)].groupby(KEYS)["frameId"].min().rename("end")
        t = t.join(snap, on=KEYS, how="inner").join(end, on=KEYS)
        t["end"] = t["end"].fillna(t["snap"] + MAX_FRAMES).clip(upper=t["snap"] + MAX_FRAMES)
        at_snap = t[t["frameId"] == t["snap"]].merge(scout[KEYS + ["nflId", "pff_role", "pff_positionLinedUp"]],
                                                     on=KEYS + ["nflId"], how="left")
        ball = at_snap[at_snap["team"] == "football"].drop_duplicates(KEYS).set_index(KEYS)[["x", "y"]].add_prefix("b_")
        qb = at_snap[at_snap["pff_role"] == "Pass"].drop_duplicates(KEYS).set_index(KEYS)[["y"]].add_prefix("q_")
        b = at_snap[at_snap["pff_positionLinedUp"].isin(HB)]
        b = b[~b.duplicated(KEYS, keep=False)].join(ball, on=KEYS).join(qb, on=KEYS)
        b = b.merge(plays[KEYS + ["offenseFormation"]], on=KEYS)
        b = b[(b["offenseFormation"] == "SHOTGUN") & b["pff_role"].isin(["Pass Route", "Pass Block"])
              & ((b["y"] - b["q_y"]).abs() >= 1)]
        m = t[(t["frameId"] >= t["snap"]) & (t["frameId"] <= t["end"])].merge(b[KEYS + ["nflId"]], on=KEYS + ["nflId"])
        far = m.groupby(KEYS)["x"].max().rename("far")
        last = m[m["frameId"] == m["end"]].set_index(KEYS)[["x", "y"]].add_prefix("e_")
        rows.append(b.join(far, on=KEYS).join(last, on=KEYS).assign(week=week))
    d = pd.concat(rows)
    d["end_x"], d["max_x"] = d["e_x"] - d["b_x"], d["far"] - d["b_x"]
    d["moved_y"], d["end_y"] = (d["e_y"] - d["y"]).abs(), (d["e_y"] - d["b_y"]).abs()
    d["route"] = (d["pff_role"] == "Pass Route").astype(int)
    d["width"] = (d["y"] - d["b_y"]).abs()
    return d.dropna(subset=["end_x", "max_x", "moved_y", "end_y"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    if src.is_dir():
        d = build(lambda n: pd.read_csv(src / n))
    else:
        with zipfile.ZipFile(src) as z:
            d = build(lambda n: pd.read_csv(z.open(n)))
    X, y, p = features(d), d["route"].to_numpy(), np.zeros(len(d))
    for w in d["week"].unique():
        out = (d["week"] == w).to_numpy()
        p[out] = 1 / (1 + np.exp(-X[out] @ fit(X[~out], y[~out])))
    print(f"{len(d):,} plays. Right on {((p > .5) == y).mean():.1%} of held-out plays; "
          f"caught {(p[y == 0] < .5).mean():.1%} of blocks and {(p[y == 1] > .5).mean():.1%} of routes.")
    b = pd.cut(d["width"], [0, 2.1, 2.8, 99], right=False)
    print(pd.DataFrame({"film": y, "model": p}).groupby(b.to_numpy(), observed=True).mean().round(3))
    print("Coefficients:", fit(X, y).round(5).tolist())
