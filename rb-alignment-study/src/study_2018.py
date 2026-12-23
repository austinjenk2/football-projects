"""2018 season, weeks 1-17 (NFL Big Data Bowl 2021).

There are no blocking labels here, and a blank route is not the same as a block. So route or block is
estimated from how the back moved after the snap (see movement.py). "route" is that probability.

Usage: python src/study_2018.py path/to/nfl-big-data-bowl-2021.zip
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

from common import KEYS, add_buckets, flip_field, report
from movement import END_EVENTS, MAX_FRAMES, route_probability

COLS = KEYS + ["x", "y", "event", "nflId", "displayName", "position", "frameId", "team",
               "playDirection", "route"]


def load_snaps(z):
    frames = []
    for week in range(1, 18):
        t = pd.read_csv(z.open(f"week{week}.csv"), usecols=COLS,
                        dtype={c: "category" for c in ("event", "position", "team", "route", "playDirection")})
        first = t[t["event"] == "ball_snap"].groupby(KEYS)["frameId"].min().rename("snap").reset_index()
        end = t[t["event"].isin(END_EVENTS)].groupby(KEYS)["frameId"].min().rename("end")
        t = t[(t["team"] == "football") | t["position"].isin(["QB", "RB", "HB", "FB"])]
        t = t.merge(first, on=KEYS).join(end, on=KEYS)
        t["end"] = t["end"].fillna(t["snap"] + MAX_FRAMES).clip(upper=t["snap"] + MAX_FRAMES)
        t = flip_field(t, [("x", "y")])
        who = KEYS + ["displayName"]
        far = t[t["frameId"].between(t["snap"], t["end"])].groupby(who)["x"].max().rename("far")
        last = t[t["frameId"] == t["end"]].drop_duplicates(who).set_index(who)[["x", "y"]].add_prefix("e_")
        t = t[t["frameId"] == t["snap"]].join(far, on=who).join(last, on=who).assign(week=week)
        frames.append(t.astype({c: object for c in ("event", "position", "team", "route", "playDirection")}))
    return pd.concat(frames)


def build(z):
    s = load_snaps(z)
    plays = pd.read_csv(z.open("plays.csv"))
    ball = s[s["team"] == "football"].drop_duplicates(KEYS).set_index(KEYS)[["x", "y"]].add_prefix("b_")
    qb = s[s["position"] == "QB"]
    qb = qb[~qb.duplicated(KEYS, keep=False)].set_index(KEYS)[["x", "y"]].add_prefix("q_")
    b = s[s["position"].isin(["RB", "HB", "FB"])].rename(columns={"route": "route_name"})
    b = b.join(ball, on=KEYS).join(qb, on=KEYS).merge(plays, on=KEYS).dropna(subset=["q_x"])
    from_qb = (b["y"] - b["q_y"]).abs()
    b["width"] = (b["y"] - b["b_y"]).abs()
    b["depth"] = b["b_x"] - b["x"]
    b["qb_depth"] = b["b_x"] - b["q_x"]
    b["behind_qb"] = b["q_x"] - b["x"]
    b["end_x"], b["max_x"] = b["e_x"] - b["b_x"], b["far"] - b["b_x"]
    b["moved_y"], b["end_y"] = (b["e_y"] - b["y"]).abs(), (b["e_y"] - b["b_y"]).abs()
    b["route"] = route_probability(b)
    b["in_backfield"] = (from_qb <= 7) & (b["depth"] >= 2)
    b["n_backs"] = b.groupby(KEYS)["in_backfield"].transform("sum")
    keep = (b["in_backfield"] & (b["n_backs"] == 1) & b["position"].isin(["RB", "HB"])
            & b["qb_depth"].between(3, 8)
            & ((b["b_y"] - b["q_y"]).abs() < 1.5)               # drops bad ball readings
            & (from_qb >= 1)                                     # beside the QB, not pistol
            & ~b["playDescription"].str.contains("spike"))
    return add_buckets(b[keep].copy())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with zipfile.ZipFile(sys.argv[1]) as z:
        df = build(z)
    report(df, "2018", df[df["week"] <= 9], df[df["week"] > 9], Path("results"))
