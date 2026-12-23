"""2021 season, weeks 1-8 (NFL Big Data Bowl 2023). PFF labels say who ran a route or blocked.

Usage: python src/study_2021.py path/to/nfl-big-data-bowl-2023.zip
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

from common import KEYS, add_buckets, flip_field, report

BACKFIELD = ("HB", "FB")


def load_snaps(z):
    scout = pd.read_csv(z.open("pffScoutingData.csv"),
                        usecols=KEYS + ["nflId", "pff_role", "pff_positionLinedUp"])
    players = pd.read_csv(z.open("players.csv"), usecols=["nflId", "officialPosition", "displayName"])
    frames = []
    for week in range(1, 9):
        t = pd.read_csv(z.open(f"week{week}.csv"),
                        usecols=KEYS + ["nflId", "frameId", "playDirection", "x", "y", "event"])
        snap = t[t["event"] == "ball_snap"].groupby(KEYS)["frameId"].min()
        auto = t[t["event"] == "autoevent_ballsnap"].groupby(KEYS)["frameId"].min()
        first = snap.combine_first(auto).rename("frameId").reset_index()
        frames.append(t.merge(first, on=KEYS + ["frameId"]).assign(week=week))
    s = pd.concat(frames).merge(scout, on=KEYS + ["nflId"]).merge(players, on="nflId", how="left")
    return flip_field(s, [("x", "y")])


def build(z):
    s = load_snaps(z)
    plays = pd.read_csv(z.open("plays.csv"))
    off = s[s["pff_role"].isin(["Pass", "Pass Block", "Pass Route"])]

    def one(mask, prefix):
        return off[mask].drop_duplicates(KEYS).set_index(KEYS)[["x", "y"]].add_prefix(prefix)

    center = one(off["pff_positionLinedUp"] == "C", "c_")
    qb = one(off["pff_role"] == "Pass", "q_")
    b = off[off["pff_positionLinedUp"].astype(str).str.startswith(BACKFIELD) & (off["pff_role"] != "Pass")]
    b = b.assign(n_backs=b.groupby(KEYS)["nflId"].transform("size"))
    b = b.join(center, on=KEYS).join(qb, on=KEYS).merge(plays, on=KEYS)
    b["width"] = (b["y"] - b["c_y"]).abs()
    b["depth"] = b["c_x"] - b["x"]
    b["qb_depth"] = b["c_x"] - b["q_x"]
    b["behind_qb"] = b["depth"] - b["qb_depth"]
    b["route"] = (b["pff_role"] == "Pass Route").astype(int)   # chip-and-release counts as a route
    keep = ((b["n_backs"] == 1) & (b["officialPosition"] == "RB") & (b["qb_depth"] >= 3)
            & b["width"].between(0, 7) & (b["depth"] >= 2)
            & ((b["y"] - b["q_y"]).abs() >= 1)                  # beside the QB, not pistol
            & ~b["playDescription"].str.contains("spike"))
    return add_buckets(b[keep].copy())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with zipfile.ZipFile(sys.argv[1]) as z:
        df = build(z)
    report(df, "2021", df[df["week"] <= 4], df[df["week"] > 4], Path("results"), min_snaps=12)
