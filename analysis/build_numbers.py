"""Rebuild the numbers behind the Routes, Motion and Opponent sheet pages from public nflverse data.

Downloads what it needs into data/ (about 400 MB the first time), then writes JSON to out/.
Usage: python analysis/build_numbers.py
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "out"
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
SEASON = 2026            # current season for motion, blitz and targets
COVER_SEASON = 2025      # latest season with charted coverages and routes

ROUTES = {"GO": "Go", "POST": "Post", "CORNER": "Corner", "IN": "In", "IN/DIG": "In", "OUT": "Out", "DEEP OUT": "Out",
          "QUICK OUT": "Out", "HITCH": "Hitch", "HITCH/CURL": "Hitch", "SLANT": "Slant", "CROSS": "Cross",
          "SHALLOW CROSS/DRAG": "Cross", "FLAT": "Flat"}
TEAM_ROUTES = ["GO", "POST", "CORNER", "IN/DIG", "DEEP OUT", "QUICK OUT", "HITCH/CURL", "SLANT", "SHALLOW CROSS/DRAG"]
# 1 = man, 2 = Cover 3, 3 = two deep
FAMILY = {"COVER_0": 1, "COVER_1": 1, "COVER_3": 2, "COVER_2": 3, "COVER_4": 3, "COVER_6": 3, "COVER_9": 3}
TEAM_COVERAGE = {"COVER_0": 0, "COVER_1": 0, "2_MAN": 0, "COVER_3": 1, "COVER_2": 2, "COVER_4": 3, "COVER_6": 4, "COVER_9": 4}


def fetch(path):
    DATA.mkdir(exist_ok=True)
    local = DATA / path.split("/")[-1]
    if not local.exists():
        print("downloading", local.name)
        urllib.request.urlretrieve(BASE + path, local)
    return pd.read_csv(local, low_memory=False)


def half_up(v):
    return int(np.floor(v + 0.5))


def dropbacks(year):
    part = fetch(f"pbp_participation/pbp_participation_{year}.csv").rename(columns={"nflverse_game_id": "game_id"})
    p = fetch(f"pbp/play_by_play_{year}.csv.gz")
    p = p[(p.season_type == "REG") & (p.qb_dropback == 1) & (p.two_point_attempt != 1)]
    cols = ["game_id", "play_id", "posteam", "defteam", "down", "yardline_100", "complete_pass", "yards_gained", "receiver_player_id"]
    return p[cols].merge(part[["game_id", "play_id", "route", "defense_coverage_type"]], on=["game_id", "play_id"],
                         how="left").assign(season=year)


def route_table():
    """Completion rate and yards per throw for each route: all coverages, man, Cover 3, two deep (2018-22, WR and TE)."""
    d = pd.concat([dropbacks(y) for y in range(2018, 2023)])
    pos = fetch("players/players.csv").drop_duplicates("gsis_id").set_index("gsis_id").position
    d["r"], d["c"] = d.route.map(ROUTES), d.defense_coverage_type.map(FAMILY)
    d = d[d.r.notna() & d.c.notna() & (d.yardline_100 > 20) & d.receiver_player_id.map(pos).isin(["WR", "TE"])]
    row = lambda k: [half_up(100 * k.complete_pass.mean()), round(k.yards_gained.mean() + 1e-9, 1), len(k)]
    return {r: [row(t)] + [row(t[t.c == j]) for j in (1, 2, 3)] for r, t in d.groupby("r")}


def team_coverages():
    """Per team: [coverages played by downs, routes thrown at them, coverages faced by downs, routes they threw]."""
    d = dropbacks(COVER_SEASON)
    d["cv"], d["ri"] = d.defense_coverage_type.map(TEAM_COVERAGE), d.route.map({r: i for i, r in enumerate(TEAM_ROUTES)})

    def enc(q):
        downs = [q.down > 0, q.down < 3, q.down == 3]
        return [[[int((q[m].cv == j).sum()) for j in range(5)] for m in downs],
                [[int((q.ri == j).sum()), int(q[q.ri == j].complete_pass.sum()), int(q[q.ri == j].yards_gained.sum())]
                 for j in range(9)]]
    return {t: enc(d[d.defteam == t]) + enc(d[d.posteam == t]) for t in sorted(d.defteam.dropna().unique())}


def plays(year):
    f = fetch(f"ftn_charting/ftn_charting_{year}.csv").rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}).drop(columns=["season", "week"])
    p = fetch(f"pbp/play_by_play_{year}.csv.gz")
    p = p[(p.season_type == "REG") & ((p["pass"] == 1) | (p["rush"] == 1)) & (p.two_point_attempt != 1) & (p.qb_kneel != 1)
          & (p.qb_spike != 1) & p.down.notna() & p.epa.notna()]
    d = p.merge(f, on=["game_id", "play_id"], how="left")
    d = d[d.is_motion.notna()].copy()
    for c in ("is_motion", "is_play_action", "is_screen_pass", "is_rpo", "is_no_huddle"):
        d[c] = d[c].astype(float)
    d["under"] = (d.qb_location == "U") * 1.0
    d["look"] = (d.under * 2 + d.is_motion).astype(int)      # 0 gun, 1 gun + motion, 2 under, 3 under + motion
    d["blitz"], d["box8"] = (d.n_pass_rushers >= 5) * 1.0, (d.n_defense_box >= 8) * 1.0
    return d


def neutral(d):
    return (d.down < 3) & d.wp.between(.1, .9) & (d.half_seconds_remaining > 120)


def count(d, side, team, mask, col):
    q = d[mask & (d[side] == team)]
    return [int(q[col].sum()), len(q)]


def motion_table(now, last):
    def looks(d, t):
        q = d[neutral(d) & (d.posteam == t)]
        return [[int(q[q.look == j]["pass"].sum()), int((q.look == j).sum())] for j in range(4)]

    def play_action(q):
        a, b = q[q.is_play_action == 1], q[q.is_play_action == 0]
        return [len(a), int(a.yards_gained.sum()), len(b), int(b.yards_gained.sum())]
    e = now[(now["pass"] == 1) & (now.down < 3) & (now.is_screen_pass == 0)]
    return {t: [looks(now, t), looks(last, t), count(now, "posteam", t, now.down > 0, "is_motion"),
                play_action(e[e.posteam == t]), play_action(e[e.defteam == t])] for t in sorted(now.posteam.unique())}


def sheet_table(now, last):
    name = fetch("players/players.csv").drop_duplicates("gsis_id").set_index("gsis_id").display_name

    def habits(d, t):
        ne, db = neutral(d), d["pass"] == 1
        rush = db & (d.is_screen_pass == 0) & d.n_pass_rushers.between(2, 11)
        off = [(ne, "pass"), (d.down > 0, "is_motion"), (d.down > 0, "under"), (ne, "is_no_huddle"), (d.down > 0, "is_rpo"),
               (db, "is_screen_pass")]
        dfn = [(rush & (d.down < 3), "blitz"), (rush & (d.down == 3) & (d.ydstogo >= 7), "blitz"), (ne, "box8")]
        return [count(d, "posteam", t, *x) for x in off], [count(d, "defteam", t, *x) for x in dfn]
    out = {}
    targets = now[now.receiver_player_id.notna() & (now.pass_attempt == 1)]
    runs = now[(now.rush == 1) & now.rusher_player_id.notna()]
    for t in sorted(now.posteam.unique()):
        (o, f), (o1, f1) = habits(now, t), habits(last, t)
        x, u = targets[targets.posteam == t], runs[runs.posteam == t]
        k = x.groupby("receiver_player_id").agg(n=("epa", "size"), third=("down", lambda s: int((s == 3).sum())),
                                                y=("yards_gained", "sum")).sort_values("n", ascending=False).head(4)
        w = u.groupby("rusher_player_id").agg(n=("epa", "size"), y=("yards_gained", "sum")).sort_values("n", ascending=False).head(2)
        out[t] = [o, o1, f, f1, [[name.get(i, i), int(r.n), int(r.third), int(r.y)] for i, r in k.iterrows()],
                  [len(x), int((x.down == 3).sum())], [[name.get(i, i), int(r.n), int(r.y)] for i, r in w.iterrows()]]
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    now, last = plays(SEASON), plays(SEASON - 1)
    for file, table in (("routes", route_table()), ("team_coverages", team_coverages()),
                        ("motion", motion_table(now, last)), ("opponent_sheet", sheet_table(now, last))):
        (OUT / f"{file}.json").write_text(json.dumps(table, separators=(",", ":"), ensure_ascii=False))
        print("wrote", file)
