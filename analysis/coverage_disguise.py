"""How often does a defense's pre-snap look match the coverage it plays? 2021 season, weeks 1-8.

Coverages are graded from film by PFF in the NFL Big Data Bowl 2023 data (not included here).
"The look" is a logistic model's read of one deep or two deep from where the four deepest defensive
backs stood at the snap. Every play is scored by a model that never saw its week.

Usage: python analysis/coverage_disguise.py path/to/nfl-big-data-bowl-2023/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["gameId", "playId"]
TWO_DEEP = {"Cover-0": 0, "Cover-1": 0, "Cover-3": 0, "Cover-2": 1, "2-Man": 1, "Quarters": 1, "Cover-6": 1}


def load(folder):
    plays = pd.read_csv(folder / "plays.csv")
    pos = pd.read_csv(folder / "players.csv", usecols=["nflId", "officialPosition"])
    backs = pos[pos.officialPosition.isin(["CB", "SS", "FS", "DB", "S"])]
    rows = []
    for week in range(1, 9):
        t = pd.read_csv(folder / f"week{week}.csv", usecols=KEYS + ["nflId", "frameId", "x", "y", "event", "playDirection", "team"])
        sign = np.where(t.playDirection == "right", 1, -1)
        t["x"], t["y"] = t.x * sign, t.y * sign
        snap = t[t.event.isin(["ball_snap", "autoevent_ballsnap"])].groupby(KEYS).frameId.min().rename("snap")
        t = t.join(snap, on=KEYS, how="inner")
        t = t[t.frameId == t.snap]
        ball = t[t.team == "football"].drop_duplicates(KEYS).set_index(KEYS)[["x", "y"]].add_prefix("b")
        d = t.merge(backs, on="nflId").join(ball, on=KEYS, how="inner")
        d["d"], d["l"] = d.x - d.bx, d.y - d.by
        d = d.sort_values("d", ascending=False)
        d["r"] = d.groupby(KEYS).cumcount()
        wide = d[d.r < 4].pivot_table(index=KEYS, columns="r", values=["d", "l"])
        wide.columns = [f"{a}{b}" for a, b in wide.columns]
        rows.append(wide.reset_index().assign(week=week))
    m = pd.concat(rows).merge(plays, on=KEYS)
    m["to_goal"] = np.where(m.yardlineSide == m.possessionTeam, 100 - m.yardlineNumber, m.yardlineNumber)
    m["two"] = m.pff_passCoverage.map(TWO_DEEP)
    return m[m.two.notna() & (m.to_goal > 20)].reset_index(drop=True)


def features(m):
    a = m[[f"d{i}" for i in range(4)]].fillna(0).clip(0, 30).to_numpy() / 10
    l = m[[f"l{i}" for i in range(4)]].fillna(0).clip(-25, 25).to_numpy() / 10
    two = np.sort(np.abs(l[:, :2]), 1)
    gap = a[:, 0] - a[:, 1]
    return np.column_stack([np.ones(len(m)), a[:, 0], a[:, 1], a[:, 2], gap, a[:, 1] - a[:, 2], gap ** 2, two[:, 0], two[:, 1],
                            two[:, 0] ** 2, two[:, 1] ** 2, np.abs(l[:, 2]), np.abs(l[:, 0] - l[:, 1]),
                            (l[:, 0] * l[:, 1] < 0) * 1.0, np.abs(l[:, 0] + l[:, 1]), two[:, 0] * gap, (a[:, 1] > .9) * 1.0])


def fit(x, y, ridge=0.3):
    b = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(b)), x.T @ (y - p) - ridge * b)
    return b


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    m = load(Path(sys.argv[1]))
    x, y, p = features(m), m.two.to_numpy(), np.zeros(len(m))
    for w in m.week.unique():
        out = (m.week == w).to_numpy()
        p[out] = 1 / (1 + np.exp(-x[out] @ fit(x[~out], y[~out])))
    m["wrong"] = ((p > .5) != (y == 1)) * 1
    print(f"{len(m):,} plays. The look was wrong {m.wrong.mean():.0%} of the time.")
    print((100 * m.groupby("defensiveTeam").wrong.mean()).round().astype(int).sort_values(ascending=False).to_string())
