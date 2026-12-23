"""Estimate whether a back ran a route or stayed in, from how he moved after the snap.

The 2018 data lists routes but does not label blocks, and it leaves the route blank on sacks and
on many late releases. So a blank route is not the same as a block. This model was fit on 2021 plays
where PFF graded each block from film. check_movement.py refits it and tests it on held-out weeks.
"""
import numpy as np

MAX_FRAMES = 30   # look at the first 3 seconds, or until the throw or sack
END_EVENTS = ["pass_forward", "autoevent_passforward", "pass_shovel", "qb_sack", "qb_strip_sack", "pass_tipped"]
COEF = np.array([3.05449, 4.02945, -2.4806, 0.29382, 0.34619, 2.29025, -1.55663,
                 -0.00757, -0.36119, -1.54845, 0.53972])


def features(d):
    """end_x: depth past the ball at the end. max_x: farthest past the ball.
    moved_y: sideways distance from his own spot. end_y: sideways distance from the ball."""
    e = d["end_x"].clip(-10, 10).to_numpy(float)
    f = d["max_x"].clip(-10, 10).to_numpy(float)
    m = d["moved_y"].clip(upper=15).to_numpy(float)
    o = d["end_y"].clip(upper=15).to_numpy(float)
    return np.c_[np.ones(len(d)), e, f, m, o, e * e / 10, f * f / 10, m * m / 10, o * o / 10, e * o / 10, m * e / 10]


def fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-4 * np.eye(len(b)), X.T @ (y - p))
    return b


def route_probability(d, coef=COEF):
    return 1 / (1 + np.exp(-features(d) @ coef))
