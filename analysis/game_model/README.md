# Game model

Run in this folder, in this order. `prep.py` expects nflverse `pbp_YYYY.csv.gz` files (2018 to 2026) in `data/`.

1. `prep.py` loads the plays and finds the next score in each half.
2. `train.py` fits expected points: a small neural net that predicts the next score.
3. `dp.py` builds the late game from real drives, for exact score margins and two-point tries.
4. `fit_win_prob.py` fits win probability and compares it with the public nflverse model. It trains on 2018-24 and tests on 2025-26.
5. `test_epa_so_far.py` checks whether EPA so far adds anything beyond the score, time and spread. It didn't.
6. `dec.py` fits field goals, punts and conversions, and writes `model.json`.

`engine.js` is the browser version. It gives the same numbers as the Python model.
