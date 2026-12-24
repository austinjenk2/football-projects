# Game model

Working scripts, kept as they ran. They read nflverse files from `d/` (`pbp_YYYY.csv.gz`, `inj_`, `ros_`, `dc_`, `sn_`, `ps_`, `games.csv`).

**In-game chance to win**
1. `prep.py` builds the plays, 2006 to 2026. `exp.py` fits expected points.
2. `dp.py` plays the end of games out drive by drive. `ot.py` does overtime, with each season's rules.
3. `fin2.py` and `fin3.py` train through 2024. `score.py` is the held-out test on 2025 and 2026.
4. `ship.py` and `fin3.py` retrain on every season. `exportm.py` writes `model.json` for the browser.

The model learned partly from nflverse's published win probabilities (`vegas_wp`), then adds backup quarterbacks and expected scoring. On held-out games it tied that model.

**This week's games**
1. `tm.py` rates teams and quarterbacks. `inj.py` measures what players out cost. `qbv.py` checks quarterback changes.
2. `proj.py` projects players and tests them against a last-5-games average.
3. `week.py` writes `site/g/week.json`. `sim.js` plays the games.

**Replays:** `replay.py` writes one file per week to `site/g/`.
