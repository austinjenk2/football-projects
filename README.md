# Football projects

NFL studies built to answer one question: **what does this week's opponent do that others don't?**

The site is one page, `site/index.html`. Open it in a browser and it runs with no setup.

| Page | What it answers | Data |
|---|---|---|
| Game model | Every NFL game since 2016 with each team's chance to win after every play, this week's games simulated with injuries, and 4th down calls | Trained on 2006–26, tested on 2025–26 before the final training |
| Opponent sheet | A one-page scouting sheet and game plan notes for any of the 32 teams | 2026 play-by-play and charting, 2025 coverages |
| Self-scout | What an offense gives away by down, distance and look, and how often a defense could guess run or pass | 2022–26 play-by-play and charting |
| Charting | Tap-to-chart tool for any game. Works out the next down and spot, saves to CSV and fills in the self-scout sheet | Your own plays, kept in your browser |
| Motion | Does the look give away run or pass? | 2025 and 2026 |
| Routes | Which routes work against each coverage? | 2018 to 2025 |
| Coverage | Does a defense play the coverage it shows? | 2021, weeks 1 to 8 |
| Blitzing tendencies | Who blitzes, when, and does it work? | 2018 |
| RB alignment | Does the back's spot tip his job? | 2018, checked on 2021 |

## Code

- `analysis/build_numbers.py` rebuilds every number on the Opponent sheet, Motion and Routes pages from public data, except the player-spacing numbers, which come from 2018 tracking.
- `analysis/self_scout.py` builds the Self-scout page's plays and prints the checks quoted on it.
- `analysis/coverage_disguise.py` runs the coverage study.
- `rb-alignment-study/` is the running back study, with its own README.

```
pip install pandas numpy
python analysis/build_numbers.py
python analysis/self_scout.py
python analysis/coverage_disguise.py path/to/nfl-big-data-bowl-2023/
```

## How the numbers are kept honest

- A difference is only marked "clear" when it is at least 2.5 standard errors from the rest of the league.
- Habits that didn't repeat from one half of the season to the other were left off the opponent sheet.
- These are leads to check on film, not calls.

## Data and credits

Play-by-play, participation and charting come from [nflverse](https://github.com/nflverse/nflverse-data). Charting is by FTN Data, licensed CC BY-SA 4.0. Player tracking is from the NFL Big Data Bowl on Kaggle. No tracking data is included here, so join those competitions to download it.

Built by Austin Jenkins with AI coding tools.
