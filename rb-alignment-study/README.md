# Is the back's alignment tipping the play?

Does where a running back lines up in shotgun show whether he will run a route or stay in to block?
This project tests that on 16,966 pass plays from two NFL seasons of player tracking data.

![Route rate by alignment, 2021](results/route_rate_2021.png)

## What it found

| Width from the center or ball | Ran a route, 2021 (weeks 1-8) | Ran a route, 2018 (weeks 1-17) |
|---|---|---|
| Tight (under 2.1 yds) | 70% | 66% |
| Middle (2.1 to 2.8) | 79% | 76% |
| Wide (2.8 or more) | 88% | 88% |

- **The wide-versus-tight gap appears in both seasons.** In 2021 PFF graded routes and blocks from film. In 2018 they are estimated from how the back moved.
- **Some teams show it far more than others.** The average gap in 2018 was 14 points, from 27 (Patriots) to 0 (Vikings). Here "wide" and "tight" are split at the league median.
- **Team tells partly last.** As a group, the eight biggest gaps in weeks 1-9 were 21 points, then 17 in weeks 10-17. The eight smallest went from 4 to 8.

## Limits

- **Team results are a lead, not a ranking.** A team's exact gap moves around a lot from one half of a season to the next.
- **Pass plays only.** This does not separate run from pass.
- **2018 has no blocking labels.** A blank route is not the same as a block (it is blank on every sack), so `src/movement.py` estimates it. On held-out 2021 weeks it was right on 93% of plays and caught 80% of blocks.
- **NFL only.** College offenses line up differently and need their own test.

## Run it

The data is not included. Join each competition on Kaggle, accept its rules and download the zip:

- [NFL Big Data Bowl 2023](https://www.kaggle.com/competitions/nfl-big-data-bowl-2023) for the 2021 season
- [NFL Big Data Bowl 2021](https://www.kaggle.com/competitions/nfl-big-data-bowl-2021) for the 2018 season

```
pip install -r requirements.txt
python src/study_2021.py path/to/nfl-big-data-bowl-2023.zip
python src/study_2018.py path/to/nfl-big-data-bowl-2021.zip
python src/check_movement.py path/to/nfl-big-data-bowl-2023.zip   # tests the movement model
```

Each script takes a few minutes or less. The two study scripts write their tables to `results/`.

## Measuring from a screenshot

`src/measure_screenshot.py` turns one pre-snap image into yards, using the yard lines and hash marks:

```
python src/measure_screenshot.py src/example_play.json
```

It reports how wide and how deep the back is. The pixel positions are read off the image by hand.

## Credits

Tracking data: NFL Next Gen Stats. Blocking and route labels for 2021: PFF. Built with AI coding tools.
