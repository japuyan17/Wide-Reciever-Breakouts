# NFL Wide Receiver Scouting: Does Breakout Age Translate?

Does the age at which a receiver breaks out in college predict NFL production? Does height matter in college but not in the pros?

## Scouting app

A Streamlit app that turns the model into a tool for evaluating a prospect. Enter his birth date, size and best college season to see:

- Projected NFL receiving yards over 3 seasons
- His chance of reaching 1,500+ yards
- The drafted receiver his profile is closest to, compared head to head
- How the 12 most similar players turned out
- Where he sits among drafted receivers by breakout age

You can also look up any receiver in the dataset.

"Most similar" means closest in breakout age, dominator, height, weight and, if used, draft pick. It does not measure playing style, speed or route running. The 1,500-yard chance comes from a logistic regression that has not been separately validated, so treat it as a rough guide.

## Key findings

- **Earlier breakouts go with more NFL production.** Receivers who broke out before 19 averaged 1,512 yards in their first 3 seasons, against 537 for those who broke out at 21 or later.
- **The link holds after accounting for draft pick**, though it is weaker (-0.20 standardized effect, down from -0.36).
- **Height shows no clear effect** in college or the NFL among drafted receivers.
- **Draft pick is by far the stronger predictor.** Adding college and size features raises out-of-sample R² only from 0.374 to 0.391.

![NFL yards by breakout age](figures/breakout_age.png)

![Height in college and the NFL](figures/height.png)

![Model comparison](figures/model_comparison.png)

## Results

Standardized effects with 95% bootstrap confidence intervals. An interval containing 0 means no clear effect.

| Feature | Outcome | Effect | 95% CI |
|---|---|---|---|
| Breakout age | College dominator | -0.46 | -0.54 to -0.37 |
| Breakout age | NFL yards | -0.36 | -0.44 to -0.28 |
| Breakout age | NFL yards, controlling for pick | -0.20 | -0.27 to -0.12 |
| Height | College dominator | +0.02 | -0.07 to +0.12 |
| Height | NFL yards | +0.01 | -0.08 to +0.10 |
| Height | NFL yards, controlling for pick | +0.00 | -0.06 to +0.07 |

Breakout age and dominator are linked by construction, so the first row is not an independent finding.

The breakout age result does not depend on one cutoff:

| Dominator threshold | Effect on NFL yards, controlling for pick | 95% CI |
|---|---|---|
| 15% | -0.18 | -0.25 to -0.11 |
| 20% | -0.20 | -0.27 to -0.12 |
| 30% | -0.15 | -0.24 to -0.07 |

## Method

- **Sample:** 415 of 445 wide receivers drafted from 2010 to 2023.
- **Dominator rating:** average of a player's share of team receiving yards and receiving touchdowns.
- **Breakout age:** age on September 1 of the first season with a dominator of at least 20%. Players who never broke out are set to 23 and flagged.
- **NFL outcome:** total receiving yards in the first 3 seasons.
- **Model:** ridge regression, validated by holding out one draft class at a time.

## Data

- NFL: [nflreadpy](https://pypi.org/project/nflreadpy/) (nflverse)
- College: [cfbfastR-data](https://github.com/sportsdataverse/cfbfastR-data) play-by-play, 2004 to 2022

## Run it

Install the dependencies:

```bash
pip install nflreadpy pandas pyarrow numpy scikit-learn matplotlib requests streamlit plotly
```

Build the dataset and charts, then start the app:

```bash
python wr_scouting.py
streamlit run app.py
```

The first run downloads about 900 MB of play-by-play data, so it can take a while. No API key is needed. The app reads `wr_dataset.csv`, which the first command creates.

To change the home page photo, add your own image as `hero.jpg` next to `app.py`.

## Project files

| File | Purpose |
|---|---|
| `wr_scouting.py` | Builds the dataset, runs the analysis and saves the charts |
| `app.py` | Scouting app |
| `.streamlit/config.toml` | App colors and text size |
| `figures/` | Charts used in this README |

## Limitations

- These are associations, not proof that breaking out early causes NFL success.
- Only drafted receivers are included, so this cannot say whether height affects getting drafted.
- College players are matched by name and school, which can miss or mismatch players.
- Play-by-play totals can differ slightly from official stats, and small-school coverage is thinner.
- 30 receivers without usable data were dropped. They were drafted later on average, which may bias results.

## Next steps

- Add 2023 to 2025 college data to score recent draft classes.
- Add combine testing, such as 40-yard dash and vertical jump.
- Try per-game outcomes to reduce the effect of injuries.
