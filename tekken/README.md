# Tekken 8 match analysis

What decides a ranked match: the rating gap, the characters or the matchup? [See the page](https://kawlows.github.io/ds-portfolio/tekken/).

- `collect.py` samples ranked matches from the public [Wavu Wank](https://wank.wavu.wiki/api) API, one request at a time, and drops every player name and ID.
- `characters.py` works out which character each ID stands for.
- `analyse.py` fits and tests the models and writes `data.json`.
- `index.html` is the page. You pick two characters, drag the line to change the rating gap, and watch a fight simulated from the odds.

Run them in that order. You need Python with pandas, pyarrow, SciPy and scikit-learn. The matches themselves (17 MB) aren't in this repository. Running `collect.py` gets a new sample, so the numbers will differ a little.

A fan project, not affiliated with Bandai Namco.
