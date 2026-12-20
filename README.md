# Portfolio

Source for https://kawlows.github.io/ds-portfolio/

```
pip install -r requirements.txt
python build.py
python -m http.server --directory _site
```

`build.py` turns the lab notebooks, the blog post and the files in `pages/` into a static site, then checks that every internal link works. Pushing to `main` publishes it.

`data/make_forecasts.py` recomputes the milk forecasts (needs pandas and statsmodels) and checks them against the scores in the coursework notebook.

`tekken/` is the Tekken 8 match analysis, with its own README.

The font is [Archivo](https://github.com/Omnibus-Type/Archivo), under the SIL Open Font License.
