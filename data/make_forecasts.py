"""Recomputes the milk forecasts from data/milk.csv and writes data/milk_forecast.json.
The asserts check them against the scores in the Group 3 notebook."""
import json, pathlib
import numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing as HoltWinters
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing as StateSpace

here = pathlib.Path(__file__).parent
raw = pd.read_csv(here / "milk.csv")
milk = pd.Series(raw["value"].astype(float).values,
                 index=pd.DatetimeIndex(pd.to_datetime(raw["index"], format="%b %Y"), freq="MS"))
train, test = milk[:-24], milk[-24:]

# The notebook fits each model with a different statsmodels class, so this does too.
forecasts = {
    "add": StateSpace(train, trend=True, seasonal=12).fit(maxiter=100, disp=False).forecast(24),
    "mul": HoltWinters(train, trend="add", seasonal="mul", seasonal_periods=12,
                       initialization_method="estimated").fit().forecast(24),
}
rmse = {k: float(np.sqrt(np.mean((test - f) ** 2))) for k, f in forecasts.items()}
print(rmse)
assert abs(rmse["add"] - 12.79) < 0.01 and abs(rmse["mul"] - 19.69) < 0.01, rmse
(here / "milk_forecast.json").write_text(json.dumps({
    "x": [d.strftime("%b %Y") for d in test.index],
    "actual": test.round(1).tolist(),
    **{k: f.round(1).tolist() for k, f in forecasts.items()}}))
