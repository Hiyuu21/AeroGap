import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from load import load_train_val_test
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

train, val, test = load_train_val_test()
series = pd.concat([train, val]).asfreq("h")
day = pd.Timedelta(hours=24)

ORDER = (3,0,0)
SEASONAL = (1,0,0,24)
TREND = "c"

fit = SARIMAX(train.asfreq("h"), order=ORDER, seasonal_order=SEASONAL, trend=TREND).fit(disp=False)
threshold = train.quantile(0.9)


# start one day early so 1 Jan 2013 also gets a 24-hour forecast
start = val.index[0] - day
state = fit.apply(series[series.index < start])
preds = {1: {}, 24: {}}

for t in series.loc[start:].index:
    state = state.extend(series.loc[t:t])
    f = state.forecast(24)
    preds[1][t + pd.Timedelta(hours=1)] = f.iloc[0]
    preds[24][t + pd.Timedelta(hours=24)] = f.iloc[23]

print("Order: ", ORDER, SEASONAL)
for h in [1,24]:
    p = pd.Series(preds[h]).reindex(val.index)
    valid = val.notna()
    high = valid & (val > threshold)
    mae = mean_absolute_error(val[valid], p[valid])
    rmse = root_mean_squared_error(val[valid], p[valid])
    print(f"{h}h  MAE: {mae:.2f}  RMSE: {rmse:.2f}")

    high_mae = mean_absolute_error(val[high], p[high])
    print(f"{h}h  high-PM2.5 MAE: {high_mae:.2f}  hours: {high.sum()}")
    bias = (p[high] - val[high]).mean()
    print(f"{h}h  high bias: {bias:.2f}\n")