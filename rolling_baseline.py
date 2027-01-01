import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from load import load_train_val_test


train, val, test = load_train_val_test()

# keep historical observations available before each forecast
series = pd.concat([train, val, test]).sort_index()

for h in [1, 24]:
    # St time t, predict the value at t+h using the latest observed value
    prediction = series.ffill() # use most recent value to forecast the next value
    target = series.shift(-h) # aligns each forecast origin with its future target

    # score forecasts whose targets fall in 2013
    target_time = series.index + pd.Timedelta(hours=h)
    valid = (
        (target_time >= val.index[0])
        & (target_time <= val.index[-1])
        & target.notna()
        & prediction.notna()
    )
    threshold = train.quantile(0.9)
    high = valid & (target > threshold)

    mae = mean_absolute_error(target[valid], prediction[valid])
    rmse = root_mean_squared_error(target[valid], prediction[valid])

    print(f"\nHorizon: {h} hours")
    print(f"Scored hours: {valid.sum()}")
    print(f"MAE: {mae :.2f}")
    print(f"RMSE: {rmse :.2f}")

    high_mae = mean_absolute_error(target[high], prediction[high])
    print(f"high-pm25 MAE: {high_mae:.2f} Scored hours: {high.sum()}")
    bias = (prediction[high] - target[high]).mean()
    print(f"{h}h  high bias: {bias:.2f}")