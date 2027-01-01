import pandas as pd

def load(csv_path="./data/benchmark/PRSA_data_2010.1.1-2014.12.31.csv"):
    df = pd.read_csv(csv_path)
    df = df.rename(columns={'pm2.5':'pm25'})
    df['ts']=pd.to_datetime(df[['year','month','day','hour']])
    return df.set_index('ts').sort_index().drop(columns=['No'], errors='ignore')


def load_train_val_test(csv_path="./data/benchmark/PRSA_data_2010.1.1-2014.12.31.csv"):
    pm25 = load(csv_path)["pm25"]
    train = pm25.loc['2012']
    val = pm25.loc['2013']
    test = pm25.loc['2014']
    return train, val, test


def get_xy():
    df = load(csv_path="./data/benchmark/PRSA_data_2010.1.1-2014.12.31.csv")
    return df.drop(columns=['pm25','year','month','day','hour']), df['pm25']

if __name__ == "__main__":
    df = load()
    X,y = get_xy()
    print(f"Loaded X: {X.shape}, y: {y.shape}")
    print(X.columns.tolist())
    print(X.index[:3], X.index.is_monotonic_increasing)   # should be a DatetimeIndex, 2010-01-01 00:00 first
    print(y.isna().sum(), round(y.isna().mean() * 100, 2))
    print(X.dtypes)

    print("\n\nNaive random walk test.")
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    train, val, test = load_train_val_test()
    train = pd.concat([train, val])
    last_observed = train.dropna().iloc[-1]
    forecast = [last_observed] * len(test)
    valid=test.notna()
    actual = test[valid]
    mae = mean_absolute_error(actual, [forecast[i] for i in range(len(test)) if valid.iloc[i]])
    rmse = root_mean_squared_error(actual, [forecast[i] for i in range(len(test)) if valid.iloc[i]])
    print(f"Last observed training value: {last_observed:.2f}")
    print(f"Evaluated test hours: {valid.sum()}")
    print(f"Naive random walk MAE: {mae:.2f}")
    print(f"Naive random walk RMSE: {rmse:.2f}")

    print("\n\nSeasonal naive random walk test.")
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error
    train, val, test = load_train_val_test()
    train = pd.concat([train, val])
    last_day = train.tail(24).copy()
    if last_day.isna().any():
        last_day = last_day.interpolate(limit_area="inside").ffill().bfill()

    forecast_values = last_day.to_numpy().tolist()
    forecast_values = (forecast_values * ((len(test) // 24) +1))[:len(test)]

    forecast = pd.Series(forecast_values, index=test.index)
    valid = test.notna()

    mae = mean_absolute_error(test[valid], forecast[valid])
    rmse = root_mean_squared_error(test[valid], forecast[valid])

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Observed test hours scored: {valid.sum()}")
    print(f"Seasonal-naive MAE: {mae:.2f}")
    print(f"Seasonal-naive RMSE: {rmse:.2f}")