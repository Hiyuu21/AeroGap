import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from pmdarima import auto_arima

from load import load_train_val_test

REPORTS = Path("./reports")
REPORTS.mkdir(exist_ok=True)


def main():
    with (REPORTS / "auto_sarima.result.txt").open("w", encoding="utf-8") as report:
        def log(*a):
            s = " ".join(str(x) for x in a)
            print(s)
            report.write(s + "\n")
            report.flush()

        train, val, _ = load_train_val_test()

        y_train = train.interpolate(limit_area="inside")
        y_train = y_train.ffill().bfill()

        log("Training rows:", len(y_train))
        log("Val rows:", len(val))
        log("Missing values used for training:", y_train.isna().sum())

        start = time.perf_counter()
        trace_output = StringIO()
        try:
            with redirect_stdout(trace_output):
                seasonal_model = auto_arima(
                    y_train,
                    start_p=0,
                    start_q=0,
                    max_p=3,
                    max_q=3,
                    d=0,
                    seasonal=True,
                    m=24,
                    start_P=0,
                    start_Q=0,
                    max_P=1,
                    max_Q=1,
                    D=0,
                    max_order=5,
                    stepwise=True,
                    information_criterion="aicc",
                    trace=True,
                    error_action="ignore",
                    suppress_warnings=True,
                    n_jobs=1,
                )
        finally:
            for line in trace_output.getvalue().splitlines():
                log(line)
        elapsed = time.perf_counter() - start

        log("\nSelected model:")
        log(seasonal_model.order)
        log(seasonal_model.seasonal_order)
        log(seasonal_model.summary())
        log(f"Training time: {elapsed:.2f} seconds")

        forecast = seasonal_model.predict(n_periods=len(val))

        # Evaluate only where the true PM2.5 value is available.
        valid = val.notna()

        mae = mean_absolute_error(val[valid], forecast[valid])
        rmse = root_mean_squared_error(val[valid], forecast[valid])

        log(f"\nMAE: {mae:.2f}")
        log(f"RMSE: {rmse:.2f}")


if __name__ == "__main__":
    main()
