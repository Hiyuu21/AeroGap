"""
Checklist covered (numbers in brackets match the printed sections):
 [1] missing % per variable        [2] continuous-gap lengths
 [3] simultaneous missingness      [4] correlation with FUTURE PM2.5
 [5] correlation with PAST PM2.5   [6] do weather / calendar variables help?
 [7] is missingness related to time / weather / pollution level?
 [8] performance in high-PM2.5 episodes vs normal periods
"""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import mean_absolute_error, roc_auc_score
from statsmodels.tsa. stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from load import load, load_train_val_test

OUT = Path("eda_out")
OUT.mkdir(exist_ok=True)
_report = None

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _report.write(s + "\n")


def gap_runs(mask):
    """mask: boolean array, True = missing. Returns (start_idx, length) of each run."""
    s = np.asarray(mask, dtype=int)
    d = np.diff(np.r_[0, s, 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return starts, ends - starts


def stationarity_diagnostics(df):
    """
    Diagnostic analysis only.
    The interpolation is not used for the final forecasting models.
    """

    # Use only training data to avoid looking at the future test period.
    train, val, _ = load_train_val_test()
    train = pd.concat([train, val])

    # Statistical functions cannot process missing values.
    # Interpolate internal gaps only for diagnostic plots and tests.
    y = train.interpolate(limit_area="inside").dropna()

    log("\n[9] STATIONARITY DIAGNOSTICS")
    log(f"Training observations: {len(train)}")
    log(f"Values used after diagnostic interpolation: {len(y)}")

    def run_tests(series, name):
        log(f"\n{name}")

        adf_result = adfuller(series, autolag="AIC", result_object=False)
        adf_stat = adf_result[0]
        adf_pvalue = adf_result[1]

        log(f"ADF statistic = {adf_stat:.3f}")
        log(f"ADF p-value = {adf_pvalue:.4f}")
        if adf_pvalue < 0.05: log("p-value < 0.05: Stationary data.")
        else: log("p-value >= 0.05: Not stationary data. Requires Differencing.")

        try:
            kpss_result = kpss(series, regression="c", nlags="auto", result_object=False)
            kpss_stat = kpss_result[0]
            kpss_pvalue = kpss_result[1]

            log(f"KPSS statistic = {kpss_stat:.3f}")
            log(f"KPSS p-value = {kpss_pvalue:.4f}")
            if kpss_pvalue >= 0.05: log("p-value >= 0.05: Stationary data.")
            else: log("p-value < 0.05: Not stationary data. Requires Differencing.")
        except Exception as exc:
            log(f"KPSS could not be calculated: {type(exc).__name__}")

    # Original series
    run_tests(y, "Original PM2.5 series")

    # First difference: y(t) - y(t-1)
    first_difference = y.diff().dropna()
    run_tests(first_difference, "First-differenced PM2.5 series")

    # Daily seasonal difference: y(t) - y(t-24)
    daily_difference = y.diff(24).dropna()
    run_tests(daily_difference, "Daily seasonal difference, lag 24")

    # ACF and PACF plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    plot_acf(y, lags=168, ax=axes[0, 0])
    axes[0, 0].set_title("ACF: original PM2.5")

    plot_pacf(y, lags=48, method="ywm", ax=axes[0, 1])
    axes[0, 1].set_title("PACF: original PM2.5")

    plot_acf(first_difference, lags=168, ax=axes[1, 0])
    axes[1, 0].set_title("ACF: first difference")

    plot_acf(daily_difference, lags=168, ax=axes[1, 1])
    axes[1, 1].set_title("ACF: daily seasonal difference")

    plt.tight_layout()
    plt.savefig(OUT / "stationarity_diagnostics.png", dpi=130)
    plt.close()

    log(f"\nStationarity plot saved to {OUT / 'stationarity_diagnostics.png'}")


# ------------------------------------------------------------------ main
def main(csv_path):
    global _report
    _report = open(OUT / "report.txt", "w", encoding="utf-8")
    df = load(csv_path)
    df = df.loc[(df.index >= "2012-01-01") & (df.index < "2014-01-01")]
    stationarity_diagnostics(df)
    num = ["pm25", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
    log(f"Rows: {len(df)}  |  {df.index.min()} -> {df.index.max()}")
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    log(f"Regular hourly grid? missing timestamps: {len(full) - len(df)}, "
        f"duplicates: {int(df.index.duplicated().sum())}")

    # [1] missing % per variable
    log("\n[1] MISSING % PER VARIABLE (2012-2013)")
    log((df.isna().mean() * 100).round(2).to_string())
    log("\nPM2.5 missing % per year:")
    log((df["pm25"].isna().groupby(df.index.year).mean() * 100).round(2).to_string())
    # log("\nNOTE: if only pm25 has gaps, any 'missing exogenous variable' experiment must use SYNTHETIC masking of those columns.")

    # [2] continuous gaps in PM2.5
    log("\n[2] CONTINUOUS GAP LENGTHS (PM2.5, hours)")
    miss = df["pm25"].isna().values
    st, ln = gap_runs(miss)
    tot = int(miss.sum())
    if len(ln):
        log(f"gaps: {len(ln)} | median {np.median(ln):.0f} h | p90 {np.percentile(ln, 90):.0f} h "
            f"| longest {ln.max()} h | missing hours total {tot}")
        for lo, hi, lab in [(1, 1, "1 h"), (2, 6, "2-6 h"), (7, 24, "7-24 h"), (25, 10**9, ">24 h")]:
            sel = (ln >= lo) & (ln <= hi)
            log(f"  gaps of {lab:>6}: {int(sel.sum()):4d} gaps = {100 * ln[sel].sum() / tot:5.1f}% of missing hours")
        log("Longest gaps:")
        for i in np.argsort(-ln)[:8]:
            log(f"  {df.index[st[i]]}  ->  {ln[i]} h")
    plt.figure(figsize=(6, 3.5))
    plt.hist(ln, bins=np.logspace(0, np.log10(max(ln.max(), 2)), 25))
    plt.xscale("log"); plt.xlabel("gap length (hours, log)"); plt.ylabel("count")
    plt.title("PM2.5 gap lengths"); plt.tight_layout(); plt.savefig(OUT / "gap_lengths.png", dpi=130)
    plt.close()
    m = df["pm25"].isna().groupby([df.index.year, df.index.month]).mean() * 100
    plt.figure(figsize=(9, 3)); plt.bar(range(len(m)), m.values)
    plt.ylabel("% missing"); plt.xlabel("month index (2012-01 = 0)")
    plt.title("PM2.5 missing % by month"); plt.tight_layout()
    plt.savefig(OUT / "missing_by_month.png", dpi=130); plt.close()

    # [3] simultaneous missingness
    log("\n[3] SIMULTANEOUS MISSINGNESS")
    anym = [c for c in num if df[c].isna().any()]
    if len(anym) <= 1:
        log(f"Only {anym or 'no variable'} has missing values here, so there is no co-missingness "
            "to analyse in the raw file.")
    else:
        mm = df[anym].isna().astype(int)
        log((mm.T @ mm).to_string())

    # [4] correlation with FUTURE PM2.5
    log("\n[4] CORRELATION OF EACH VARIABLE AT TIME t WITH PM2.5 AT t+h (pairs where both observed)")
    X = pd.concat([df[num[1:]], pd.get_dummies(df["cbwd"], prefix="wind").astype(float)], axis=1)
    X["pm25_now"] = df["pm25"]
    rows = {}
    for h in [1, 6, 24]:
        y = df["pm25"].shift(-h)
        rows[f"h={h}"] = X.corrwith(y)
    log(pd.DataFrame(rows).round(3).to_string())

    # [5] lagged correlation with PAST PM2.5
    log("\n[5] AUTOCORRELATION OF PM2.5 (pairs where both observed, no interpolation)")
    lags = [1, 2, 3, 6, 12, 24, 48, 168]
    ac = pd.Series({L: df["pm25"].corr(df["pm25"].shift(L)) for L in lags})
    log(ac.round(3).to_string())
    plt.figure(figsize=(5, 3)); plt.bar([str(L) for L in lags], ac.values)
    plt.xlabel("lag (hours)"); plt.ylabel("correlation"); plt.title("PM2.5 autocorrelation")
    plt.tight_layout(); plt.savefig(OUT / "autocorr.png", dpi=130); plt.close()
    log(
        "\nNOTE: The forecasting experiment uses pm_lag0, the PM2.5 value at time t. "
        "This is valid only when the current PM2.5 observation is available. "
        "Missingness-aware experiments must mask or replace this feature when it is missing."
    )

    # [6] + [8] do weather / calendar help? and high-PM2.5 episodes
    log("\n[6] DO WEATHER / CALENDAR VARIABLES IMPROVE PREDICTION?  (train 2012, validation 2013)")
    idx = df.index
    cal = pd.DataFrame({
        "hr_s": np.sin(2 * np.pi * idx.hour / 24), "hr_c": np.cos(2 * np.pi * idx.hour / 24),
        "mo_s": np.sin(2 * np.pi * idx.month / 12), "mo_c": np.cos(2 * np.pi * idx.month / 12),
        "dow": idx.dayofweek}, index=idx)
    weather = pd.concat([df[["DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]],
                         pd.get_dummies(df["cbwd"], prefix="wind").astype(float)], axis=1)
    pm_lags = pd.DataFrame({f"pm_lag{L}": df["pm25"].shift(L) for L in [0, 1, 2, 3, 24]})
    pm_lags["pm_mean24"] = df["pm25"].rolling(24, min_periods=1).mean()
    sets = {"A: PM2.5 history only": pm_lags,
            "B: + weather": pd.concat([pm_lags, weather], axis=1),
            "C: + calendar": pd.concat([pm_lags, cal], axis=1),
            "D: + weather + calendar": pd.concat([pm_lags, weather, cal], axis=1)}
    train_mask = idx.year == 2012
    val_mask = idx.year == 2013
    thr = df.loc[train_mask, "pm25"].quantile(0.90)
    log(f"Episode definition: current PM2.5 >= {thr:.0f} ug/m3 (90th percentile of the training years). "
        "Defined from information available at time t, NOT from the target, to avoid a built-in bias.")
    res = []
    for h in [1, 24]:
        y = df["pm25"].shift(-h)
        ok = y.notna()
        target_in_2012 = (df.index+pd.Timedelta(hours=h)) < "2013-01-01"
        tr, te = ok & train_mask & target_in_2012, ok & val_mask
        epi = (df["pm25"] >= thr)
        base = pm_lags["pm_lag0"]
        both = te & base.notna()
        te = both
        res.append({"h": h, "model": "persistence (last value)", "MAE all": mean_absolute_error(y[both], base[both]),
                    "MAE episode": mean_absolute_error(y[both & epi], base[both & epi]),
                    "MAE normal": mean_absolute_error(y[both & ~epi], base[both & ~epi])})
        for name, F in sets.items():
            mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0, loss='absolute_error')
            mdl.fit(F[tr], y[tr])          # HistGradientBoosting accepts NaN natively
            p = pd.Series(mdl.predict(F[te]), index=F[te].index)
            e = epi[te]
            res.append({"h": h, "model": name, "MAE all": mean_absolute_error(y[te], p),
                        "MAE episode": mean_absolute_error(y[te][e], p[e]),
                        "MAE normal": mean_absolute_error(y[te][~e], p[~e])})
    log(pd.DataFrame(res).round(2).to_string(index=False))
    log("Reading it: compare A vs B vs C vs D at each horizon. A gain from B/C/D = those variables carry "
        "information. [8] = the episode vs normal columns.")

    # [7] is missingness related to time / weather / pollution level?
    log("\n[7] IS PM2.5 MISSINGNESS RELATED TO TIME, WEATHER OR POLLUTION LEVEL?")
    mask = df["pm25"].isna()
    for name, g in [("hour of day", idx.hour), ("month", idx.month), ("day of week", idx.dayofweek)]:
        ct = pd.crosstab(g, mask)
        p = chi2_contingency(ct)[1] if ct.shape[1] == 2 else np.nan
        rate = (mask.groupby(g).mean() * 100).round(1)
        log(f"  by {name}: chi-square p = {p:.3g}  (rate range {rate.min()}%-{rate.max()}%)")
    log("  (with ~17.5k rows and block gaps, tiny p-values are common: judge by how much the rates differ)")
    log("  Standardised mean difference of weather (missing vs observed hours):")
    for c in ["DEWP", "TEMP", "PRES", "Iws"]:
        a, b = df.loc[mask, c], df.loc[~mask, c]
        log(f"    {c}: {(a.mean() - b.mean()) / df[c].std():+.2f} SD")
    pre = df["pm25"].ffill().values
    post = df["pm25"].bfill().values
    pre_lvl = [pre[s - 1] for s in st if s > 0]
    post_lvl = [post[s + l] for s, l in zip(st, ln) if s + l < len(df)]
    med = df["pm25"].median()
    log(f"  PM2.5 just BEFORE gaps: median {np.nanmedian(pre_lvl):.0f}; just AFTER: median {np.nanmedian(post_lvl):.0f}; "
        f"overall median {med:.0f}")
    log(f"  share of gaps that start right after a top-decile reading: "
        f"{100 * np.mean(np.array(pre_lvl) >= thr):.1f}% (10% expected if unrelated)")
    # can the mask be predicted from time + weather + last observed PM2.5?
    F = pd.concat([cal, weather, df["pm25"].ffill().shift(1).rename("last_obs_pm25")], axis=1)
    tr, te = train_mask, ~train_mask
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(F[tr], mask[tr])
    auc = roc_auc_score(mask[te], clf.predict_proba(F[te])[:, 1])
    direction_adjusted_auc = max(auc, 1 - auc)

    log(
        f"  Predicting 'is PM2.5 missing?' from time + weather + last observed PM2.5: "
        f"raw test AUC = {auc:.2f}; direction-adjusted AUC = {direction_adjusted_auc:.2f}"
    )
    log(
        "  Interpretation: AUC near 0.50 suggests weak discrimination. "
        "AUC far below 0.50 indicates the classifier ranks the classes in the reverse direction."
    )
    log("  CAUTION: this can show missingness depends on OBSERVED variables; it cannot prove it does not "
        "depend on the missing PM2.5 value itself.")
    log(f"\nPlots and report saved in {OUT.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        default="data/benchmark/PRSA_data_2010.1.1-2014.12.31.csv",
        help="local benchmark CSV path")
    main(ap.parse_args().csv)
    if _report is not None:
        _report.close()
