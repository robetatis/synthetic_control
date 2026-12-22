import zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dateutil.easter import easter
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResultsWrapper
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


ZIP_PATH = Path("case_study_data.zip")
OUT_DIR = Path(".")

BLOCK_PERIODS = {
    "A": {"start": "2018-01-01", "end": "2019-12-31"},
    "B": {"start": "2022-01-01", "end": "2023-06-30"},
}

PRE_TREATMENT_PERIODS = {
    "2018": {"start": "2018-01-01", "end": "2018-05-31"},
    "2019": {"start": "2019-01-01", "end": "2019-05-31"},
    "2022": {"start": "2022-01-01", "end": "2022-05-31"},
    "2023": {"start": "2023-01-01", "end": "2023-05-31"},
}

TREATMENT_PERIODS_CONTROL = {
    "2018": {"start": "2018-06-01", "end": "2018-06-30"},
    "2019": {"start": "2019-06-01", "end": "2019-06-30"},
    "2022": {"start": "2022-06-01", "end": "2022-06-30"},
}

TREATMENT_PERIOD = {
    "2023": {"start": "2023-06-01", "end": "2023-06-30"},
}

TRAIN_END = "2023-05-31"

# (month, day), weekdays only
FIXED_HOLIDAYS = {          
    "christmas_24": (12, 24),
    "christmas_25": (12, 25),
    "christmas_26": (12, 26),
    "new_year": (1, 1),
    "us_independence": (7, 4),
    "may_day": (5, 1),
}

# days relative to Easter Sunday
EASTER_OFFSETS = {
    "good_friday": [-2],
    "easter_monday": [1],
}

# days relative to US Thanksgiving
THANKSGIVING_OFFSETS = {    
    "us_thanksgiving": [0],
    "black_friday": [1],
    "bfcm_weekend": [2, 3],
    "cyber_monday": [4],
}

# permanent step from `start`, inside `block`
LAUNCHES = {
    "launch_tap_chip": {"start": "2019-04-25", "block": "A"},
    "launch_pos_go": {"start": "2022-09-27", "block": "B"},
}

def _unzip_data(zip_path:Path, out_dir:Path) -> None:

    if (OUT_DIR / "data").exists():
        print(f"unzipped data already exists at ./data")
        return

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)

    csvs = sorted((OUT_DIR/"data").glob("logins_*.csv"))
    print([p.name for p in csvs]) 

def _read_data(csv_path:Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)

def _compute_total_logins(df:pd.DataFrame) -> pd.DataFrame:
    df_total = df.groupby(['date'])['logins'].sum()
    df_total.index = pd.to_datetime(df_total.index)
    return df_total.asfreq("D").to_frame("logins")

def _add_block_dummies_intercept(df:pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    df['block_A_intercept'] = ((idx >= BLOCK_PERIODS["A"]["start"]) & (idx <= BLOCK_PERIODS["A"]["end"])).astype(float)
    df['block_B_intercept'] = ((idx >= BLOCK_PERIODS["B"]["start"]) & (idx <= BLOCK_PERIODS["B"]["end"])).astype(float)
    return df

def _add_block_dummies_slope(df:pd.DataFrame) -> pd.DataFrame:

    block_A_start = pd.Timestamp(BLOCK_PERIODS["A"]["start"])
    block_B_start = pd.Timestamp(BLOCK_PERIODS["B"]["start"])
    
    delta_A = df.index - block_A_start
    delta_B = df.index - block_B_start
    
    df['block_A_slope'] = np.where(df['block_A_intercept'] == 1.0, delta_A.days/365.25, 0.0)
    df['block_B_slope'] = np.where(df['block_B_intercept'] == 1.0, delta_B.days/365.25, 0.0)
    
    return df

def _add_weekday_block_dummies_intercept(df:pd.DataFrame) -> pd.DataFrame:
    # weekday_0 = Monday, we exclude sunday (6 in range(0, 6) to avoid collinearity with any other OHE column groups)
    for weekday_number in range(0, 6):
        for block in BLOCK_PERIODS.keys():
            df[f'weekday_{weekday_number}_block_{block}'] = (
                (df.index.day_of_week == weekday_number).astype(float) * df[f'block_{block}_intercept']
            )
    return df

def _add_seasonal_weekday_weekend_block_dummies(df: pd.DataFrame, K: int) -> pd.DataFrame:
    doy = df.index.day_of_year
    dow = df.index.day_of_week
    groups = {
        "weekday": (dow <= 4).astype(float),
        "weekend": (dow > 4).astype(float),
    }
    for k in range(1, K + 1):
        angle = 2.0 * np.pi * k * doy / 365.25
        for group, mask in groups.items():
            for block in BLOCK_PERIODS.keys():
                b = df[f"block_{block}_intercept"]
                df[f"seasonal_sin_k_{k}_{group}_block_{block}"] = np.sin(angle) * mask * b
                df[f"seasonal_cos_k_{k}_{group}_block_{block}"] = np.cos(angle) * mask * b
    return df

def _add_weekend_block_slopes(df: pd.DataFrame) -> pd.DataFrame:
    weekend = (df.index.day_of_week > 4).astype(float)
    for block in BLOCK_PERIODS.keys():
        df[f"weekend_slope_block_{block}"] = weekend * df[f"block_{block}_slope"]
    return df

def _add_weekday_dummies(df: pd.DataFrame) -> pd.DataFrame:
    for d in range(0, 6):  # Mon..Sat, Sunday = reference
        df[f"weekday_{d}"] = (df.index.day_of_week == d).astype(float)
    return df

def _add_seasonal(df: pd.DataFrame, K: int) -> pd.DataFrame:
    doy = df.index.day_of_year
    for k in range(1, K + 1):
        angle = 2.0 * np.pi * k * doy / 365.25
        df[f"seasonal_sin_{k}"] = np.sin(angle)
        df[f"seasonal_cos_{k}"] = np.cos(angle)
    return df

def _us_thanksgiving(year: int) -> pd.Timestamp:
    nov1 = pd.Timestamp(year=year, month=11, day=1)
    first_thursday = nov1 + pd.Timedelta(days=(3 - nov1.dayofweek) % 7)
    return first_thursday + pd.Timedelta(weeks=3)

def _offset_dates(anchors: pd.DatetimeIndex, offsets: list) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([a + pd.Timedelta(days=o) for a in anchors for o in offsets])

def _add_holidays(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    is_weekday = idx.day_of_week <= 4
    for name, (month, day) in FIXED_HOLIDAYS.items():
        df[name] = ((idx.month == month) & (idx.day == day) & is_weekday).astype(float)

    years = idx.year.unique()
    anchored = (
        (pd.DatetimeIndex([easter(y) for y in years]), EASTER_OFFSETS),
        (pd.DatetimeIndex([_us_thanksgiving(y) for y in years]), THANKSGIVING_OFFSETS),
    )
    for anchors, offsets_by_name in anchored:
        for name, offsets in offsets_by_name.items():
            df[name] = idx.isin(_offset_dates(anchors, offsets)).astype(float)
    return df

def _add_launches(df: pd.DataFrame) -> pd.DataFrame:
    for name, spec in LAUNCHES.items():
        step = (df.index >= pd.Timestamp(spec["start"])).astype(float)
        df[name] = step * df[f"block_{spec['block']}_intercept"]
    return df

def _get_exog_columns(df:pd.DataFrame, endog_column:str) -> list:
    return [col for col in df.columns if col != endog_column]

def fit_model(df:pd.DataFrame, order: tuple = (1,0,1)) -> SARIMAXResultsWrapper:
    train = df.loc[:TRAIN_END]
    exog_cols = _get_exog_columns(train, endog_column="logins")
    model = SARIMAX(
        np.log(train["logins"]),
        exog=train[exog_cols],
        order=order,
        trend="n"
    )
    return model.fit(maxiter=500)

def _raw_fit_and_resid(df: pd.DataFrame, res: SARIMAXResultsWrapper):
    fitted = np.exp(res.fittedvalues)
    resid = (df["logins"] - fitted).dropna()
    return fitted.loc[resid.index], resid

def _plot_residual_hist_weekend(df:pd.DataFrame, res:SARIMAXResultsWrapper, png_name:str, bins:int=40) -> None:
    _, resid = _raw_fit_and_resid(df, res)
    is_weekend = resid.index.dayofweek >= 5
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist([resid[~is_weekend], resid[is_weekend]], bins=bins, stacked=True,
            label=["Mon-Fri", "Sat-Sun"], edgecolor="white")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("residual (logins)")
    ax.set_ylabel("frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / png_name, dpi=150)
    plt.close(fig)

def _plot_fit(df:pd.DataFrame, res:SARIMAXResultsWrapper, png_name:str, xmin:str, xmax:str):
    exog_cols = _get_exog_columns(df, endog_column="logins")
    beta = res.params[exog_cols]
    in_block = (df["block_A_intercept"] + df["block_B_intercept"]) > 0
    fitted = np.exp(df[exog_cols] @ beta).where(in_block & (df.index <= TRAIN_END))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["logins"], lw=1.5, label="observed")
    ax.plot(df.index, fitted, color="red", lw=0.6, label="fitted")
    ax.set_xlim(pd.Timestamp(xmin), pd.Timestamp(xmax))
    ax.set_ylabel("total logins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / png_name, dpi=150)
    plt.close(fig)

def _plot_fitted_vs_resid(df:pd.DataFrame, res: SARIMAXResultsWrapper, png_name: str) -> None:

    fitted, resid = _raw_fit_and_resid(df, res)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(fitted, resid, s=6, alpha=0.4)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("fitted (logins)")
    ax.set_ylabel("residual (logins)")
    ax.set_title("Fitted vs residuals")
    fig.tight_layout()
    fig.savefig(OUT_DIR / png_name, dpi=150)
    plt.close(fig)

def _plot_obs_vs_pred(df:pd.DataFrame, results:SARIMAXResultsWrapper, png_name:str) -> None:
    exog_cols = _get_exog_columns(df, endog_column="logins")
    beta = results.params[exog_cols]
    in_block = (df["block_A_intercept"] + df["block_B_intercept"]) > 0
    fitted = np.exp(df[exog_cols] @ beta).where(in_block & (df.index <= TRAIN_END))

    ymin = np.min((np.min(df['logins']), np.min(fitted)))
    ymax = np.max((np.max(df['logins']), np.max(fitted)))

    fig, ax = plt.subplots()
    ax.scatter(fitted, df['logins'], alpha=0.2)
    ax.plot([ymin, ymax], [ymin, ymax], 'k--')
    ax.set_xlabel('Fitted')
    ax.set_ylabel('Observed')
    plt.savefig(png_name)

def run_preprocessing():
    _unzip_data(ZIP_PATH, OUT_DIR)
    df_raw = _read_data(OUT_DIR / 'data/logins_deltap0.csv')
    df = _compute_total_logins(df_raw)
    df = _add_block_dummies_intercept(df)
    df = _add_block_dummies_slope(df)
#    df = _add_weekday_block_dummies_intercept(df)
#    df = _add_seasonal_weekday_weekend_block_dummies(df, K=2)
    df = _add_weekday_dummies(df)
    df = _add_seasonal(df, K=2)
    df = _add_holidays(df)
    df = _add_launches(df)
#    df = _add_weekend_block_slopes(df)

    return df

def _plot_resid_acf(res: SARIMAXResultsWrapper, png_name: str, lags: int = 30) -> None:
    resid = res.resid.dropna()
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    plot_acf(resid, lags=lags, ax=axes[0])
    plot_pacf(resid, lags=lags, ax=axes[1])
    fig.tight_layout()
    fig.savefig(OUT_DIR / png_name, dpi=150)
    plt.close(fig)

def run_postprocessing(df:pd.DataFrame, results:SARIMAXResultsWrapper) -> None:
    print(results.summary())
    _plot_residual_hist_weekend(df, results, 'residual_histogram.png', bins=40)
    _plot_fit(df, results, "model_fit.png", "2018-01-01", "2019-06-30")
    _plot_fitted_vs_resid(df, results, 'fitted_vs_res.png')
    _plot_obs_vs_pred(df, results, "obs_vs_pred.png")
    _plot_resid_acf(results, 'acf_residuals.png')
    

def main():
    df = run_preprocessing()
    res = fit_model(df, (1, 0, 1))
    run_postprocessing(df, res)


if __name__ == "__main__":
    main()