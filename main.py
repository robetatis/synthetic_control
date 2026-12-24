import zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from dateutil.easter import easter
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResultsWrapper
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.iolib.smpickle import load_pickle


ZIP_PATH = Path("case_study_data.zip")
OUT_DIR = Path(".")

BLOCK_PERIODS = {
    "A": {"start": "2018-01-01", "end": "2019-12-31"},
    "B": {"start": "2022-01-01", "end": "2023-06-30"},
}

PLACEBO_PERIODS = {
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

MODEL_ORDER = (1, 0, 1)
K_FOURIER_SEASONAL = 2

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

def _plot_fit(df: pd.DataFrame, res: SARIMAXResultsWrapper, png_name: str, xmin: str, xmax: str):
    exog_cols = _get_exog_columns(df, endog_column="logins")
    beta = res.params[exog_cols]
    in_block = (df["block_A_intercept"] + df["block_B_intercept"]) > 0
    fitted = np.exp(df[exog_cols] @ beta).where(in_block & (df.index <= TRAIN_END))

    # 95% prediction band for a single day's draw (log scale, then exp)
    phi, psi, sigma2 = res.params["ar.L1"], res.params["ma.L1"], res.params["sigma2"]
    sd_eta = np.sqrt(sigma2 * (1 + 2 * phi * psi + psi**2) / (1 - phi**2))
    lo, hi = fitted * np.exp(-1.96 * sd_eta), fitted * np.exp(1.96 * sd_eta)

    mask = fitted.notna() & df["logins"].notna()
    coverage = ((df["logins"] >= lo) & (df["logins"] <= hi))[mask].mean()
    print(f"95% prediction band coverage: {coverage:.3f}")   # expect about 0.95

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(df.index, lo, hi, color="red", alpha=0.15, label="95% prediction band")
    ax.plot(df.index, df["logins"], lw=1.0, label="observed")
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

def _plot_resid_acf(res: SARIMAXResultsWrapper, png_name: str, lags: int = 30) -> None:
    resid = res.resid.dropna()
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    plot_acf(resid, lags=lags, ax=axes[0])
    plot_pacf(resid, lags=lags, ax=axes[1])
    fig.tight_layout()
    fig.savefig(OUT_DIR / png_name, dpi=150)
    plt.close(fig)

def run_preprocessing():
    _unzip_data(ZIP_PATH, OUT_DIR)
    df_raw = _read_data(OUT_DIR / 'data/logins_deltap0.csv')
    df = _compute_total_logins(df_raw)
    df = _add_block_dummies_intercept(df)
    df = _add_block_dummies_slope(df)
    df = _add_weekday_dummies(df)
    df = _add_seasonal(df, K=K_FOURIER_SEASONAL)
    df = _add_holidays(df)
    df = _add_launches(df)

    return df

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

def run_postprocessing(df:pd.DataFrame, results:SARIMAXResultsWrapper) -> None:
    print(results.summary())
    _plot_residual_hist_weekend(df, results, 'residual_histogram.png', bins=40)
    _plot_fit(df, results, "model_fit.png", "2018-01-01", "2023-06-30")
    _plot_fitted_vs_resid(df, results, 'fitted_vs_res.png')
    _plot_obs_vs_pred(df, results, "obs_vs_pred.png")
    _plot_resid_acf(results, 'acf_residuals.png')

def save_model(res:SARIMAXResultsWrapper, model_name:str) -> None:
    res.save(model_name)

def load_model(model_name) -> SARIMAXResultsWrapper:
    return load_pickle(model_name)

def run_placebo_test(df):

    sims_errors = {}
    for year, placebo_period in PLACEBO_PERIODS.items():
        df_pre_placebo = df[df.index < placebo_period['start']]
        df_placebo = df.loc[placebo_period['start']:placebo_period['end']]
        res = fit_model(df_pre_placebo, MODEL_ORDER)
        actual = np.log(df_placebo['logins'])
        n = len(df_placebo)
        sims = res.simulate(nsimulations=n, anchor="end", repetitions=2000, exog=df_placebo[res.model.exog_names])
        sims_array = np.asarray(sims).reshape(n, -1)
        sims_errors[year] = pd.DataFrame(actual.to_numpy()[:, None] - sims_array, index=df_placebo.index)
        log_error_means = sims_errors[year].mean(axis=0) # one mean per simulated path

        # the z-test is the mean of the 2k means / their stdev
        mean_log_errors = np.mean(log_error_means)
        std_log_errors = np.std(log_error_means)
        z_val = mean_log_errors/(std_log_errors)
        p_norm = 2.0*(1.0 - norm.cdf(np.abs(z_val)))
        print(f"\nPlacebo test, {year} --------------")
        print(f"mean_log_error +/- std_log_error of 2k simulations: {mean_log_errors:.4f} +/- {std_log_errors:.4f}")
        print(f"z-value: {z_val:.3f}")
        print(f"p_norm = {p_norm:.3f}")

    fig, ax = plt.subplots(2, 1, figsize=(9, 5))
    for i, year in enumerate(sims_errors):
        ax[i].set_title(f"Log errors in 2k simulations, {year}")
        for j in range(2000):
            ax[i].plot(sims_errors[year].index, sims_errors[year].iloc[:, j], color='gray', alpha=0.003)
        ax[i].axhline(y=0, color='black')
        ax[i].xaxis.set_major_formatter(mdates.DateFormatter('%Y\n%m-%d'))
    plt.tight_layout()
    plt.savefig('placebo_sim_errors.png')


def main():
    df = run_preprocessing()
    run_placebo_test(df)
    res = fit_model(df, MODEL_ORDER)   
    run_postprocessing(df, res)


if __name__ == "__main__":
    main()