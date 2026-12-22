# Counterfactual forecast of daily logins

This is a realistic case study based on synthetic data.

**Question:** did an intervention in June 2023 change total daily logins?
**Approach:** fit a model on the pre-treatment data, forecast June 2023 as the counterfactual, and compare it with the observed values.

## Data

Daily total logins, in two blocks with a gap in between (the gap is left as missing values):

| Block | Period |
|---|---|
| A | 2018-01-01 to 2019-12-31 |
| B | 2022-01-01 to 2023-06-30 |

- The model is fitted on data up to 2023-05-31.
- The treatment window is June 2023.
- June of 2018, 2019 and 2022 serves as untreated placebo windows.

## Model

Regression with ARMA errors (`SARIMAX(1,0,1)` with exogenous regressors) on the log scale:

$$
\log y_t = \alpha_{b(t)} + \gamma_{b(t)}\,s_t + \sum_{d=1}^{6} w_d\,\mathbb{1}[\mathrm{dow}_t=d] + \sum_{k=1}^{K}\left(a_k\sin\tfrac{2\pi k\,\mathrm{doy}_t}{365.25} + b_k\cos\tfrac{2\pi k\,\mathrm{doy}_t}{365.25}\right) + \sum_j h_j H_{jt} + \sum_m \ell_m L_{mt} + \eta_t
$$

$$
\eta_t = \varphi\,\eta_{t-1} + \varepsilon_t + \psi\,\varepsilon_{t-1}, \qquad \varepsilon_t \sim \mathcal{N}(0,\sigma^2)
$$

| Term | Meaning |
|---|---|
| $\alpha_b$, $\gamma_b$ | block-specific level and linear trend ($s_t$ is time in years since the block start) |
| $w_d$ | weekday effects (Sunday is the reference) |
| $a_k$, $b_k$ | annual seasonality as Fourier terms, $K=2$ |
| $H_{jt}$ | holiday dummies: Christmas 24/25/26, New Year, Good Friday, Easter Monday, May Day, US Independence Day, US Thanksgiving, Black Friday, Cyber Monday and the BFCM weekend |
| $L_{mt}$ | permanent steps for two product launches (2019-04-25 and 2022-09-27) |
| $\eta_t$ | ARMA(1,1) errors |

**Why log:** effects are proportional to the level, so they become additive on the log scale. This replaced a raw-scale model with many hand-patched interactions. A coefficient $\beta$ reads as a relative change $e^{\beta}-1$, and $e^{\hat y}$ is the median prediction.

**Treatment effect:** $\hat\delta=\log(\text{actual}/\text{counterfactual})$, so the percent change is $e^{\hat\delta}-1$.

## Results so far

Numbers below are from the fit with block interactions. Refresh them after the simplified fit.

- Residual sd is about 3.6% (σ² ≈ 0.0013).
- Ljung-Box on the ARMA residuals shows no remaining lag-1 autocorrelation (p ≈ 0.9). Kurtosis is about 4.8, so the tails are somewhat fat.
- Weekday, seasonal and weekend-trend effects were nearly identical across blocks, so the interactions were dropped.
- Holidays, as percent change vs a normal day: Christmas Day about −71%, New Year about −60%, Good Friday about −39%, Thanksgiving about −20%.
- Black Friday, Cyber Monday and the POS Go launch show no effect. The Tap & Chip launch is about +2%.

### Diagnostics

![Fit to observed logins](model_fit.png)
![Observed vs fitted](obs_vs_pred.png)
![Fitted vs residuals](fitted_vs_res.png)
![Residual histogram](residual_histogram.png)
![Residual ACF/PACF](acf_residuals.png)

## Remaining

- [ ] Run the simplified shared model (no interactions) and confirm the fit is as good
- [ ] Drop null terms (Black Friday, Cyber Monday, BFCM weekend, launches) if they stay null
- [ ] Re-check K and the ARMA order (AIC/BIC)
- [ ] Placebo backtest: hide June of 2018, 2019 and 2022, refit, forecast, and measure forecast error and minimum detectable effect
- [ ] Forecast June 2023 and estimate the effect with an interval
- [ ] Uncertainty with autocorrelation-robust errors