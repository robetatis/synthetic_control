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
- June of 2019 and 2022 serve as untreated placebo windows.

## Model

Regression with ARMA errors (`SARIMAX(1,0,1)` with exogenous regressors) on the log scale:

$$
\log y_t = \alpha_{b(t)} + \gamma_{b(t)} s_t + \sum_{d=1}^{6} w_d \mathbb{1}[\mathrm{dow}_t=d] + \sum_{k=1}^{K}\left(a_k\sin\frac{2\pi k \cdot \mathrm{doy}_t}{365.25} + b_k\cos\frac{2\pi k \cdot \mathrm{doy}_t}{365.25}\right) + \sum_j h_j H_{jt} + \sum_m \ell_m L_{mt} + \eta_t
$$

$$
\eta_t = \varphi \eta_{t-1} + \varepsilon_t + \psi \varepsilon_{t-1}, \qquad \varepsilon_t \sim \mathcal{N}(0,\sigma^2)
$$

| Term | Meaning |
|---|---|
| $\alpha_{b(t)}$, $\gamma_{b(t)}$ | level and linear trend of the block that day $t$ falls in ($b(t)\in\{A,B\}$) |
| $s_t$ | years since the start of that block |
| $w_d$ | weekday effects (Sunday is the reference) |
| $a_k$, $b_k$ | annual seasonality as Fourier terms, $K=2$ |
| $H_{jt}$ | holiday dummies: Christmas 24/25/26, New Year, Good Friday, Easter Monday, May Day, US Independence Day, US Thanksgiving, Black Friday, Cyber Monday and the BFCM weekend |
| $L_{mt}$ | permanent steps for two product launches (2019-04-25 and 2022-09-27) |
| $\eta_t$ | ARMA(1,1) errors |

**Why log:** effects are proportional to the level, so they multiply a baseline instead of adding to it. On the log scale they become additive. This replaced a raw-scale model with many hand-patched interactions. A coefficient $\beta$ reads as a relative change $e^{\beta}-1$, and $e^{\hat y}$ is the median prediction.

**Treatment effect:** $\hat\delta=\log(\text{actual}/\text{counterfactual})$, so the percent change is $e^{\hat\delta}-1$.

## Results so far

Shared model (no block interactions), fitted through 2023-05-31, 28 regression coefficients:

```
                              SARIMAX Results                                
==============================================================================
Dep. Variable:                 logins   No. Observations:                 1977
Model:               SARIMAX(1, 0, 1)   Log Likelihood                2346.186
Date:                Tue, 22 Dec 2026   AIC                          -4630.372
Time:                        11:38:57   BIC                          -4457.103
Sample:                    01-01-2018   HQIC                         -4566.714
                         - 05-31-2023                                         
Covariance Type:                  opg                                         
=====================================================================================
                        coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------
block_A_intercept     7.2601      0.006   1288.595      0.000       7.249       7.271
block_B_intercept     7.9907      0.006   1251.352      0.000       7.978       8.003
block_A_slope         0.1794      0.007     25.839      0.000       0.166       0.193
block_B_slope         0.0719      0.015      4.800      0.000       0.043       0.101
weekday_0             0.6866      0.003    201.447      0.000       0.680       0.693
weekday_1             0.7157      0.004    190.149      0.000       0.708       0.723
weekday_2             0.7122      0.004    182.506      0.000       0.705       0.720
weekday_3             0.6941      0.004    184.303      0.000       0.687       0.702
weekday_4             0.6450      0.004    176.163      0.000       0.638       0.652
weekday_5             0.2459      0.003     70.729      0.000       0.239       0.253
seasonal_sin_1       -0.0596      0.002    -24.004      0.000      -0.064      -0.055
seasonal_cos_1        0.1112      0.003     37.535      0.000       0.105       0.117
seasonal_sin_2       -0.0287      0.002    -12.123      0.000      -0.033      -0.024
seasonal_cos_2       -0.0199      0.002     -8.190      0.000      -0.025      -0.015
christmas_24         -0.5449      0.044    -12.368      0.000      -0.631      -0.459
christmas_25         -1.2493      0.054    -23.079      0.000      -1.355      -1.143
christmas_26         -0.7297      0.039    -18.906      0.000      -0.805      -0.654
new_year             -0.9102      0.031    -29.687      0.000      -0.970      -0.850
us_independence      -0.2010      0.057     -3.537      0.000      -0.312      -0.090
may_day              -0.1177      0.016     -7.397      0.000      -0.149      -0.087
good_friday          -0.5095      0.014    -36.550      0.000      -0.537      -0.482
easter_monday        -0.2035      0.022     -9.225      0.000      -0.247      -0.160
us_thanksgiving      -0.2237      0.024     -9.174      0.000      -0.271      -0.176
black_friday          0.0087      0.040      0.217      0.828      -0.070       0.087
bfcm_weekend         -0.0409      0.018     -2.241      0.025      -0.077      -0.005
cyber_monday          0.0015      0.032      0.047      0.963      -0.061       0.064
launch_tap_chip       0.0217      0.008      2.615      0.009       0.005       0.038
launch_pos_go         0.0182      0.013      1.371      0.170      -0.008       0.044
ar.L1                 0.6364      0.080      7.909      0.000       0.479       0.794
ma.L1                -0.4383      0.095     -4.624      0.000      -0.624      -0.253
sigma2                0.0014   5.52e-05     24.558      0.000       0.001       0.001
===================================================================================
Ljung-Box (L1) (Q):                   0.02   Jarque-Bera (JB):               266.67
Prob(Q):                              0.88   Prob(JB):                         0.00
Heteroskedasticity (H):               0.70   Skew:                            -0.10
Prob(H) (two-sided):                  0.00   Kurtosis:                         4.79
===================================================================================
```

Dropping the block interactions (weekday×block, season×block×day-group, weekend×slope) improved AIC from −4605 to −4630 and BIC from −4320 to −4457, and removed the convergence warning.

Effects as percent change, $e^{\beta}-1$:

| Term | Effect |
|---|---|
| Trend, block A / block B | +20% / +7% per year |
| Mon, Tue, Wed, Thu vs Sunday | +99%, +105%, +104%, +100% |
| Fri, Sat vs Sunday | +91%, +28% |
| Christmas 24 / 25 / 26 | −42% / −71% / −52% |
| New Year | −60% |
| Good Friday / Easter Monday | −40% / −18% |
| US Thanksgiving / July 4 / May Day | −20% / −18% / −11% |
| Black Friday, Cyber Monday | null (p > 0.8) |
| BFCM weekend | −4% (p = 0.025, marginal) |
| Launch Tap & Chip | +2.2% (p = 0.009) |
| Launch POS Go | +1.8% (p = 0.17, null) |

Open points:

- The heteroskedasticity test is still significant (H = 0.70, p < 0.001). Later residuals are less noisy than earlier ones.
- The standard errors are OPG-based and likely too optimistic under autocorrelation.

### Diagnostics

![Fit to observed logins](model_fit.png)
![Observed vs fitted](obs_vs_pred.png)
![Fitted vs residuals](fitted_vs_res.png)
![Residual histogram](residual_histogram.png)
![Residual ACF/PACF](acf_residuals.png)

## Placebo backtest

To see how well the model forecasts a month it has not seen, it is run on two untreated Junes with an expanding window. The origin is May 31 of the year. The model is trained on all data before June 1, including earlier Junes, and forecasts that June. This is how the real June 2023 forecast works, with no data after the origin.

| Placebo | Trains on |
|---|---|
| June 2019 | 2018-01-01 to 2019-05-31 |
| June 2022 | everything before 2022-06-01 (block A in full, then Jan–May 2022) |

The error for each day is $\log(\text{actual}/\text{forecast})$, reported as the relative error $e^{\text{err}}-1$. For an untreated month, the mean of this error over June is the false effect the method would find.

![Daily relative forecast error, June 2019 and June 2022](placebo_errors.png)
![Kernel density of the daily relative errors](placebo_errors_kde.png)

From the plots:

- Daily errors are mostly within ±5%.
- The mean errors of the two years have opposite signs, which looks like noise, not a consistent bias.
- June 2022 drifts within the month, below zero early and above zero late. Its daily errors are strongly autocorrelated, so the 30 days are fewer than 30 independent observations.

## Remaining

- [x] Run the simplified shared model (no interactions) and confirm the fit is as good
- [x] Placebo forecasts for June 2019 and June 2022 from past data only
- [ ] Per-year June mean error and daily sd, with an uncertainty estimate that accounts for autocorrelation (simulation from the fitted model)
- [ ] Minimum detectable effect from the placebo errors
- [ ] Drop null terms (Black Friday, Cyber Monday, BFCM weekend, launches) and compare AIC/BIC
- [ ] Re-check K and the ARMA order (AIC/BIC)
- [ ] Check whether the residual variance differs by block (H = 0.70)
- [ ] Forecast June 2023 and estimate the effect with an interval
- [ ] Uncertainty with autocorrelation-robust errors