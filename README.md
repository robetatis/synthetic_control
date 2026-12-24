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

Shared model (no block interactions), $K=2$, fitted through 2023-05-31, 28 regression coefficients:

```
                              SARIMAX Results                                
==============================================================================
Dep. Variable:                 logins   No. Observations:                 1977
Model:               SARIMAX(1, 0, 1)   Log Likelihood                2346.186
Date:                Thu, 24 Dec 2026   AIC                          -4630.372
Time:                        11:54:35   BIC                          -4457.103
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
- In the fit plot the weekday peaks look slightly below the observed ones. The plotted line is the regression part only, and the observed line is drawn thicker. To be checked numerically with the ratio of actual to regression fit by weekday and month.

### Choice of K (annual Fourier terms)

| K | AIC | BIC | AR / MA | Placebo 2019: mean error (z) | Placebo 2022: mean error (z) |
|---|---|---|---|---|---|
| 1 | −4546 | −4384 | 0.93 / −0.70 | −3.5% (−1.53) | −3.6% (−1.74) |
| **2** | **−4630** | **−4457** | 0.64 / −0.44 | +1.0% (+1.24) | −0.8% (−0.81) |
| 3 | −4627 | −4442 | 0.64 / −0.44 | +0.9% (+1.04) | −1.1% (−1.17) |

- **K = 1 is too simple.** A pure sine cannot reproduce the seasonal shape. The AR term jumps to 0.93 to compensate, the placebo errors are both about −3.5% (the same direction), and the null spread of the June mean doubles (2.1–2.3% vs about 1%).
- **K = 3 adds nothing.** The new terms are about 0 (p = 0.93 and 0.67), and AIC and BIC are slightly worse.
- **K = 2 is used.** K was chosen by AIC/BIC. The placebo was only used as a check.

### Diagnostics

![Fit to observed logins](model_fit.png)
![Observed vs fitted](obs_vs_pred.png)
![Fitted vs residuals](fitted_vs_res.png)
![Residual histogram](residual_histogram.png)
![Residual ACF/PACF](acf_residuals.png)

## Placebo test

**Goal:** find out whether the method (model plus comparison with the actuals) would report an effect in a month where none exists. A false effect can come from unexplained variation, such as missing terms, level drift or noise that the model underestimates.

### Design: expanding window

To mimic real use, each placebo uses only data that would have existed at the time. The origin is May 31 of the year, the model is trained on everything before June 1 (including earlier Junes), and it forecasts that June. The gap days are NaN rows, which the Kalman filter skips without update or likelihood term.

| Placebo | Trains on |
|---|---|
| June 2019 | 2018-01-01 to 2019-05-31 |
| June 2022 | everything before 2022-06-01 (block A in full, then Jan–May 2022) |

June 2018 cannot be tested because nothing precedes it. It serves as training data for the later origins.

The June forecast is 30 steps ahead of the last observed day. The AR(1) correction decays by $\varphi \approx 0.64$ per day, so for most of June the forecast is the regression part $X\beta$ alone. The one-step in-sample error ($\sigma \approx 3.7\%$) therefore understates the real forecast error.

### Logic

1. **Error.** On the log scale, $\text{err}_t = \log y_t - \hat f_t$, where $\hat f_t$ is the forecast (the expected log value). Positive means the actual is above the forecast. Since $\text{err}_t = \log(y_t/e^{\hat f_t})$, the relative error is $e^{\text{err}_t}-1$. The June effect is $e^{\overline{\text{err}}}-1$.
2. **Why not compare the forecast to the actuals directly?** The forecast is the mean of each day's distribution, and the observed series is one draw from a sequence of autocorrelated distributions. The 30 daily errors are not independent, so $\text{sd}/\sqrt{30}$ is wrong.
3. **Null distribution by simulation.** From the fitted model, 2000 June paths are simulated (`res.simulate`, `anchor="end"`, with the June exog), starting where the training data ended. Their autocorrelation comes from the estimated ARMA structure. The 30-day paths are centered on the forecast.
4. **Compare like with like.** For each path, subtract it from the observed series and average over the 30 days. This gives 2000 values of the June-mean error. Their spread is how far the June mean wanders by chance if the model is right and nothing happened.
5. **Test statistic.** $z = \text{mean}/\text{sd}$ of the 2000 values. This is a z-score, the distance of the observed June mean from the null center in null standard deviations. It does **not** use $\text{sd}/\sqrt{2000}$, because the number of simulated paths is arbitrary and would only inflate z.
6. **p-value.** $H_0$: no bias. The two-sided p-value is $2\,(1-\Phi(|z|))$, with the same $|z|$ on both tails because the normal is symmetric. A Monte Carlo p-value (share of null means at least as extreme) avoids assuming normality.
7. **Pass criterion.** The placebo passes if the observed June mean is within the central 95% of the null (|z| below about 2, p above 0.05).

### What a pass means, and what it does not

- The decision rule for June 2023 will be "an effect is detected if the observed June mean falls outside the null range". By construction this gives 5% false positives **if the model is right**. The placebo tests that "if". If real untreated Junes fall outside the null range, the model has missing terms or underestimates the variance, and the real false-positive rate is higher.
- The null comes from the fitted model, not from the true data-generating process, so it is only as good as the model's noise assumptions. The untreated Junes are real draws from the true process, so they serve as the check.
- Two placebo Junes are only two real draws, so this catches gross problems but does not prove calibration. More placebo windows (rolling origins over other months) would give an empirical null without the model assumption.
- In this step the fitted parameters are treated as exact. Parameter uncertainty (mainly the block B level, SE about 0.6%) will widen the null range.

### Results ($K=2$)

| Year | Mean log error | Null sd of the June mean | z | Two-sided p | Null 95% range |
|---|---|---|---|---|---|
| 2019 | +0.0103 (+1.0%) | 0.0083 | +1.24 | 0.22 | about ±1.6% |
| 2022 | −0.0080 (−0.8%) | 0.0099 | −0.81 | 0.42 | about ±1.9% |

Both placebos pass, and the errors have opposite signs, which looks like noise and not a consistent bias. For 2022 the observed daily sd was 3.3% vs 3.8% simulated.

The null sd of the June mean is about 0.8–1.0%, so with fixed parameters an effect has to exceed about ±1.6–1.9% to separate from noise, and about ±2.3–2.8% to be detected at 80% power. This is a rough figure and will widen with parameter uncertainty.

![Daily relative forecast error, June 2019 and June 2022](placebo_errors.png)
![Kernel density of the daily relative errors](placebo_errors_kde.png)
![Log errors of 2000 simulated Junes against the observed series](placebo_sim_errors.png)

From the plots:

- Daily errors are mostly within ±5%.
- June 2022 drifts within the month, below zero early and above zero late, so its daily errors are strongly autocorrelated.

