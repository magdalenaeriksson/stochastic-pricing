# Are large SMI losses better explained by jumps or by changing volatility?

This project calibrates stochastic price models to the Swiss Market Index (SMI) and tests how well they predict large daily losses, using value-at-risk (VaR) and expected shortfall (ES).

**Main question:** Are large losses in the SMI better explained by jumps or by changing volatility?

**Secondary question:** Do VaR breaches (days with a loss larger than the VaR) come in clusters? Clusters point to changing volatility, isolated breaches in calm periods point to jumps.

## Answer in short
- **The volatility of the SMI clearly changes over time.** Volatility shocks fade much more slowly than in simulated data with constant volatility, with or without jumps.
- **This test cannot tell whether jumps are needed as well.** The 21-day variance estimate reacts slowly, so even simulated markets without jumps give far too many breaches.
- **The jump model is not shown to be better than the simplest model.** Both Merton and GBM have an acceptable number of breaches at 99%, and both have too few at 95%.
- **Breaches come in clusters** for all three models, including the one with changing volatility.

![Daily SMI returns 2022-2025 with the 99% VaR of each model and the breaches marked](plots/var_breaches.png)

## Models
| | No jumps | Jumps |
|---|---|---|
| **Constant volatility** | Geometric Brownian motion (GBM), the baseline | Merton jump-diffusion |
| **Changing volatility** | Heston | not included, see future work |

An Ornstein-Uhlenbeck (OU) model is also implemented, but it has neither jumps nor changing volatility and is not part of the comparison.

## Data and test design
- **Calibration: 2015-2021** (1,748 daily returns). This period includes the franc shock of January 2015 and Covid.
- **Test: 2022-2025** (1,003 daily returns). A 99% VaR should be breached on about 10 of these days. A single year would give only two or three breaches, too few to judge.
- **VaR and ES at 95% and 99%.** Jumps and changing volatility mainly matter for the most extreme losses, so the differences should show up at 99%.
- Parameters are fixed on the calibration period. The GBM and Merton forecasts are constant. The Heston forecast changes every day, using returns up to the day before.
- The 21-day variance window was chosen before looking at any results.

## Calibration
- **GBM:** mean and standard deviation of log-returns.
- **Merton:** maximum likelihood. The jump standard deviation has a lower bound of 0.5%, which was not reached.
- **Heston:** linear regression on the 21-day realized variance.
- **OU:** linear regression on log-prices.

| | Drift | Volatility | Jumps per year | Mean jump | Jump std | Log-likelihood |
|---|---|---|---|---|---|---|
| GBM | 0.066 | 16.1% | - | - | - | 5544.0 |
| Merton | 0.198 | 9.5% | 85.8 | -0.16% | 1.32% | 5742.6 |

| | Mean-reversion speed | Long-run variance | Vol-of-vol | Correlation |
|---|---|---|---|---|
| Heston | 4.0 | 0.0186 | 0.61 | -0.18 |

The Merton jumps are small and frequent, about one every three trading days. They describe fat tails in general rather than rare crashes.

The models and estimators are derived in [`docs/stochastic_models_calibration.pdf`](docs/stochastic_models_calibration.pdf).

## Results

### Does volatility change?
The regression uses overlapping 21-day windows. It therefore finds a mean-reversion speed of about 12 and a vol-of-vol above zero even when volatility is constant. To see what the SMI estimates mean, we run the same calibration on simulated data (averages of 2,000 series):

| | Mean-reversion speed | Vol-of-vol |
|---|---|---|
| **SMI** | **4.0** | **0.61** |
| Simulated GBM | 12.2 | 0.24 |
| Simulated Merton (maximum likelihood) | 12.3 | 0.38 |
| Simulated Merton (rule of thumb: rare, large jumps) | 12.3 | 0.57 |

The speed is the main evidence for changing volatility: at most 1 in 2,000 simulated series has a speed as low as the SMI. Vol-of-vol is weaker evidence, because jumps raise it too: 36% of the series with rare, large jumps reach the SMI value.

### Backtest 2022-2025
| Level | Model | Breaches | Expected | Kupiec p | Christoffersen p | Mean loss on breach days | Mean ES forecast on those days |
|---|---|---|---|---|---|---|---|
| 95% | GBM | 29 | 50 | 0.001 | <0.001 | 2.54% | 2.07% |
| 95% | Merton | 32 | 50 | 0.005 | <0.001 | 2.46% | 2.43% |
| 95% | Heston | 64 | 50 | 0.054 | <0.001 | 1.79% | 1.47% |
| 99% | GBM | 14 | 10 | 0.235 | <0.001 | 3.31% | 2.68% |
| 99% | Merton | 6 | 10 | 0.167 | 0.025 | 4.28% | 3.67% |
| 99% | Heston | 29 | 10 | <0.001 | 0.009 | 2.33% | 1.92% |

A low Kupiec p-value means that the number of breaches is wrong. A low Christoffersen p-value means that breaches follow each other (clusters). The quantile loss, which scores the VaR forecasts on all days, is almost the same for the three models. As a check, Heston with a 5-day window has 73 breaches at 95% and 32 at 99%.

### Do the 29 Heston breaches show that jumps are needed?
No. The same backtest on simulated Heston markets **without** jumps was run, for 12 combinations of speed (2.5 to 8) and vol-of-vol (0.3 to 0.8), with 1,000 series each. The average number of breaches at 99% was between 17 and 31, instead of 10. With a vol-of-vol of 0.6 or more, 16% to 62% of the series had at least 29 breaches. The slow variance estimate alone can therefore explain the SMI result.

## Limits
- **Few breaches at 99%.** With about 10 expected breaches, a model that produces 1.5 times too many is detected only about a third of the time. The clustering test at 99% rests on 1 to 4 pairs of neighbouring breach days.
- **The 21-day variance is itself an estimate.** Even with constant volatility it gives about 15 breaches at 99% instead of 10.
- **This is a test of daily changing volatility, not of the full Heston model.** Vol-of-vol has little effect on a one-day VaR, because the variance of the next day is almost known the day before.
- **The Heston parameters depend on the variance window.** Shorter windows give a higher speed and vol-of-vol, also for simulated data with constant volatility.
- **The franc shock lowers the long-run variance of Heston.** The data starts with very high variance and ends with low variance, which pulls the estimate down. Starting the regression in March 2015 gives 0.0245 instead of 0.0186 (volatility 15.7% instead of 13.6%). The backtest keeps the main estimate.
- **Merton is fitted by maximum likelihood, Heston by a rougher regression.** A weaker result for Heston can partly come from its calibration.
- **The SMI excludes dividends**, so ex-dividend days look like small losses.
- **12 trading days are missing** from the Yahoo Finance data (11 in 2021, 1 in 2024) and are not filled in. They are listed in [`data/data.py`](data/data.py).

## How to run

### 1. Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data
The prices are not stored in this repository. This command downloads the daily closing prices of the SMI (`^SSMI`) from Yahoo Finance to `data/smi_daily.csv` and prints some checks:
```bash
python data/data.py
```
You should get 2,752 rows from 2015-01-05 to 2025-12-30. Yahoo may revise its data, so small differences are possible.

### 3. Reproduce the results
All results above are in [`notebooks/04_backtest.ipynb`](notebooks/04_backtest.ipynb). Run it from the `notebooks/` folder.

### 4. Simulate price paths
```bash
python main.py --model Merton --calibrated
python main.py --model GBM --mu 0.1 --sigma 0.3 --S0 100 --T 1.0
```
With `--calibrated`, the parameters are fitted on the SMI data for 2015-2021. The models are `GBM`, `OU`, `Heston` and `Merton`. Figures are saved in `plots/`.

### 5. Run the tests
```bash
python -m pytest
```

## Project structure
```text
stochastic-pricing/
│
├── data/           # download script (prices are not stored in the repository)
├── docs/           # mathematical derivations and model details
├── notebooks/      # calibration, risk analysis and backtest
├── plots/          # generated figures
├── src/            # simulation, calibration, analysis, backtest
├── tests/          # test functions
└── main.py         # CLI entry point
```

## Future work
- A model with both jumps and changing volatility (Bates)
- A faster variance estimate, such as a particle filter
- Comparing the models by out-of-sample log-likelihood, which uses all days and not only the breaches
- Recalibrating without the franc shock and without Covid
