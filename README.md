# Hierarchical Risk Parity vs Markowitz on a mixed equity–crypto universe

Does unsupervised machine learning build more robust portfolios than classical mean-variance optimisation when equities and crypto assets share the same book?

This project compares **Hierarchical Risk Parity (HRP)** (López de Prado, 2016) with **global minimum-variance Markowitz**, a **1/N** portfolio and a **60/40** benchmark. The universe is 37 assets: 30 S&P 500 stocks across sectors, 5 crypto assets, gold (GLD) and long Treasuries (TLT). The sample runs from 2019 to 2024 with daily data.

MSc in Economic Research (UNED), course *Computational Tools for Economic Research*, grade 9/10. Full report: [English](docs/report_en.pdf) · [Spanish, original](docs/report_es.pdf).

## Results

| Strategy | Total return | Volatility | Sharpe | Max drawdown | Sortino | Calmar | Daily VaR 95% |
|---|---|---|---|---|---|---|---|
| Markowitz (GMV) | 64.6% | 9.5% | 0.93 | −15.8% | 1.32 | 0.55 | −0.94% |
| **HRP** | **137.6%** | **12.0%** | **1.26** | **−19.0%** | **1.55** | **0.82** | **−1.03%** |
| 1/N | 417.1% | 21.8% | 1.37 | −32.8% | 1.63 | 0.96 | −1.82% |
| 60/40 | 97.2% | 12.8% | 0.95 | −25.8% | 1.22 | 0.47 | −1.25% |

**Bootstrap (10,000 resamples) 95% confidence interval for the Sharpe ratio:**
- HRP: [0.44, 2.12]
- Markowitz: [0.11, 1.73]

The lower bound for HRP is four times that of Markowitz.

**Main findings**
- **HRP beats minimum variance on risk-adjusted return.** Sharpe is 1.26 against 0.93, and Calmar is 0.82 against 0.55, which supports the stability argument for hierarchical estimators over a noisy covariance matrix.
- **Crypto is not a diversifier.** The minimum spanning tree and rolling correlations show crypto drifting into the tech-equity cluster: it behaves as a high-beta asset tied to liquidity, not as "digital gold".
- **The 1/N return is not efficiency.** It comes from full exposure to the momentum and fat tails of tech and crypto, at the cost of a −33% drawdown.

![Backtest](results/figures/grafico4_backtest.png)
![Minimum spanning tree](results/figures/grafico_extra_mst.png)

## Method

1. **Data:** adjusted closes from Yahoo Finance (`yfinance`), aligned to equity trading days, converted to simple returns.
2. **Market structure:**
   - correlation heatmap and hierarchical-clustering dendrogram;
   - minimum spanning tree (`networkx`);
   - PCA;
   - rolling BTC–equity correlation.
3. **Optimisation:** Markowitz minimum variance and HRP with [Riskfolio-Lib](https://riskfolio-lib.readthedocs.io).
4. **Backtest:** equity curves, drawdowns, Sharpe, Sortino, Calmar and VaR against 1/N and 60/40.
5. **Inference:**
   - bootstrap of the Sharpe ratio (10,000 resamples);
   - skewness and kurtosis of each strategy's returns.

## How to run

```bash
pip install -r requirements.txt
cd src
python data_loader.py            # downloads prices, writes datos_limpios_proyecto.csv
python fase2_visualizacion.py    # heatmap and dendrogram
python fase2_extra_topologia.py  # MST and PCA
python fase2_bonus_rolling.py    # rolling correlations
python fase3_optimizacion.py     # optimal weights
python fase4_backtest.py         # backtest and metrics
python fase5_bootstrap.py        # bootstrap of the Sharpe ratio
python fase6_skewness.py         # skewness and kurtosis
```

Outputs (figures and CSV tables) are written to `src/`. The versions used in the report are in `results/`.

## Structure

```
src/        Python scripts, run in the order above
results/    figures/ and tables/ from the run used in the report
docs/       full report in English (report_en.pdf) and the original in Spanish (report_es.pdf)
```

Code comments and output file names are in Spanish, as submitted for the course.
