# Stock Market Regime Detection

Detect hidden market regimes (calm trend, high volatility, sideways) from a price
series using a Gaussian Hidden Markov Model, then compare a simple
regime-aware strategy with buy-and-hold. No labels are used anywhere: the model
finds the phases of the market on its own.

## Why this exists

A single fixed strategy assumes the market behaves the same way all the time. It
does not. A trend-following rule does well while prices drift in one direction
and gets chopped up in a sideways, high-volatility stretch; a defensive rule
sits out the good years. If the market's phase could be identified as it
changes, the allocation could change with it.

That phase is not observable, so it is modelled as a hidden state. Returns are
the only thing we see; the state is inferred from them. This is exactly the
problem a Hidden Markov Model is built for.

## What it does

1. Downloads daily prices for one ticker (or reads a local CSV, or simulates a
   series when there is no data at all).
2. Turns prices into daily log returns.
3. Fits a Gaussian HMM with a few hidden states, learning the transition matrix
   and one mean/variance pair per state.
4. Decodes the most likely state sequence for the sample with Viterbi.
5. Names each state from its mean and variance: calm, volatile or trending.
6. Reports per-regime statistics and compares buy-and-hold with a strategy that
   only holds in the calm and trending regimes.
7. Saves the summaries as CSV and draws three charts.

## How it works, in plain language

**Hidden states.** The model assumes the market is in one of a small number of
regimes at any time. We never observe the regime, only the daily return it
produced. With three states the model usually settles on something like a quiet
upward-drifting phase, a noisy phase, and a turbulent phase.

**Transition matrix.** A square matrix whose entry *i, j* is the probability of
moving from regime *i* today to regime *j* tomorrow. The diagonal therefore
measures how sticky each regime is: a value near 1 means the regime tends to
persist, which is what makes the phases meaningful rather than noise.

**Emission distributions.** Each regime owns a Gaussian distribution over daily
log returns, described by a mean and a variance. The mean says whether the
regime drifts up or down; the variance says how noisy it is. Together with the
transition matrix these are all the parameters the model has.

**Baum-Welch as EM.** The regimes are latent, so the parameters cannot be
estimated in closed form. Baum-Welch is the Expectation-Maximisation algorithm
for this model: the E-step computes the probability of being in each state at
each time given the current parameters, and the M-step re-estimates the
transition matrix and the emission parameters from those probabilities. The two
steps repeat until the log-likelihood stops improving. EM only finds a local
optimum, so the fit is repeated from several starting points and the run with
the best log-likelihood is kept.

**Viterbi decoding.** Once the parameters are estimated, Viterbi finds the single
most likely state path through the whole series, by dynamic programming. The
result is one regime label per trading day, which is what the charts shade and
what the statistics are grouped by.

**Naming the regimes.** The state numbers themselves are arbitrary. Each state
is labelled by its own parameters: the lowest-variance state is `calm`, the
highest-variance state is `volatile`, and of the states in between the one with
the strongest drift is `trending`.

**The strategy comparison, without look-ahead.** The strategy is invested on day
*t* only if the regime decoded for day *t-1* is calm or trending, and sits in
cash otherwise. Using yesterday's regime keeps the backtest honest: today's
regime is not known before today's close.

## Repository structure

```
stock-market-regime-detection/
├── README.md
├── LICENSE
├── requirements.txt
├── config.yaml            # ticker, dates, regimes, iterations, seed, output dir
├── main.py                # runs the whole pipeline end to end
├── data_loader.py         # download / cache / local CSV / synthetic prices
├── hmm_model.py           # Gaussian HMM wrapper: fit, parameters, Viterbi, labels
├── regime_analysis.py     # per-regime statistics and strategy comparison
└── plot.py                # the three saved charts
```

Everything is flat at the repository root on purpose: `python main.py` works
from a fresh clone with no package installation step.

## Installation

```bash
git clone https://github.com/Geetansh023/stock-market-regime-detection.git
cd stock-market-regime-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9 or newer. `PyYAML` is in `requirements.txt` because `config.yaml` is
read with it.

## Usage

```bash
# Download the ticker from config.yaml and run the full pipeline
python main.py

# Use a local price file instead of downloading
python main.py --csv my_prices.csv

# Run with no data and no network, on a simulated regime-switching series
python main.py --synthetic

# Override settings without editing config.yaml
python main.py --ticker QQQ --start 2015-01-01 --end 2024-12-31 --n-regimes 3
```

| Flag | Meaning |
| --- | --- |
| `--config PATH` | YAML settings file (default: `config.yaml`) |
| `--csv PATH` | local price CSV with a date column and a close column |
| `--ticker SYMBOL` | override the ticker |
| `--start`, `--end` | override the date range (`YYYY-MM-DD`) |
| `--n-regimes N` | number of hidden states |
| `--n-iter N` | maximum EM iterations per starting point |
| `--random-state N` | seed for the model |
| `--output-dir PATH` | where the CSV summaries and charts go |
| `--refresh-cache` | ignore the cached price CSV and download again |
| `--synthetic` | simulate prices instead of downloading |
| `--synthetic-days N` | length of the simulated series |
| `--no-plots` | skip the charts |

## Where the data comes from

Prices come from Yahoo Finance through `yfinance`, using the ticker and dates in
`config.yaml`. The first successful download is cached as
`data/<TICKER>_<start>_<end>.csv`, and later runs read that cache instead of
hitting the network. `--refresh-cache` forces a fresh download.

A local CSV can be used instead with `--csv`. It needs a date column and a close
price column; the loader looks for `date` (or `datetime`) and one of
`close`, `adj close`, `price`, `last`, case-insensitively:

```csv
date,close
2015-01-02,205.43
2015-01-05,203.12
```

If there is no network and no cache, the loader stops with a clear message that
names the three ways forward: a local CSV, an existing cache, or `--synthetic`.

`--synthetic` generates a three-regime Markov-switching price series from a
fixed seed. It exists so the pipeline can be run and checked offline. It is not
market data, and nothing measured on it says anything about real markets.

## Outputs

Every run writes to the output directory (default `outputs/`, which is
gitignored):

| File | Contents |
| --- | --- |
| `regime_sequence.csv` | date, price, log return, state number and regime name for every day |
| `regime_statistics.csv` | per regime: days, share of days, mean daily return, annualised return and volatility, Sharpe, maximum drawdown, best and worst day |
| `strategy_comparison.csv` | buy-and-hold vs the regime-aware strategy: total return, CAGR, volatility, Sharpe, maximum drawdown, share of days invested |
| `transition_matrix.csv` | the learned transition probabilities, labelled by regime |
| `emission_parameters.csv` | mean, standard deviation, annualised drift and volatility, and persistence for each state |
| `price_regimes.png` | the price line with the background shaded by regime |
| `transition_matrix.png` | heatmap of the transition matrix |
| `strategy_comparison.png` | equity curves for buy-and-hold and the regime-aware strategy |

The console summary prints the same tables, the best log-likelihood found, a
silhouette score for how well the regimes separate in return space, and the
number of days spent in each regime.

### What the results look like

The price chart is one continuous line with coloured bands behind it: quiet
stretches come out in one colour, turbulent stretches in another, and the
transition matrix heatmap shows a bright diagonal when the regimes are sticky
(which is the usual outcome on daily equity data). The strategy chart puts the
two equity curves on the same axes, so the cost of sitting out the volatile
regime and the cost of missing part of a rally are both visible.

No performance figures are quoted in this README on purpose. Every number the
pipeline reports depends on the ticker, the date range, the number of regimes
and the seed, and the statistics describe the sample the model was fitted on.
Reproduce them by running the pipeline.

## Limitations

- The regimes are fitted on the whole sample and the decoded path uses the whole
  sample too, so the state sequence is smoothed rather than real-time. The
  strategy comparison is lagged by one day, but the model itself has still seen
  the full history.
- No transaction costs, slippage, dividends beyond adjusted closes, or risk-free
  rate. The Sharpe ratio assumes a zero risk-free rate.
- The number of regimes is fixed in advance. Compare log-likelihoods for two,
  three and four states before trusting a particular split.
- A Gaussian emission is a rough description of return distributions, which have
  fatter tails. The volatile state absorbs most of that.
- One asset, daily closes only. Nothing here is investment advice.

## Provenance

This repository is an independent, from-scratch implementation of the idea
described above, written by Geetansh Jain. It is not the original author's code:
the model wrapper, the data pipeline, the analysis and the charts here were
written separately, using `hmmlearn` for the HMM itself.

## License

MIT. See [LICENSE](LICENSE).
