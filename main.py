"""Run the stock market regime detection pipeline end to end.

Examples
--------
    python main.py                          # download the ticker in config.yaml
    python main.py --csv prices.csv         # use a local price file
    python main.py --synthetic              # run on simulated prices, no network

The script fits a Gaussian hidden Markov model to daily log returns, decodes the
most likely regime for every day, prints per-regime statistics and a strategy
comparison, and writes CSV summaries plus three charts to the output directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

import plot
from data_loader import (
    DataUnavailableError,
    compute_log_returns,
    generate_synthetic_prices,
    load_prices,
)
from hmm_model import RegimeHMM
from regime_analysis import regime_separation_score, regime_statistics, strategy_comparison

DEFAULT_CONFIG: Dict[str, Any] = {
    "ticker": "SPY",
    "start_date": "2010-01-01",
    "end_date": "2024-12-31",
    "n_regimes": 3,
    "n_iter": 100,
    "random_state": 42,
    "output_dir": "outputs",
    "data_dir": "data",
}

# Regimes the simple strategy stays invested in.
HOLD_REGIMES = ("calm", "trending")

# Below this many return observations the fit is not worth printing.
MIN_OBSERVATIONS = 100


def load_config(path: str) -> Dict[str, Any]:
    """Read config.yaml and fill in any setting it leaves out."""
    config_path = Path(path)
    if not config_path.exists():
        raise SystemExit(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"{config_path} must contain a mapping of settings")

    config = dict(DEFAULT_CONFIG)
    config.update({key: value for key, value in raw.items() if value is not None})
    return config


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect hidden market regimes with a Gaussian HMM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")),
                        help="YAML file with the pipeline settings")
    parser.add_argument("--csv", default=None,
                        help="local price CSV with a date column and a close column")
    parser.add_argument("--ticker", default=None, help="override the ticker symbol")
    parser.add_argument("--start", default=None, help="override the start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="override the end date (YYYY-MM-DD)")
    parser.add_argument("--n-regimes", type=int, default=None, help="number of hidden regimes")
    parser.add_argument("--n-iter", type=int, default=None, help="maximum EM iterations")
    parser.add_argument("--random-state", type=int, default=None, help="seed for the model")
    parser.add_argument("--output-dir", default=None, help="where charts and CSV summaries go")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="ignore the cached price CSV and download again")
    parser.add_argument("--synthetic", action="store_true",
                        help="run on simulated prices instead of downloading anything")
    parser.add_argument("--synthetic-days", type=int, default=2600,
                        help="length of the simulated series in business days")
    parser.add_argument("--no-plots", action="store_true", help="skip chart generation")
    return parser.parse_args(argv)


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Let command line flags win over config.yaml."""
    overrides = {
        "ticker": args.ticker,
        "start_date": args.start,
        "end_date": args.end,
        "n_regimes": args.n_regimes,
        "n_iter": args.n_iter,
        "random_state": args.random_state,
        "output_dir": args.output_dir,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config


def load_price_series(config: Dict[str, Any], args: argparse.Namespace):
    """Return (prices, description of where they came from)."""
    if args.synthetic:
        prices = generate_synthetic_prices(
            n_days=int(args.synthetic_days),
            seed=int(config["random_state"]),
        )
        return prices, f"simulated three-regime prices ({len(prices)} business days)"

    prices = load_prices(
        ticker=str(config["ticker"]),
        start=str(config["start_date"]),
        end=str(config["end_date"]),
        data_dir=str(config["data_dir"]),
        csv_path=args.csv,
        refresh=args.refresh_cache,
    )
    if args.csv:
        return prices, f"local CSV {args.csv} ({len(prices)} rows)"
    return prices, f"{config['ticker']} daily closes, downloaded or read from cache"


def save_outputs(
    output_dir: Path,
    model: RegimeHMM,
    returns: pd.Series,
    prices: pd.Series,
    states,
    labels: List[str],
    statistics: pd.DataFrame,
    metrics: pd.DataFrame,
    make_plots: bool,
) -> List[str]:
    """Write the CSV summaries and the charts, returning the files written."""
    written: List[str] = []

    sequence = pd.DataFrame(
        {
            "price": prices.reindex(returns.index).to_numpy(dtype=float),
            "log_return": returns.to_numpy(dtype=float),
            "state": states,
            "regime": labels,
        },
        index=returns.index,
    )
    sequence.index.name = "date"
    for name, frame in (
        ("regime_sequence.csv", sequence),
        ("regime_statistics.csv", statistics),
        ("strategy_comparison.csv", metrics),
        ("transition_matrix.csv", model.transition_matrix()),
        ("emission_parameters.csv", model.emission_parameters()),
    ):
        target = output_dir / name
        frame.to_csv(target)
        written.append(str(target))

    if make_plots:
        written.append(
            plot.plot_price_regimes(
                prices.reindex(returns.index),
                labels,
                str(output_dir / "price_regimes.png"),
            )
        )
        written.append(
            plot.plot_transition_matrix(
                model.transition_matrix(),
                str(output_dir / "transition_matrix.png"),
            )
        )
        _, curves = strategy_comparison(returns, states, model.state_labels, HOLD_REGIMES)
        written.append(
            plot.plot_strategy_comparison(curves, str(output_dir / "strategy_comparison.png"))
        )
    return written


def run(args: argparse.Namespace) -> int:
    config = apply_overrides(load_config(args.config), args)
    output_dir = Path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        prices, source = load_price_series(config, args)
    except DataUnavailableError as exc:
        print(f"Could not load price data: {exc}", file=sys.stderr)
        print("Options: pass --csv with a local price file, or run --synthetic "
              "to exercise the pipeline with no data at all.", file=sys.stderr)
        return 1

    returns = compute_log_returns(prices)
    if len(returns) < MIN_OBSERVATIONS:
        print(
            f"Only {len(returns)} return observations after cleaning; "
            f"need at least {MIN_OBSERVATIONS}. Widen the date range.",
            file=sys.stderr,
        )
        return 1

    print("=" * 78)
    print("Stock market regime detection")
    print("=" * 78)
    print(f"Data source      : {source}")
    print(f"Period           : {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"Observations     : {len(returns)} daily log returns")
    print(f"Regimes requested: {config['n_regimes']}")
    print(f"EM iterations    : up to {config['n_iter']} (seed {config['random_state']})")

    try:
        model = RegimeHMM(
            n_regimes=int(config["n_regimes"]),
            n_iter=int(config["n_iter"]),
            random_state=int(config["random_state"]),
        ).fit(returns)
    except ValueError as exc:
        print(f"Model could not be fitted: {exc}", file=sys.stderr)
        return 1

    states = model.decode(returns)
    labels = [model.state_labels[int(state)] for state in states]

    print()
    print(model.describe())

    statistics = regime_statistics(returns, states, model.state_labels)
    print()
    print("Per-regime statistics (daily log returns, annualised where noted):")
    print(statistics.to_string(float_format=lambda value: f"{value: .4f}"))

    metrics, curves = strategy_comparison(returns, states, model.state_labels, HOLD_REGIMES)
    print()
    print(f"Strategy comparison (invested in: {', '.join(HOLD_REGIMES)}; "
          "signal lags one day so there is no look-ahead):")
    print(metrics.to_string(float_format=lambda value: f"{value: .4f}"))

    separation = regime_separation_score(returns, states, random_state=int(config["random_state"]))
    if separation == separation:  # not NaN
        print()
        print(f"Regime separation (silhouette score on returns): {separation:.4f}")

    written = save_outputs(
        output_dir=output_dir,
        model=model,
        returns=returns,
        prices=prices,
        states=states,
        labels=labels,
        statistics=statistics,
        metrics=metrics,
        make_plots=not args.no_plots,
    )

    print()
    print("Regime counts:")
    counts = pd.Series(labels, index=returns.index).value_counts()
    for regime, count in counts.items():
        print(f"  {regime:<10} {count:>5} days ({count / len(labels):.1%})")

    print()
    print("Files written:")
    for path in written:
        print(f"  {path}")
    print()
    print("Done.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
