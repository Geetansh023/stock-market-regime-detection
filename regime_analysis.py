"""Per-regime statistics and a simple regime-aware strategy comparison.

Everything here is computed from the decoded regime sequence, so the numbers
describe the same sample the model was fitted on. They are descriptive
statistics, not out-of-sample results.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

TRADING_DAYS = 252


def _labels_array(states: np.ndarray, state_labels: Optional[Dict[int, str]]) -> np.ndarray:
    """Map each state number to its regime name."""
    states = np.asarray(states, dtype=int)
    if state_labels:
        return np.array([state_labels.get(int(state), f"state_{int(state)}") for state in states])
    return np.array([f"state_{int(state)}" for state in states])


def _annualised_return(returns: pd.Series) -> float:
    """Compound annual growth rate of a daily return series."""
    if returns.empty:
        return 0.0
    growth = float(np.exp(np.sum(np.log1p(returns.to_numpy(dtype=float)))))
    years = len(returns) / TRADING_DAYS
    if years <= 0 or growth <= 0:
        return 0.0
    return growth ** (1.0 / years) - 1.0


def _annualised_volatility(returns: pd.Series) -> float:
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def _sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio with a zero risk-free rate."""
    if len(returns) < 2:
        return 0.0
    deviation = float(returns.std(ddof=1))
    if not np.isfinite(deviation) or deviation == 0.0:
        return 0.0
    return float(returns.mean() / deviation * np.sqrt(TRADING_DAYS))


def _max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough fall inside a return series (negative or zero)."""
    if returns.empty:
        return 0.0
    equity = (1.0 + returns.to_numpy(dtype=float)).cumprod()
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))


def regime_statistics(
    returns: pd.Series,
    states: np.ndarray,
    state_labels: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    """Summarise each regime: days, return, volatility, Sharpe and drawdown."""
    returns = pd.Series(returns, dtype=float)
    states = np.asarray(states, dtype=int)
    if len(returns) != len(states):
        raise ValueError("returns and states must have the same length")

    labels = _labels_array(states, state_labels)
    total = len(returns)
    rows = []
    for state in sorted(set(states.tolist())):
        mask = states == state
        regime_returns = returns[mask]
        rows.append(
            {
                "state": int(state),
                "regime": labels[mask][0],
                "days": int(mask.sum()),
                "share_of_days": float(mask.sum() / total),
                "mean_daily_return": float(regime_returns.mean()),
                "annual_return": _annualised_return(regime_returns),
                "annual_volatility": _annualised_volatility(regime_returns),
                "sharpe": _sharpe(regime_returns),
                "max_drawdown": _max_drawdown(regime_returns),
                "best_day": float(regime_returns.max()),
                "worst_day": float(regime_returns.min()),
            }
        )

    frame = pd.DataFrame(rows).set_index("regime")
    return frame.sort_values("annual_volatility")


def regime_signals(
    states: np.ndarray,
    state_labels: Optional[Dict[int, str]] = None,
    hold_regimes: Sequence[str] = ("calm", "trending"),
) -> np.ndarray:
    """Exposure per day: 1 while invested, 0 while in cash.

    The decision for day ``t`` uses the regime decoded for day ``t - 1`` only.
    That lag keeps the backtest honest: the state of day ``t`` is not known
    before day ``t`` closes. The first day is always in cash.
    """
    labels = _labels_array(states, state_labels)
    exposure = np.zeros(len(labels), dtype=float)
    for day in range(1, len(labels)):
        exposure[day] = 1.0 if labels[day - 1] in hold_regimes else 0.0
    return exposure


def _summary_row(name: str, returns: pd.Series, exposure: float) -> Dict[str, float]:
    strategy_returns = pd.Series(returns.to_numpy(dtype=float), index=returns.index)
    return {
        "strategy": name,
        "total_return": float(np.exp(np.sum(np.log1p(strategy_returns.to_numpy()))) - 1.0),
        "cagr": _annualised_return(strategy_returns),
        "annual_volatility": _annualised_volatility(strategy_returns),
        "sharpe": _sharpe(strategy_returns),
        "max_drawdown": _max_drawdown(strategy_returns),
        "exposure": float(exposure),
    }


def strategy_comparison(
    returns: pd.Series,
    states: np.ndarray,
    state_labels: Optional[Dict[int, str]] = None,
    hold_regimes: Sequence[str] = ("calm", "trending"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare buy-and-hold with a strategy that sits out one regime.

    Returns
    -------
    metrics
        One row per strategy with total return, CAGR, volatility, Sharpe,
        maximum drawdown and the share of days invested.
    curves
        Daily equity curves, both starting at 1.0.
    """
    returns = pd.Series(returns, dtype=float)
    exposure = regime_signals(states, state_labels, hold_regimes)
    strategy_returns = returns * exposure

    buy_and_hold = _summary_row("buy_and_hold", returns, 1.0)
    regime_aware = _summary_row(
        f"regime_aware (invested in {', '.join(hold_regimes)})",
        strategy_returns,
        float(exposure.mean()),
    )
    metrics = pd.DataFrame([buy_and_hold, regime_aware]).set_index("strategy")

    curves = pd.DataFrame(
        {
            "buy_and_hold": (1.0 + returns.to_numpy(dtype=float)).cumprod(),
            "regime_aware": (1.0 + strategy_returns.to_numpy(dtype=float)).cumprod(),
        },
        index=returns.index,
    )
    return metrics, curves


def regime_separation_score(
    returns: pd.Series, states: np.ndarray, sample_size: int = 5000, random_state: int = 42
) -> float:
    """Silhouette score of the regimes in one-dimensional return space.

    Higher means the regimes sit further apart in return space. It is a rough
    diagnostic of how distinct the learned states are, not a performance figure.
    """
    features = np.asarray(returns, dtype=float).reshape(-1, 1)
    labels = np.asarray(states, dtype=int)
    n_labels = len(set(labels.tolist()))
    if n_labels < 2 or len(labels) <= n_labels:
        return float("nan")
    try:
        return float(
            silhouette_score(
                features,
                labels,
                sample_size=min(sample_size, len(labels)),
                random_state=random_state,
            )
        )
    except ValueError:
        return float("nan")
