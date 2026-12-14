"""A Gaussian Hidden Markov Model for market regime detection.

The model is trained without labels. It sees only daily log returns and learns a
small number of hidden states. Each state has a Gaussian emission (a mean and a
variance) and the transition matrix says how likely the market is to move from
one state to another. Baum-Welch, the EM algorithm inside ``hmmlearn``,
estimates those parameters; Viterbi decoding returns the most likely state
sequence for a given series.

The raw state numbers mean nothing on their own, so each one is labelled by its
mean and variance: the lowest-variance state is "calm", the highest-variance
state is "volatile", and the state in between with the strongest drift is
"trending".
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

TRADING_DAYS = 252


def label_states(emissions: pd.DataFrame) -> Dict[int, str]:
    """Give each hidden state a readable name from its mean and variance.

    The rule is simple and always the same: the quietest state (lowest
    variance) is "calm", the noisiest state (highest variance) is "volatile",
    and of the states in between the one with the strongest drift is
    "trending". With two states you get calm and volatile; with three you get
    all three; any further states are named ``state_<n>``.

    Parameters
    ----------
    emissions
        Frame indexed by state number with at least ``mean`` and ``variance``
        columns, as returned by :meth:`RegimeHMM.emission_parameters`.

    Returns
    -------
    dict
        State number to label.
    """
    states = [int(state) for state in emissions.index]
    if not states:
        return {}

    by_variance = emissions["variance"].sort_values()
    labels: Dict[int, str] = {}

    calm_state = int(by_variance.index[0])
    labels[calm_state] = "calm"

    if len(states) > 1:
        volatile_state = int(by_variance.index[-1])
        labels[volatile_state] = "volatile"

        middle = [state for state in states if state not in (calm_state, volatile_state)]
        if middle:
            trending_state = max(
                middle, key=lambda state: abs(emissions.loc[state, "mean"])
            )
            labels[trending_state] = "trending"
            for state in middle:
                if state != trending_state:
                    labels[state] = "calm"

    for state in states:
        labels.setdefault(state, f"state_{state}")
    return labels


class RegimeHMM:
    """Thin wrapper around ``hmmlearn``'s Gaussian HMM for return series."""

    def __init__(
        self,
        n_regimes: int = 3,
        n_iter: int = 100,
        random_state: int = 42,
        covariance_type: str = "full",
        tol: float = 1e-4,
        n_init: int = 5,
    ) -> None:
        if n_regimes < 1:
            raise ValueError("n_regimes must be at least 1")
        self.n_regimes = int(n_regimes)
        self.n_iter = int(n_iter)
        self.random_state = int(random_state)
        self.covariance_type = covariance_type
        self.n_init = max(1, int(n_init))
        self.tol = float(tol)
        self.model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
            tol=tol,
        )
        self.state_labels: Dict[int, str] = {}
        self.log_likelihood: float = float("-inf")
        self._fitted = False

    # ------------------------------------------------------------------ fitting
    def _as_matrix(self, returns: pd.Series) -> np.ndarray:
        values = np.asarray(returns, dtype=float).reshape(-1, 1)
        if not np.isfinite(values).all():
            raise ValueError("returns contain NaN or infinite values")
        if values.shape[0] <= self.n_regimes:
            raise ValueError(
                f"need more than {self.n_regimes} observations to fit "
                f"{self.n_regimes} regimes, got {values.shape[0]}"
            )
        return values

    def fit(self, returns: pd.Series) -> "RegimeHMM":
        """Estimate the model with Baum-Welch (EM) and label the states.

        EM only finds a local optimum, so the fit is repeated from several
        starting points and the run with the highest log-likelihood is kept.
        ``random_state`` seeds the first attempt and the rest follow from it,
        which keeps a whole run reproducible.
        """
        matrix = self._as_matrix(returns)
        best_model: Optional[GaussianHMM] = None
        best_score = float("-inf")

        for attempt in range(self.n_init):
            candidate = GaussianHMM(
                n_components=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=self.random_state + attempt,
                tol=self.tol,
            )
            with np.errstate(all="ignore"):
                candidate.fit(matrix)
                score = float(candidate.score(matrix))
            if np.isfinite(score) and score > best_score:
                best_model, best_score = candidate, score

        if best_model is None:
            raise ValueError(
                "every EM run produced a non-finite log-likelihood; "
                "the return series is probably degenerate"
            )

        self.model = best_model
        self.log_likelihood = best_score
        self._fitted = True
        self.state_labels = label_states(self.emission_parameters())
        return self

    def _require_fit(self) -> None:
        if not self._fitted:
            raise RuntimeError("the model is not fitted yet; call fit() first")

    # ---------------------------------------------------------------- decoding
    def decode(self, returns: pd.Series) -> np.ndarray:
        """Return the most likely hidden state for every observation (Viterbi)."""
        self._require_fit()
        return self.model.predict(self._as_matrix(returns))

    def decode_labels(self, returns: pd.Series) -> np.ndarray:
        """Return the regime name for every observation."""
        states = self.decode(returns)
        return np.array([self.state_labels[int(state)] for state in states])

    # ------------------------------------------------------------- parameters
    def state_names(self) -> List[str]:
        """Regime name for each state, in state order."""
        self._require_fit()
        return [self.state_labels[state] for state in range(self.n_regimes)]

    def transition_matrix(self) -> pd.DataFrame:
        """Transition probabilities as a frame indexed and columned by regime."""
        self._require_fit()
        names = self.state_names()
        return pd.DataFrame(self.model.transmat_, index=names, columns=names)

    def emission_parameters(self) -> pd.DataFrame:
        """Mean, variance and persistence of each hidden state.

        Returns are daily log returns, so the annualised columns multiply the
        daily figures by ``TRADING_DAYS`` and its square root.
        """
        self._require_fit()
        means = self.model.means_.reshape(-1)
        variances = self.model.covars_.reshape(self.n_regimes, -1)[:, 0]
        persistence = np.diag(self.model.transmat_)

        frame = pd.DataFrame(
            {
                "state": np.arange(self.n_regimes),
                "mean": means,
                "variance": variances,
                "std": np.sqrt(variances),
                "mean_annual": means * TRADING_DAYS,
                "vol_annual": np.sqrt(variances) * np.sqrt(TRADING_DAYS),
                "persistence": persistence,
            }
        ).set_index("state")
        frame.index.name = "state"
        return frame

    def start_probabilities(self) -> pd.Series:
        """Initial state distribution learned by the model."""
        self._require_fit()
        return pd.Series(self.model.startprob_, index=self.state_names(), name="start_probability")

    def describe(self) -> str:
        """Human readable summary of the fitted model."""
        self._require_fit()
        emissions = self.emission_parameters().copy()
        emissions.insert(0, "regime", self.state_names())
        return (
            f"Best log-likelihood: {self.log_likelihood:.2f}\n\n"
            "Emission parameters (daily log returns):\n"
            + emissions[["regime", "mean", "std", "mean_annual", "vol_annual", "persistence"]]
            .to_string(float_format=lambda value: f"{value: .6f}")
            + "\n\nTransition matrix (rows: from, columns: to):\n"
            + self.transition_matrix().to_string(float_format=lambda value: f"{value: .4f}")
        )
