from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np


Orientation = Literal["asc", "desc"]


@dataclass(frozen=True)
class PriorityScores:
    """All intermediate values used to construct the CUL priority score."""

    forget_raw: np.ndarray
    retain_raw: np.ndarray
    forget_rank: np.ndarray
    retain_rank: np.ndarray
    oriented_forget: np.ndarray
    log_retain: np.ndarray
    retain_gate: np.ndarray
    priority: np.ndarray
    sorted_indices: np.ndarray
    epsilon: float
    q1: float
    q3: float
    iqr: float
    threshold: float
    orientation: Orientation
    lambda_weight: float


def _as_finite_vector(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def rank_normalize(values: Iterable[float]) -> np.ndarray:
    """Stable ascending rank normalization to [0, 1].

    Implements Eq. ``normalized_scores`` in the paper (CUL Score,
    Priority score paragraph).

    Ties are resolved by their original row order so score files remain fully
    deterministic and contain a valid total order.
    """

    array = _as_finite_vector(values, "values")
    n = len(array)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.lexsort((np.arange(n, dtype=np.int64), array))
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return ranks / float(n - 1)


def targeted_output_gap(
    original_logprob: float,
    target_logprob: float,
) -> float:
    """Return the targeted output-space score from Eq. ``score_output``.

    The score is the initial mean answer-token log-probability of the
    original response minus that of the desired response. Negative values
    are meaningful: they indicate that the desired response already has
    stronger model support, so the gap must not be clipped at zero.
    """

    values = _as_finite_vector(
        [original_logprob, target_logprob],
        "targeted output log-probabilities",
    )
    return float(values[0] - values[1])


def compose_priority_scores(
    forget_scores: Iterable[float],
    retain_scores: Iterable[float],
    *,
    orientation: Orientation,
    lambda_weight: float,
    gate_kappa: float,
    epsilon: float,
) -> PriorityScores:
    """Construct the paper's gated dual-objective CUL score.

    Smaller returned priority values are presented earlier. ``forget_scores``
    contains the method-aware gap to the forgetting goal, while
    ``retain_scores`` contains non-negative retain-interference estimates.

    Paper mapping:
    - Eqs. ``normalized_scores`` and ``oriented_forget_score``: ranks and
      the asc/desc orientation;
    - Eqs. ``retain_statistics`` and ``retain_quantile_gate``: the robust
      log-IQR gate;
    - Eq. ``priority_score``: the final gated sum.

    """

    forget_raw = _as_finite_vector(forget_scores, "forget_scores")
    retain_raw = _as_finite_vector(retain_scores, "retain_scores")
    if len(forget_raw) != len(retain_raw):
        raise ValueError("forget_scores and retain_scores must have equal length")
    if not len(forget_raw):
        raise ValueError("score vectors cannot be empty")
    if orientation not in {"asc", "desc"}:
        raise ValueError(f"unsupported orientation: {orientation}")
    if lambda_weight < 0:
        raise ValueError("lambda_weight must be non-negative")
    if gate_kappa < 0:
        raise ValueError("gate_kappa must be non-negative")
    if (retain_raw < 0).any():
        raise ValueError("retain_scores must be non-negative")

    forget_rank = rank_normalize(forget_raw)
    retain_rank = rank_normalize(retain_raw)
    oriented_forget = forget_rank if orientation == "asc" else 1.0 - forget_rank

    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    log_retain = np.log(retain_raw + epsilon)
    q1, q3 = (float(x) for x in np.quantile(log_retain, [0.25, 0.75]))
    iqr = q3 - q1
    threshold = q3 + float(gate_kappa) * iqr
    retain_gate = log_retain > threshold
    priority = (
        oriented_forget
        + float(lambda_weight) * retain_gate.astype(np.float64) * retain_rank
    )
    sorted_indices = np.lexsort((np.arange(len(priority)), priority))

    return PriorityScores(
        forget_raw=forget_raw,
        retain_raw=retain_raw,
        forget_rank=forget_rank,
        retain_rank=retain_rank,
        oriented_forget=oriented_forget,
        log_retain=log_retain,
        retain_gate=retain_gate,
        priority=priority,
        sorted_indices=sorted_indices,
        epsilon=epsilon,
        q1=q1,
        q3=q3,
        iqr=iqr,
        threshold=threshold,
        orientation=orientation,
        lambda_weight=float(lambda_weight),
    )
