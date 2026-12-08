from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable


def active_window_size(
    dataset_size: int,
    stage: int,
    num_stages: int,
    alpha_w: float,
) -> int:
    """Number of ranked samples visible at a one-indexed curriculum stage.

    Implements Eq. ``stage_window`` in the paper's CUL Scheduler section.
    """

    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if num_stages <= 0:
        raise ValueError("num_stages must be positive")
    if not 1 <= stage <= num_stages:
        raise ValueError("stage must be in [1, num_stages]")
    if not 0 < alpha_w <= 1:
        raise ValueError("alpha_w must be in (0, 1]")
    opening_stages = max(1, math.ceil(alpha_w * num_stages))
    fraction = min(stage / float(opening_stages), 1.0)
    return max(1, min(dataset_size, math.ceil(dataset_size * fraction)))


@dataclass
class ExposureAwareScheduler:
    """Expanding-window and inverse-exposure sampler from the paper.

    Window admission follows Eq. ``stage_window`` and sampling weights follow
    Eq. ``exposure_sampling``.
    """

    ranked_indices: Iterable[int]
    num_stages: int
    alpha_w: float
    seed: int
    exposure_counts: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        self.ranked_indices = list(self.ranked_indices)
        if not self.ranked_indices:
            raise ValueError("ranked_indices cannot be empty")
        if len(set(self.ranked_indices)) != len(self.ranked_indices):
            raise ValueError("ranked_indices must not contain duplicates")
        active_window_size(
            len(self.ranked_indices), 1, self.num_stages, self.alpha_w
        )
        self.exposure_counts = {index: 0 for index in self.ranked_indices}
        self._rng = random.Random(self.seed)

    def active_indices(self, stage: int) -> list[int]:
        count = active_window_size(
            len(self.ranked_indices), stage, self.num_stages, self.alpha_w
        )
        return self.ranked_indices[:count]

    def draw(self, stage: int, batch_size: int) -> list[int]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        active = self.active_indices(stage)
        weights = [1.0 / (self.exposure_counts[index] + 1.0) for index in active]
        selected = self._rng.choices(active, weights=weights, k=batch_size)
        for index in selected:
            self.exposure_counts[index] += 1
        return selected

    def build_schedule(self, draws_per_stage: int) -> list[list[int]]:
        if draws_per_stage <= 0:
            raise ValueError("draws_per_stage must be positive")
        return [
            self.draw(stage, draws_per_stage)
            for stage in range(1, self.num_stages + 1)
        ]
