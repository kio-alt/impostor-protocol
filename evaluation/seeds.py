"""Reproducible episode seeds with disjoint training and evaluation ranges."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

import numpy as np

Split = Literal["train", "eval"]


@dataclass(frozen=True)
class SeedRanges:
    """Half-open seed ranges ``[start, start + size)``; train and eval never overlap."""

    size: int = 2**30
    train_start: int = 0
    eval_start: int = 2**30

    def __post_init__(self) -> None:
        lo, hi = sorted((self.train_start, self.eval_start))
        if lo + self.size > hi:
            raise ValueError("train and eval seed ranges overlap")

    def start(self, split: Split) -> int:
        return self.train_start if split == "train" else self.eval_start


SPLIT_IDS: dict[str, int] = {"train": 0, "eval": 1}


def episode_seeds(run_seed: int, n: int, split: Split, ranges: SeedRanges = SeedRanges()) -> list[int]:
    """``n`` distinct env seeds for ``split``, fully determined by ``run_seed``."""
    if split not in SPLIT_IDS:
        raise ValueError(f"unknown split: {split}")
    rng = np.random.default_rng([run_seed, SPLIT_IDS[split]])
    offsets = rng.choice(ranges.size, size=n, replace=False)
    return [ranges.start(split) + int(o) for o in offsets]


def policy_seeds(run_seed: int, n: int) -> list[int]:
    """Independent integer seeds for ``n`` policies of one run."""
    return [int(s) for s in np.random.SeedSequence([run_seed, 2]).generate_state(n)]


def split_of(seed: int, ranges: SeedRanges = SeedRanges()) -> Split | None:
    """Which split an env seed belongs to (None if neither)."""
    for split in ("train", "eval"):
        if ranges.start(split) <= seed < ranges.start(split) + ranges.size:
            return split
    return None
