"""Random seeds.

Every random choice (folds, splits, batches, ...) has a stream of its own, identified by
the run's seed and one of the numbers below. Changing one part of a run therefore does not
change the random choices of another.
"""

from __future__ import annotations

import numpy as np

# Stream numbers, one per kind of random choice.
NS_SOURCE_SPLIT = 1     # learning and validation rows of the source
NS_FOLD_SPLIT = 2       # learning and validation rows within a target fold
NS_REFLECT = 10         # reflection steps
NS_POOL_ORDER = 130     # order of the learning rows within a fold

# The fold number of source learning, which belongs to no target fold.
FOLD_SOURCE = -2


def _seed_parts(parts) -> list[int]:
    """Convert the numbers to the non-negative integers that NumPy expects."""
    return [int(part) & 0xFFFFFFFF for part in parts]


def derive_seed(*parts: int) -> int:
    """Combine several integers into one seed."""
    state = np.random.SeedSequence(_seed_parts(parts))
    return int(state.generate_state(1, dtype=np.uint32)[0] % (2**31 - 1))


def rng(*parts: int) -> np.random.Generator:
    """A random generator seeded by several integers."""
    return np.random.default_rng(np.random.SeedSequence(_seed_parts(parts)))
