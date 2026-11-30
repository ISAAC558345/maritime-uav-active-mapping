"""Named random streams.

Each stream is derived from the episode seed and a stable UTF-8 name.
Python's randomized ``hash()`` and the global NumPy random state are not used.
"""

from __future__ import annotations

import copy
import hashlib

import numpy as np


def named_generator(seed: int, name: str) -> np.random.Generator:
    """Return a generator that depends on ``seed`` and ``name`` only."""

    digest = hashlib.sha256(f"maritime_uav.physics:{name}".encode("utf-8")).digest()
    spawn = int.from_bytes(digest[:8], "little")
    sequence = np.random.SeedSequence([seed, spawn])
    return np.random.default_rng(sequence)


def clone_generator(generator: np.random.Generator) -> np.random.Generator:
    """Copy a generator without drawing from it."""

    cloned = np.random.default_rng()
    cloned.bit_generator.state = copy.deepcopy(generator.bit_generator.state)
    return cloned


def generator_token(generator: np.random.Generator) -> tuple[int, int, int]:
    """Return a comparable token for the bit-generator state."""

    state = generator.bit_generator.state["state"]
    return (int(state["state"]), int(state["inc"]), int(generator.bit_generator.state["has_uint32"]))
