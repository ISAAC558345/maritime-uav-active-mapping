"""Named random streams.

Each stream is derived from the episode seed and a stable UTF-8 name.
Python's randomized ``hash()`` and the global NumPy random state are not used.
"""

from __future__ import annotations

import copy
import hashlib

import numpy as np


def seed_entropy(seed: int) -> int:
    """Map a signed Python int to the non-negative entropy of one stream.

    Non-negative seeds are unchanged, so existing streams stay valid.
    A negative seed contributes the unsigned value of its low 64 bits,
    the two's-complement bit pattern. ``-1`` maps to ``2**64 - 1``.
    """

    if type(seed) is not int:
        raise TypeError("seed must be an int")
    if seed < 0:
        return seed & ((1 << 64) - 1)
    return seed


def named_generator(seed: int, name: str) -> np.random.Generator:
    """Return a generator that depends on ``seed`` and ``name`` only."""

    digest = hashlib.sha256(f"maritime_uav.physics:{name}".encode("utf-8")).digest()
    spawn = int.from_bytes(digest[:8], "little")
    sequence = np.random.SeedSequence([seed_entropy(seed), spawn])
    return np.random.default_rng(sequence)


def stable_key_generator(seed: int, *parts: object) -> np.random.Generator:
    """Return a deterministic generator keyed by ``(seed, *parts)``.

    Used for counterfactual branch pairing so that differing branch action
    orders never shift or contaminate random draws across paired worlds,
    entities, or events.
    """

    key = "|".join(str(part) for part in parts)
    return named_generator(seed, f"stable:{key}")


def clone_generator(generator: np.random.Generator) -> np.random.Generator:
    """Copy a generator without drawing from it."""

    cloned = np.random.default_rng()
    cloned.bit_generator.state = copy.deepcopy(generator.bit_generator.state)
    return cloned


def generator_token(generator: np.random.Generator) -> tuple[int, int, int]:
    """Return a comparable token for the bit-generator state."""

    state = generator.bit_generator.state["state"]
    return (int(state["state"]), int(state["inc"]), int(generator.bit_generator.state["has_uint32"]))
