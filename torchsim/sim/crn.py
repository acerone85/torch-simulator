"""Common random numbers (design §5).

Every draw of a run is a keyed hash of (seed, purpose, ...), not a shared generator. Torch,
B0 and B1 under the same seed therefore face the same failed views and the same link delays,
even though they send different messages.
"""

from __future__ import annotations

import hashlib


def u01(seed: int, *purpose: object) -> float:
    """A uniform draw in [0, 1), a pure function of (seed, purpose).

    The purpose parts are ints and strings, whose `repr` is canonical. The built-in `hash`
    is never used: it changes between interpreter runs.
    """
    data = repr((seed, purpose)).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big") / 2**64
