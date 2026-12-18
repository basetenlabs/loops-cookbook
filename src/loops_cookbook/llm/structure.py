"""Fingerprints and copies of plain JSON-shaped values, made in native code.

The client compares and copies a conversation's tool declarations and history on the
event loop for every generation. ``marshal`` format version 2 writes a value of exact
builtin types as bytes that depend only on its structure. It has no back-references,
so it ignores which objects are shared, and it has no interning marks, so it ignores
which strings are interned. The bytes keep a dict's key order and tell ``1``, ``1.0``,
``True``, ``0.0``, ``-0.0``, a list and a tuple apart. They also tell NaNs of opposite
sign apart, which render alike, so unequal fingerprints do not prove a difference.
``marshal`` refuses any subclass of a builtin type, so such a value is never given a
fingerprint.
"""

from __future__ import annotations

import json
import marshal
from copy import deepcopy
from hashlib import sha256
from typing import Any

_FORMAT_VERSION = 2


def fingerprint(value: object) -> bytes | None:
    """Return a digest that is equal for two values only if they have the same structure.

    There is no fingerprint for a value ``marshal`` refuses, such as a subclass of a
    builtin type, and the caller compares it the long way. ``marshal`` also writes sets,
    complex numbers and buffer objects such as ``bytearray``, so a fingerprint does not
    prove a value is JSON. Use ``json_fingerprint`` for that.
    """
    try:
        return sha256(marshal.dumps(value, _FORMAT_VERSION)).digest()
    except ValueError:
        return None


def json_fingerprint(value: object) -> bytes | None:
    """Return ``fingerprint(value)``, but only for a value that JSON can also write.

    That leaves out bytes, sets and any other type that ``marshal`` writes but that a
    declaration read by a chat template never holds.
    """
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return None
    return fingerprint(value)


def plain_copy[T](value: T) -> T:
    """Return a copy of ``value`` that ``deepcopy`` would also make, as fast as native code can.

    A value that ``marshal`` refuses goes through ``deepcopy``. ``marshal`` writes a
    buffer object such as ``bytearray`` as ``bytes``, so give this only JSON-shaped
    values, such as tool declarations.
    """
    try:
        copied: Any = marshal.loads(marshal.dumps(value, _FORMAT_VERSION))
    except ValueError:
        return deepcopy(value)
    return copied
