"""Internal JSON serializer for corehydropy specs and options.

Uses RFC 8259 strict mode (`allow_nan=False`) and coerces NumPy scalar/array types to plain
Python primitives so specs never emit non-standard `NaN`/`Infinity` tokens or raise
`TypeError: Object of type int64 is not JSON serializable`.
"""

from __future__ import annotations

import json

import numpy as np


def _json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_spec(obj) -> str:
    """Serialize `obj` to strict RFC 8259 JSON, rejecting NaN/Infinity cleanly."""
    try:
        return json.dumps(obj, allow_nan=False, default=_json_default)
    except ValueError as exc:
        raise ValueError(f"spec values must be finite ({exc})") from None
