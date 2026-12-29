"""Shared strict input for CLI and Python consumers of the R93 contracts."""
import json
import math
from pathlib import Path

from .contracts import ContractRejected


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractRejected("R93_DUPLICATE_JSON_PROPERTY:" + key)
        result[key] = value
    return result


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ContractRejected("R93_NONFINITE_JSON_NUMBER")
    return number


def read_json(path):
    """Reject oversized, duplicate-key and nonfinite contract documents."""
    return _read_bounded(path, 16 * 1024 * 1024, "R93_OVERSIZED_MANIFEST")


def read_replay_json(path):
    """Allow per-window output to exceed input card size, only for offline replay."""
    data = _read_bounded(path, 128 * 1024 * 1024, "PHM_OVERSIZED_REPLAY")
    if not isinstance(data, dict) or data.get("schema") != "phm.autogen.industrial-replay.v1":
        raise ContractRejected("PHM_INVALID_EVENT_REPLAY")
    return data


def _read_bounded(path, limit, code):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ContractRejected(code)
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_finite, parse_float=_finite)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ContractRejected("R93_INVALID_JSON_DOCUMENT") from exc
