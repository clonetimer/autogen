"""Small non-executable formula vocabulary for aligned channel samples."""
from __future__ import annotations

import numpy as np

from . import heat


def check_units(formula, units, output):
    if not isinstance(formula, dict):
        raise ValueError("MECHANISM_FORMULA")
    op = formula.get("op")
    if op == "water_heat":
        return heat.validate_formula(formula, units, output)
    if set(formula) != {"op"} or len(units) != 2:
        raise ValueError("MECHANISM_FORMULA_PORTS")
    temperatures = ("degC", "degF", "℃", "°C", "°F", "K")
    a, b = units
    if op == "temperature_span" and a == b and a in temperatures and output == "K":
        return
    if op == "dc_power" and [a, b, output] == ["V", "A", "W"]:
        return
    if op in ("sum", "difference") and a == b == output and a not in temperatures:
        return
    raise ValueError("MECHANISM_FORMULA_UNITS")


def predict(formula, units, output, x):
    check_units(formula, units, output)
    op = formula["op"]
    if op == "water_heat":
        return heat.predict(formula, units, output, x)
    a = np.asarray(x)
    if (np.ma.isMaskedArray(x) or a.ndim != 2 or a.shape[1] != 2 or not len(a)
            or a.dtype.kind not in "iuf" or not np.isfinite(a).all()):
        raise ValueError("MECHANISM_FORMULA_INPUT")
    left, right = a.astype(float).T
    with np.errstate(over="ignore", invalid="ignore"):
        if op == "dc_power":
            value = left * right
        elif op == "sum":
            value = left + right
        else:
            value = left - right
            if op == "temperature_span" and units[0] in ("°F", "degF"):
                value *= 5/9
    if not np.isfinite(value).all():
        raise ValueError("MECHANISM_FORMULA_OVERFLOW")
    return value
