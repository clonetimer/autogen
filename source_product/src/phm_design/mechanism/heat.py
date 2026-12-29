"""A closed, unit-checked sensible heat balance for liquid water.

Input columns are volumetric flow, return temperature, supply temperature,
in that order. GPM denotes US liquid gallons per minute. A positive sign
defines positive heat at positive flow and warmer return. Density and heat
capacity are supplied constants, never estimated from the evaluated slice.
"""
from __future__ import annotations

from sys import float_info

import numpy as np


_FLOW = {"m3/s": 1.0, "L/min": 1e-3 / 60, "GPM": 0.003785411784 / 60}
_TEMPERATURE = {"°C": "C", "℃": "C", "degC": "C", "°F": "F", "degF": "F", "K": "K"}
_OUTPUT = {"W": 1.0, "kW": 1e-3}
_FIELDS = {"op", "sign", "rho_kg_m3", "cp_j_kg_k"}


def validate_formula(formula, input_units, output_unit):
    """Validate the exact water_heat contract. There is no expression evaluator."""
    if (type(formula) is not dict or set(formula) != _FIELDS
            or type(formula["op"]) is not str or formula["op"] != "water_heat"):
        raise ValueError("HEAT_FORMULA")
    if type(formula["sign"]) is not int or formula["sign"] not in (-1, 1):
        raise ValueError("HEAT_SIGN")
    for key in ("rho_kg_m3", "cp_j_kg_k"):
        v = formula[key]
        if type(v) not in (int, float) or not 0 < v <= float_info.max:
            raise ValueError("HEAT_CONSTANT: " + key)
    if (type(input_units) not in (list, tuple) or len(input_units) != 3
            or not all(type(u) is str for u in input_units)
            or input_units[0] not in _FLOW or input_units[1] not in _TEMPERATURE
            or input_units[2] not in _TEMPERATURE or type(output_unit) is not str
            or output_unit not in _OUTPUT):
        raise ValueError("HEAT_UNITS")


def _data(values):
    if np.ma.isMaskedArray(values):
        raise ValueError("HEAT_DATA")
    if not isinstance(values, np.ndarray):
        # NumPy normally promotes a mixed boolean/number sequence to numbers.
        objects = np.asarray(values, dtype=object)
        if any(type(x) not in (float, int) for x in objects.flat):
            raise ValueError("HEAT_DATA")
    a = np.asarray(values)
    if a.dtype.kind not in "iuf":
        raise ValueError("HEAT_DATA")
    with np.errstate(over="ignore"):
        a = a.astype(float, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("HEAT_NONFINITE")
    return a


def _celsius(values, scale):
    if scale == "F":
        return (values - 32.) * (5. / 9.)
    return values - 273.15 if scale == "K" else values


def predict(formula, input_units, output_unit, x):
    """Evaluate sign * rho * cp * volumetric flow * (return - supply)."""
    validate_formula(formula, input_units, output_unit)
    a = _data(x)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError("HEAT_INPUT_SHAPE")
    flow, ret, supply = a.T
    r, s = (_TEMPERATURE[u] for u in input_units[1:])
    try:
        with np.errstate(over="raise", invalid="raise"):
            if r == s:
                delta = (ret - supply) * (5. / 9. if r == "F" else 1.)
            else:
                delta = _celsius(ret, r) - _celsius(supply, s)
            rate = flow * _FLOW[input_units[0]]
            q = rate * float(formula["rho_kg_m3"]) * float(formula["cp_j_kg_k"]) * delta
            return q * (formula["sign"] * _OUTPUT[output_unit])
    except FloatingPointError as exc:
        raise ValueError("HEAT_OVERFLOW") from exc


def evaluate(formula, input_units, output_unit, x, y):
    """Summarize aligned point residuals. Opposite sign is a diagnostic only."""
    q = predict(formula, input_units, output_unit, x)
    obs = _data(y)
    if obs.shape != q.shape:
        raise ValueError("HEAT_TARGET_SHAPE")
    try:
        with np.errstate(over="raise", invalid="raise"):
            residual = q - obs
            mae = float(np.mean(np.abs(residual)))
            opposite = float(np.mean(np.abs(-q - obs)))
            rmse = float(np.sqrt(np.mean(residual**2)))
            bias = float(np.mean(residual))
    except FloatingPointError as exc:
        raise ValueError("HEAT_OVERFLOW") from exc
    return dict(schema="phm.autogen.water-heat-check.v1", rows=len(q), unit=output_unit,
                formula=formula.copy(), input_units=list(input_units),
                mae=mae, rmse=rmse, bias=bias, opposite_sign_mae=opposite,
                sign_review="opposite_lower" if opposite < mae else
                            "declared_lower" if mae < opposite else "tie",
                interpretation="残差为公式值减记录值。反号仅供复核方向，未调参或切换符号。"
                               "还需核对取样同步、单位、适用工况及流体物性，未据此判定健康状态。")
