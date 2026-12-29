"""Independent, synthetic checks of the closed sensible-heat relation."""
import json

import numpy as np
import pytest

from phm_design.mechanism.heat import evaluate, predict, validate_formula

FORMULA = dict(op="water_heat", sign=1, rho_kg_m3=1000., cp_j_kg_k=4184)
UNITS = ["m3/s", "°C", "°C"]


@pytest.mark.parametrize("flow_unit,volume", [
    ("m3/s", .001), ("L/min", 60.), ("GPM", 60/3.785411784),
])
@pytest.mark.parametrize("hot,t, cold,s", [
    ("°C", 20, "℃", 10), ("K", 293.15, "K", 283.15),
    ("degF", 68, "°F", 50), ("K", 293.15, "degF", 50),
    ("°F", 68, "degC", 10), ("℃", 20, "K", 283.15),
])
def test_one_kilogram_per_second(flow_unit, volume, hot, t, cold, s):
    """A 10 K temperature difference gives exactly 41.84 kW for this example."""
    args = [flow_unit, hot, cold]
    x = np.array([[volume, t, s], [0, t, s], [-volume, t, s]])
    np.testing.assert_allclose(predict(FORMULA, args, "W", x), [41840, 0, -41840])
    negative = dict(FORMULA, sign=-1)
    np.testing.assert_allclose(predict(negative, args, "kW", x), [-41.84, 0, 41.84])


@pytest.mark.parametrize("spec", [
    None, [], {}, dict(FORMULA, op="eval"), dict(FORMULA, extra=True),
    dict(FORMULA, op=["water_heat"]), dict(FORMULA, sign=True), dict(FORMULA, sign=1.0),
    dict(FORMULA, sign="1"), dict(FORMULA, sign=0), dict(FORMULA, sign=2),
    dict(FORMULA, cp_j_kg_k=False), dict(FORMULA, cp_j_kg_k="4184"),
    dict(FORMULA, rho_kg_m3=0), dict(FORMULA, rho_kg_m3=-2),
    dict(FORMULA, rho_kg_m3=float("nan")), dict(FORMULA, rho_kg_m3=float("inf")),
    dict(FORMULA, cp_j_kg_k=10**400),
])
def test_formula_has_no_expression_or_implicit_parameters(spec):
    with pytest.raises(ValueError, match="HEAT_"):
        validate_formula(spec, UNITS, "W")


@pytest.mark.parametrize("units,target", [
    ("GPM","W"), (["°C", "GPM", "°C"], "W"), (["m3/s","°C"], "kW"),
    (["L/min","K","Pa"],"W"), (["kg/s","K","K"],"W"), (UNITS,"kWh"),
    (["m3/s",None,[]],"W"), (UNITS,[]), (None,"kW"),
])
def test_units_are_ordered_and_dimension_checked(units, target):
    with pytest.raises(ValueError, match="HEAT_UNITS"):
        validate_formula(FORMULA, units, target)


@pytest.mark.parametrize("x", [
    [], [1,2,3], [[]], [[1,2],[2,3]], [[1,np.nan,1]], [[True, 0, 1]],
    [[float('inf'), 0, 1]], np.ma.array([[1,2,3]], mask=[[0,1,0]]),
    [[1+1j,2,3]], [["1",2,3]], np.empty((0,3)), [[1e308, 1, 0]],
])
def test_input_requires_finite_numeric_matrix(x):
    with pytest.raises(ValueError, match="HEAT_"):
        predict(FORMULA, UNITS, "W", x)


@pytest.mark.parametrize("y", [[], [[1.0]], [1.,2.], [None], [np.inf], [1e300]])
def test_no_broadcast_missing_values_or_infinite_metrics(y):
    with pytest.raises(ValueError, match="HEAT_"):
        evaluate(FORMULA, UNITS, "W", [[1,1,1]], y)


def test_review_preserves_declared_sign_and_json_provenance():
    formula = dict(FORMULA, rho_kg_m3=1, cp_j_kg_k=1)
    units = UNITS.copy()
    x = [[1,3,2], [2,3,2]]
    review = evaluate(formula, units, "W", x, [-1,-2])
    assert review["mae"] == review["bias"] == 3.
    assert review["rmse"] == pytest.approx(10**0.5)
    assert review["rows"] == 2 and review["unit"] == "W"
    assert review["opposite_sign_mae"] == 0. and review["sign_review"] == "opposite_lower"
    assert evaluate(formula, units, "W", x, [1,2])["sign_review"] == "declared_lower"
    assert evaluate(formula, units, "W", x, [0,0])["sign_review"] == "tie"
    assert json.loads(json.dumps(review, allow_nan=False)) == review
    assert formula["sign"] == 1
    formula["sign"], units[1] = -1, "°F"
    assert review["formula"]["sign"] == 1 and review["input_units"] == UNITS
