import pytest

from phm_design.mechanism_tensor_contract import (
    TensorContract, TensorContractError, inspect_connection, validate_connection,
)


def _port(**overrides):
    raw = {
        "port_id": "telemetry",
        "semantic": "temperature",
        "dtype": "float32",
        "shape": [None, 4, 128],
        "unit": "K",
        "sample_rate_hz": 10.0,
        "time_axis": 2,
        "layout": "BCT",
    }
    raw.update(overrides)
    return TensorContract.from_dict(raw)


def test_identical_tensor_contract_connects_without_adapter():
    source, target = _port(), _port(port_id="encoder_input")
    report = inspect_connection(source, target)
    assert report["compatible_without_adapters"]
    edge = validate_connection(source, target)
    assert edge["status"] == "DESIGN_ONLY"
    assert edge["training_performed"] is False


def test_unit_conversion_requires_explicit_affine_adapter():
    source = _port(unit="K")
    target = _port(port_id="target", unit="degC")
    report = inspect_connection(source, target)
    assert report["requires_explicit_adapters"]
    assert report["required_adapters"] == [{
        "kind": "unit_affine",
        "parameters": {
            "source_unit": "K", "target_unit": "degC",
            "scale": 1.0, "offset": -273.15,
        },
    }]
    with pytest.raises(TensorContractError, match="EXPLICIT_ADAPTER_CHAIN_MISMATCH"):
        validate_connection(source, target)
    edge = validate_connection(source, target, report["required_adapters"])
    assert edge["adapters"] == report["required_adapters"]


def test_resampling_requires_explicit_anti_alias_declaration():
    source = _port(sample_rate_hz=100.0)
    target = _port(port_id="target", sample_rate_hz=10.0)
    report = inspect_connection(source, target)
    assert report["required_adapters"][0]["kind"] == "resample"
    assert report["required_adapters"][0]["parameters"]["anti_alias_required"] is True
    with pytest.raises(TensorContractError, match="EXPLICIT_ADAPTER_CHAIN_MISMATCH"):
        validate_connection(source, target)


def test_unknown_unit_and_unknown_clock_fail_closed():
    with pytest.raises(TensorContractError, match="UNKNOWN_UNIT_CONVERSION"):
        validate_connection(_port(unit="psi"), _port(port_id="target", unit="kPa"))
    with pytest.raises(TensorContractError, match="SAMPLE_RATE_UNKNOWN"):
        validate_connection(
            _port(sample_rate_hz=None),
            _port(port_id="target", sample_rate_hz=10.0),
        )


def test_semantic_and_fixed_shape_mismatch_are_hard_refusals():
    report = inspect_connection(
        _port(), _port(port_id="target", semantic="pressure", shape=[None, 3, 128])
    )
    assert "SEMANTIC_MISMATCH" in report["refusals"]
    assert "FIXED_SHAPE_MISMATCH:1" in report["refusals"]
    with pytest.raises(TensorContractError, match="CONNECTION_REFUSED"):
        validate_connection(
            _port(), _port(port_id="target", semantic="pressure", shape=[None, 3, 128])
        )


def test_dtype_time_axis_and_layout_need_explicit_adapters():
    source = _port(dtype="float32", time_axis=2, layout="BCT")
    target = _port(port_id="target", dtype="float64", time_axis=1, layout="BTC")
    report = inspect_connection(source, target)
    kinds = {item["kind"] for item in report["required_adapters"]}
    assert kinds == {"dtype_cast", "time_axis_reorder", "layout_transpose"}
    validate_connection(source, target, report["required_adapters"])


def test_dynamic_dimension_requires_explicit_shape_assertion():
    source = _port(shape=[None, None, 128])
    target = _port(port_id="target", shape=[None, 4, 128])
    report = inspect_connection(source, target)
    assert any(item["kind"] == "shape_assert" for item in report["required_adapters"])
    validate_connection(source, target, report["required_adapters"])


@pytest.mark.parametrize("bad", [
    {"dtype": "complex64"},
    {"shape": [0, 4, 128]},
    {"sample_rate_hz": 0},
    {"time_axis": 3},
    {"unit": ""},
])
def test_invalid_port_contracts_are_rejected(bad):
    with pytest.raises(TensorContractError):
        _port(**bad)
