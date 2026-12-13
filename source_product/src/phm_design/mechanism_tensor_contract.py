"""Typed tensor, unit and time-axis contracts for neural topology edges.

The module validates design-time connections only. It never silently casts,
rescales, reshapes, resamples or transposes tensors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Mapping, Sequence


class TensorContractError(ValueError):
    """Raised when a tensor edge or explicit adapter chain is invalid."""


_DTYPES = {"float16", "float32", "float64", "int32", "int64", "bool"}
_NUMERIC = _DTYPES - {"bool"}
_UNIT_AFFINE = {
    ("K", "degC"): (1.0, -273.15),
    ("degC", "K"): (1.0, 273.15),
    ("Pa", "kPa"): (0.001, 0.0),
    ("kPa", "Pa"): (1000.0, 0.0),
    ("bar", "Pa"): (100000.0, 0.0),
    ("Pa", "bar"): (0.00001, 0.0),
}


@dataclass(frozen=True)
class TensorContract:
    port_id: str
    semantic: str
    dtype: str
    shape: tuple[int | None, ...]
    unit: str
    sample_rate_hz: float | None
    time_axis: int | None
    layout: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TensorContract":
        required = {"port_id", "semantic", "dtype", "shape", "unit",
                    "sample_rate_hz", "time_axis", "layout"}
        missing = required - set(value)
        if missing:
            raise TensorContractError(f"PORT_FIELDS_MISSING:{','.join(sorted(missing))}")
        if not isinstance(value["port_id"], str) or not value["port_id"]:
            raise TensorContractError("INVALID_PORT_ID")
        if not isinstance(value["semantic"], str) or not value["semantic"]:
            raise TensorContractError("INVALID_SEMANTIC")
        if value["dtype"] not in _DTYPES:
            raise TensorContractError("UNSUPPORTED_DTYPE")
        raw_shape = value["shape"]
        if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
            raise TensorContractError("INVALID_SHAPE")
        shape: list[int | None] = []
        for dim in raw_shape:
            if dim is not None and (isinstance(dim, bool) or not isinstance(dim, int) or dim < 1):
                raise TensorContractError("INVALID_SHAPE_DIMENSION")
            shape.append(dim)
        unit = value["unit"]
        if not isinstance(unit, str) or not unit:
            raise TensorContractError("INVALID_UNIT")
        rate = value["sample_rate_hz"]
        if rate is not None and (
            isinstance(rate, bool) or not isinstance(rate, (int, float))
            or not math.isfinite(float(rate)) or rate <= 0
        ):
            raise TensorContractError("INVALID_SAMPLE_RATE")
        axis = value["time_axis"]
        if axis is not None:
            if isinstance(axis, bool) or not isinstance(axis, int) or not -len(shape) <= axis < len(shape):
                raise TensorContractError("INVALID_TIME_AXIS")
            axis = axis % len(shape)
        layout = value["layout"]
        if not isinstance(layout, str) or not layout:
            raise TensorContractError("INVALID_LAYOUT")
        return cls(
            port_id=value["port_id"], semantic=value["semantic"],
            dtype=value["dtype"], shape=tuple(shape), unit=unit,
            sample_rate_hz=None if rate is None else float(rate),
            time_axis=axis, layout=layout,
        )


def _adapter(kind: str, **parameters: Any) -> dict[str, Any]:
    return {"kind": kind, "parameters": parameters}


def inspect_connection(
    source: TensorContract, target: TensorContract,
) -> dict[str, Any]:
    """Return direct compatibility, explicit adapter requirements and refusals."""
    required: list[dict[str, Any]] = []
    refusals: list[str] = []

    if source.semantic != target.semantic:
        refusals.append("SEMANTIC_MISMATCH")
    if len(source.shape) != len(target.shape):
        refusals.append("RANK_MISMATCH")
    else:
        for index, (src_dim, dst_dim) in enumerate(zip(source.shape, target.shape)):
            if src_dim is not None and dst_dim is not None and src_dim != dst_dim:
                refusals.append(f"FIXED_SHAPE_MISMATCH:{index}")
            elif src_dim is None and dst_dim is not None:
                required.append(_adapter("shape_assert", axis=index, expected=dst_dim))
            elif src_dim is not None and dst_dim is None:
                required.append(_adapter("shape_assert", axis=index, expected=src_dim))

    if source.dtype != target.dtype:
        if source.dtype in _NUMERIC and target.dtype in _NUMERIC:
            required.append(_adapter("dtype_cast", source_dtype=source.dtype, target_dtype=target.dtype))
        else:
            refusals.append("UNSAFE_DTYPE_CONVERSION")

    if source.unit != target.unit:
        affine = _UNIT_AFFINE.get((source.unit, target.unit))
        if affine is None:
            refusals.append(f"UNKNOWN_UNIT_CONVERSION:{source.unit}:{target.unit}")
        else:
            required.append(_adapter(
                "unit_affine", source_unit=source.unit, target_unit=target.unit,
                scale=affine[0], offset=affine[1],
            ))

    if source.sample_rate_hz != target.sample_rate_hz:
        if source.sample_rate_hz is None or target.sample_rate_hz is None:
            refusals.append("SAMPLE_RATE_UNKNOWN")
        else:
            required.append(_adapter(
                "resample", source_hz=source.sample_rate_hz,
                target_hz=target.sample_rate_hz,
                anti_alias_required=target.sample_rate_hz < source.sample_rate_hz,
            ))

    if source.time_axis != target.time_axis:
        if source.time_axis is None or target.time_axis is None:
            refusals.append("TIME_AXIS_UNDECLARED")
        else:
            required.append(_adapter(
                "time_axis_reorder", source_axis=source.time_axis,
                target_axis=target.time_axis,
            ))

    if source.layout != target.layout:
        required.append(_adapter(
            "layout_transpose", source_layout=source.layout,
            target_layout=target.layout,
        ))

    required.sort(key=lambda item: (item["kind"], json.dumps(item["parameters"], sort_keys=True)))
    return {
        "compatible_without_adapters": not refusals and not required,
        "requires_explicit_adapters": bool(required),
        "required_adapters": required,
        "refusals": sorted(set(refusals)),
        "training_performed": False,
        "production_approved": False,
    }


def validate_connection(
    source: TensorContract,
    target: TensorContract,
    adapters: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Validate that caller-supplied adapters exactly satisfy the typed edge."""
    report = inspect_connection(source, target)
    if report["refusals"]:
        raise TensorContractError("CONNECTION_REFUSED:" + ",".join(report["refusals"]))
    supplied = list(adapters)
    expected = report["required_adapters"]
    if supplied != expected:
        raise TensorContractError("EXPLICIT_ADAPTER_CHAIN_MISMATCH")
    return {
        "schema": "phm.autogen.typed-edge.v1",
        "status": "DESIGN_ONLY",
        "source_port": asdict(source),
        "target_port": asdict(target),
        "adapters": supplied,
        "training_performed": False,
        "production_approved": False,
    }
