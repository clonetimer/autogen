"""Synthetic exchanger bench for a complete-cycle differential-sensor study.

One 16 s cycle starts with the pump off and its cooling state reset. The
outlet follows inlet fluctuations immediately, with a first-order cooling
drop while the pump runs. An independent temperature-difference readout
has calibration error and noise. Some cycles develop a positive bias partway
through operation. Classify only after a full cycle. These simplified
responses, balanced classes and generated devices are for software studies.
They do not establish field sensitivity or represent calibrated hardware.
"""
from __future__ import annotations

import numpy as np


TRAIN_IDS = ("train_1", "train_2", "train_3", "train_4")
VALIDATION_IDS = ("valid_1", "valid_2", "valid_3")
_SEEDS = {name: 76300 + i for i, name in enumerate(TRAIN_IDS + VALIDATION_IDS)}


def knowledge() -> dict:
    """Describe the simulator's declared connections without observing any split."""
    def channel(key, label, unit, role="sensor"):
        return dict(id=key, label=label, unit=unit, hz=1, role=role, use="input")

    def edge(key, kind, inputs, output, note, **details):
        return dict(id=key, kind=kind, inputs=inputs, outputs=[output], evidence=["simulator"],
                    condition="泵运行时" if "when" in details else "合成换热周期",
                    note=note, **details)

    return dict(
        schema="phm.autogen.mechanism.v1", id="thermal_study", title="合成换热试验台",
        context="周期结束后识别差温测量正偏。各设备冷却增益、响应速度和测量零点不同。",
        split="按设备隔离。仅在每台训练设备的各个周期内计算相邻增量。",
        entities=[dict(id="bench", label="试验台", kind="test_bench"),
                  dict(id="exchanger", label="换热器", kind="heat_exchanger"),
                  dict(id="pump", label="冷却水泵", kind="pump")],
        channels=[channel("T_in", "入口温度", "degC"), channel("T_out", "出口温度", "degC"),
                  channel("delta", "差温仪读数", "K", "derived"),
                  channel("backup", "入口温度转发值", "degC"),
                  channel("run", "泵运行指令", "1", "command")],
        evidence=[dict(id="simulator", kind="document", scope="REFERENCE",
                       source="examples/mechanism/thermal_study.py / device",
                       note="合成器定义的设备结构、通道和响应方程，仅对本试验台成立。")],
        relations=[
            edge("assembly", "contains", ["bench"], "exchanger", "换热器安装于试验台。"),
            edge("cooling", "contains", ["bench"], "pump", "水泵驱动冷却回路。"),
            *[edge("port." + name, "measures", ["exchanger"], name, "换热器测量通道。")
              for name in ("T_in", "T_out", "delta", "backup")],
            edge("command", "measures", ["pump"], "run", "采集泵的开关指令，1 表示运行。"),
            edge("transfer", "transfer", ["T_in"], "T_out",
                 "假定入口扰动同步传至出口，温降按一阶惯性变化。", domain="thermal"),
            edge("control", "control", ["run"], "T_out", "水泵开关改变冷却温降的平衡值。"),
            edge("span", "derives", ["T_in", "T_out"], "delta",
                 "以入口减出口为参考温差。独立差温仪存在零点偏差和噪声。",
                 formula={"op": "temperature_span"},
                 when=[dict(channel="run", op="eq", value=1, unit="1")]),
            edge("forward", "alias", ["T_in"], "backup", "原样转发同一采集值，含测量噪声。"),
        ],
        exclude_fields=["device_id", "cycle_id", "label", "bias", "onset"],
    )


def device(device_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return raw [cycle, second, channel] signals and separate binary labels."""
    if type(device_id) is not str or device_id not in _SEEDS:
        raise ValueError("UNKNOWN_THERMAL_DEVICE")
    rng = np.random.default_rng(_SEEDS[device_id])
    gain = rng.uniform(1.7, 2.5)
    response = rng.uniform(0.18, 0.30)
    inlet_base = rng.uniform(43, 47)
    zero = rng.uniform(-0.10, 0.10)

    tick = np.arange(16)
    start = rng.integers(2, 4, size=(24, 1))
    stop = rng.integers(13, 16, size=(24, 1))
    run = (tick >= start) & (tick < stop)
    drop = np.zeros((24, 16))
    for t in range(1, 16):
        previous = drop[:, t - 1]
        drop[:, t] = previous + response * (gain * run[:, t] - previous)

    # Inlet ripple reaches both ports. Each thermometer adds independent noise.
    inlet = inlet_base + rng.normal(0, 2.0, (24, 1)) + rng.normal(0, 0.5, drop.shape)
    measured_in = inlet + rng.normal(0, 0.04, drop.shape)
    measured_out = inlet - drop + rng.normal(0, 0.04, drop.shape)
    delta = drop + zero + rng.normal(0, 0.08, (24, 1)) + rng.normal(0, 0.18, drop.shape)

    # Randomize the intervention independently of the clean cycle and controls.
    affected = rng.permutation(24) < 12
    onset = start + rng.integers(5, 8, size=(24, 1))
    bias = rng.uniform(0.45, 1.05, size=(24, 1))
    delta += bias * (affected[:, None] & run & (tick >= onset))
    x = np.stack((measured_in, measured_out, delta, measured_in, run), axis=-1)
    return x.astype(np.float32), affected.astype(np.int64)
