"""在新目录生成无标签的合成信号、相对秒时钟和发现任务配置。"""
import argparse
import csv
import json
from math import sin, tau
from pathlib import Path
from random import Random


def _cycle(t):
    return sin(tau * t / 80) + 0.18 * sin(tau * t / 20)


def make_signals(folder):
    """Write the same two aligned headerless exports on each run. Refuse overwrites."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(
        schema="phm.autogen.discovery.v1",
        title="合成压力信号的无标签结构发现",
        context="两路阶梯信号具有三秒错位，另两路共享缓慢波动并叠加独立噪声。",
        unit="kPa",
        clock="elapsed_seconds",
        time_confirmed=True,
        clock_note="从零秒起每秒采样一次，刻意省去第 540 至 551 秒的记录。",
        origin="synthetic",
        sources=[
            dict(file="step.csv", group="step", channels=["step_a", "step_b"]),
            dict(file="slow.csv", group="slow", channels=["slow_a", "slow_b"]),
        ],
        group_labels={"step": "阶梯信号", "slow": "慢变信号"},
        channel_labels={"step_a": "阶梯 A", "step_b": "阶梯 B",
                        "slow_a": "慢变 A", "slow_b": "慢变 B"},
        label=None,
    )
    rng = Random(731)
    with (folder / "step.csv").open("x", newline="", encoding="utf-8") as step, \
            (folder / "slow.csv").open("x", newline="", encoding="utf-8") as slow:
        discrete = csv.writer(step, lineterminator="\n")
        continuous = csv.writer(slow, lineterminator="\n")
        drift = 0.0
        for t in range(1512):
            # The latent signal evolves even while the recorder is offline.
            drift = 0.97 * drift + rng.gauss(0, 0.04)
            shared = 2.5 * sin(tau * t / 144) + drift
            a = 100 + shared + 0.4 * _cycle(t) + rng.gauss(0, 0.075)
            b = 102 + 0.85 * shared + 0.3 * _cycle(t - 3) + rng.gauss(0, 0.10)
            if 540 <= t < 552:
                continue
            discrete.writerow([t, 100 + round(4 * _cycle(t)), 102 + round(4 * _cycle(t - 3))])
            continuous.writerow([t, f"{a:.6f}", f"{b:.6f}"])
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, metavar="NEW_PATH")
    args = parser.parse_args()
    try:
        make_signals(args.folder)
    except OSError as exc:
        parser.error(str(exc))
