# 工业健康阈值校准与事件复核

适用于离线设备诊断实验。默认沿用[原有固定阈值](INDUSTRIAL_PHM_CN.md)。如有同工况、经确认的独立健康设备或采集会话，可增加校准。若持有完整连续标注，可在回放结束后复核告警。三项操作分别运行，故障真值不进入拟合与回放。

## 从一个空目录开始

在仓库的 `source_product` 或解压的源码包根目录执行。示例使用 Bash、Python 3.12 和默认 sklearn 后端。下面的命令会生成新文件，已有同名文件会导致操作终止。

```bash
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
export PYTHONPATH=src
python examples/industrial_phm/make_example.py --case compressor --out air
python -m phm_design.industrial calibrate --project air \
  --manifest air/calibration.json --calibration-dir air/calibration \
  --method knn --alpha 0.1 --output profile.json > calibration.log
pin=$(sed -n 's/^calibration_sha256=//p' calibration.log)
python -m phm_design.industrial replay --project air \
  --profile profile.json --expected-calibration-sha256 "$pin" \
  --run air/run.json --observations air/observations.csv --output replay.json
python -m phm_design.industrial validate --project air \
  --profile profile.json --expected-calibration-sha256 "$pin" \
  --audit air/audit.json --validation-dir air/validation --output validation.json
python -m phm_design.industrial events --report replay.json \
  --truth air/event-truth.json --output events.json
python scripts/render_industrial_replay.py --input replay.json \
  --event-truth air/event-truth.json --output report.html
```

预期压缩机在第 6 窗触发，第 10 窗解除，事件延迟 7 秒。将示例改为 `pump` 或将算法改为 `peak_z` 时，使用新的输出文件。省略回放和验证中的 `--profile` 与 `--expected-calibration-sha256` 即可获得未校准对照。使用 DOR 和 torch_like 时，校准、回放、验证三步都添加 `--backend torch_like --localization dor --covariance`，安装方法见[原指南](INDUSTRIAL_PHM_CN.md)。CLI 每次调用都会从 TRAIN 重新拟合，切换后端需要重新生成校准文件。

### 在 Python 中复用同一训练结果

```python
from pathlib import Path
from phm_design.industrial import fit_project, evaluate_events
from phm_design.industrial_contracts.json_io import read_json

root = Path("air")
base = fit_project(root)
cal = base.calibrate(read_json(root / "calibration.json"), root / "calibration",
                     method="knn", alpha=0.1)
run = read_json(root / "run.json")
for model in (base, cal):
    report = model.replay(run, root / "observations.csv")
    print(evaluate_events(report, read_json(root / "event-truth.json"))["events"])
print(cal.validate(read_json(root / "audit.json"), root / "validation")["aggregate"])
```

## 校准需要哪些数据

| 阶段 | 允许的输入 | 检查与输出 |
|---|---|---|
| 训练 | 原设备卡、试验卡、监测配置、TRAIN 清单与 CSV | 仅 TRAIN 参与模型选择、尺度和邻居拟合。每个健康参考至少 3 窗，设备留出时至少覆盖 2 台训练设备。 |
| 校准 | calibration.json 中的原 TRAIN 部分及同工况 CALIBRATION，独立目录下按 record_id 命名的校准 CSV | 校准样本须显式标为健康。禁止混入验证、最终测试或未知工况。单独保存 JSON、设计摘要和校准摘要。 |
| 留出验证 | audit.json 中的原 TRAIN 部分和有标签的 VALIDATION，独立验证 CSV | 合并检查三阶段的设备、会话、内容与时间隔离。按设备及工况列出模型、单窗判定、固定阈值对照的混淆矩阵和覆盖率。 |
| 连续回放 | run.json 与不带标签的连续 CSV | 拒绝复用训练或校准信号。回放同一设备、同一工况，保留原始健康偏离、模型输出和独立的告警状态。 |
| 事件评估 | 回放 JSON 及由评估方另存的 event-truth.json | 核对原始字节摘要、设备及会话标识、采样时钟和告警转换日志。逐事件报告命中、提前告警覆盖、延迟及无法判定。 |

按设备留出时，同一工况内每个 physical_id 只贡献一个最大校准分数。时间前推时，同一设备和工况内每个 session_id 只贡献一个最大值，数据按 TRAIN、CALIBRATION、VALIDATION 依次排列并满足隔离时间。多采几个窗口不能增加组数。工况间不共享阈值，显式的未见工况研究不能启用校准。运行示例可查看完整 JSON 和 UTF-8 CSV 格式。合同 JSON 上限 16 MiB，事件命令可读取上限 128 MiB 的回放 JSON。更大回放可直接用内存 API 核对。

`profile.json` 保存校准记录元数据、信号摘要、逐窗分数、分组阈值及训练设计摘要。恢复时用 `base.with_calibration(profile, expected_sha256=pin)`。程序核对先前另存的摘要，重新按组汇总分数并复算阈值。现场试验应由数据保管方独立留存校准日志与原始 CSV，避免从待核对文件自行取得信任值。摘要基于规范化 JSON，不能替代签名、设备身份核验或模型权重验证。恢复过程不执行序列化估计器，也不重新读取校准 CSV。

## 分数、阈值与拒答

1. 使用健康 TRAIN 的中位数和每通道 `max(1.4826 × MAD, scale_floor)` 做标准化。`peak_z` 使用最大绝对偏离，`knn` 使用到健康训练样本第 3 近邻的欧氏距离。
2. 按上述分组取各组最大分数。设 n 为组数，取第 `ceil((n+1) × (1−α))` 小的分数为阈值。α 范围为 (0, 0.2]，缺省为 0.1。此时至少要有 9 组，少于 9 组时返回 ABSTAIN，回放状态为 UNKNOWN，保留可用的模型与通道证据。没有自动降级到逐窗校准或固定阈值的路径。
3. 当前分数严格大于阈值才满足单窗告警条件。秩 p 值为 `(1 + 不小于当前分数的组数)/(n+1)`，并列保守处理。p ≤ 2α 进入关注范围，连续 raise_windows 窗 p ≤ α 触发，连续 clear_windows 窗 p > 3α 解除。健康指数及 DOR 方向证据仍基于原通道偏离。与模型的一致性按单窗关注条件核对。
4. α 用来确定经验秩。组间相关、会话长度差异、设备漂移、连续重复决策都会影响实际误报。p 值不能直接解释为失效概率。每台设备或每个会话都需具有可核实身份，分组本身不保证统计独立。

## 如何读事件报告

真值格式与示例 `event-truth.json` 一致。须包含 window_samples、sampling_hz 和 window_count，防止原始 CSV 重新切窗后误用旧标注。事件 ID 唯一，区间按 1 起算且首尾均包含，不允许重叠。必须覆盖整段会话的标注工作，区间之外视作正常。缺少完整标注时不要报告误报率。

- 事件区间内首次 OPEN 才算命中，重复触发单列。若无新 OPEN，区间内存在 UNKNOWN 则无法判定，其余为漏检。区间外每次 OPEN 计一次误报。每小时误报按已评分正常窗口的采样时长折算，分母为零时返回 null。
- `active_at_onset` 指前一窗与故障首窗均明确处于 ALARM，首窗无新触发。`alarm_windows` 统计区间内处于 ALARM 的窗数，分母包含未知窗。这两项描述已有告警的覆盖，不改变命中结论。
- `delay_seconds` 从首个故障窗开始算至首次命中的决策时刻。`decision_delay_seconds` 从故障首窗的决策时刻算起，`delay_windows` 为两者的窗口序号差。没有命中时延迟为空。

两套合成示例各 10 窗，每窗 8 个 1 Hz 样本，标注第 6–8 窗为故障。校准时每个工况使用 20 组，每组 2 个健康窗。下表中的对照均接入 torch_like 后端及协方差指数，并由 DOR 复核定位。六次回放均在第 10 窗解除。

| 设备 | 方法 | 首次 OPEN | 故障窗覆盖 | 区间命中 | 误报次数 | 命中延迟 |
|---|---|---:|---:|---|---:|---:|
| 泵、压缩机各一次 | 固定阈值 | 7 | 2/3 | 是 | 0 | 15 秒 |
| 泵 | peak_z、knn 各一次 | 5 | 3/3 | 否 | 1 | — |
| 压缩机 | peak_z | 5 | 3/3 | 否 | 1 | — |
| 压缩机 | knn | 6 | 3/3 | 是 | 0 | 7 秒 |

每个场景只有一个合成故障，不能由此选择现场阈值。提前告警可能反映前兆、标注滞后或误报，需要结合原始记录复核。若业务允许提前量，应在下一次独立试验前定义容忍区间。

## DOR 液压泵的周期对照

先确定[评分方案](INDUSTRIAL_PUMP_PROTOCOL_V2.md)，再分别对现有 val 和 test 评分。下列命令假定 DOR 位于 autogen 同级目录，检出提交 `604fea653fb9f3f640ac2693496fff24d5dcd097`。两次输出的 design_sha256 应一致。

```bash
python scripts/evaluate_dor_pump.py --fixture ../../DOR/examples/hydraulic_pump --split val --output pump-val.json
python scripts/evaluate_dor_pump.py --fixture ../../DOR/examples/hydraulic_pump --split test --output pump-test.json
```

| 方法 | 验证检出 / 160 | 验证误报 / 80 | 测试检出 / 160 | 测试误报 / 80 |
|---|---:|---:|---:|---:|
| 固定最大偏离 ≥ 5 | 66 | 3 | 99 | 4 |
| 逐周期校准 peak_z | 160 | 4 | 160 | 5 |
| 逐周期校准 knn | 160 | 5 | 160 | 5 |
| 有监督随机森林 | 160 | 1 | 160 | 0 |

三个偏离方法使用 249 个泵正常训练周期。后两种偏离方法以 80 个泵正常校准周期取第 73 个分数，阈值约为 2.17984 和 0.56808。固定阈值在测试中对状态 1 检出 30/80，对状态 2 检出 69/80。两种校准方法的 5 次测试误报均集中在 `C3_V80_A100`，该工况 10 个泵正常周期中误报一半。随机森林使用全部 729 个有标签训练周期，依赖不同的监督信息。

**适用边界**　逐周期结果只用于分析已有特征表。80 个正常校准周期仅来自 8 个 split_group，按组最大值校准需要第 9 个值，两种方法均拒答，覆盖率为 0。实际设备流程始终按设备或会话分组。DOR 表无法验证连续时钟或物理设备独立性，也未提供全新盲测。本结果不能代替跨设备验收、持续告警评测或寿命预测。软件保持离线研究范围，不向控制器下发动作。
