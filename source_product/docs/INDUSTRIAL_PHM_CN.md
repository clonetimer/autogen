# 工业设备离线诊断与健康管理

这条开发路径从设备历史记录出发，回答三个问题。哪些算法在训练设备的留组比较中表现较好？当前信号偏离同工况健康参考多少？模型判断、持续告警和部件假设是否一致？

适用范围是有固定采样时钟、可追溯会话和可核实健康记录的离线研究。软件不会写入 PLC、下发控制指令或自动创建维修任务。现场阈值、故障签名、单位和健康标签需要设备方确认。示例只展示软件行为。历史 0.7.0 仿真资格、已发布的 [0.8.0 Stable Core](https://github.com/clonetimer/autogen/releases/tag/v0.8.0) 及其支持范围均保持原状。

本页介绍默认固定阈值。若有独立健康样本或带起止时间的故障记录，参阅[按组校准、事件核对与第二阶段液压泵对照](INDUSTRIAL_CALIBRATION_CN.md)。新生成的 calibration.json、calibration 目录与 event-truth.json 只在显式使用时读取。

## 1. 运行第一个案例

在仓库的 `source_product` 目录中执行。建议使用独立的 Python 3.11 或 3.12 环境。完整安装可用 `python -m pip install ".[dev]"`，会按原项目依赖安装 PyTorch。仅从源码运行默认工业流程时可用以下较轻的环境。

```bash
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
export PYTHONPATH=src
python examples/industrial_phm/make_example.py --case pump --out demo
python -m phm_design.industrial fit --project demo --output design.json
python -m phm_design.industrial replay --project demo --run demo/run.json --observations demo/observations.csv --output replay.json
python scripts/render_industrial_replay.py --input replay.json --output replay.html
python -m phm_design.industrial validate --project demo --audit demo/audit.json --validation-dir demo/validation --output validation.json
```

PowerShell 将 `export PYTHONPATH=src` 换为 `$env:PYTHONPATH="src"`。安装此开发分支后，也可使用 `phm-design-industrial`。所有命令拒绝覆盖现有输出。执行第二个示例时改用 `--case compressor --out air`，并同步更换输入路径和输出文件名。

| 合成案例 | 训练与验证设计 | 回放时应观察到的结果 |
|---|---|---|
| pump | 4 台训练泵，2 台留出泵。6 个候选流程各留出 1 台轮流评分，24 次内部拟合后另做 1 次重拟合 | 第 2 窗仅关注，第 7 窗触发，第 9 窗仍告警，第 10 窗解除 |
| compressor | 单台压缩机，空载和额定工况各 12 个确认健康窗。分别拟合 2 个孤立森林，验证数据按时间后移并隔离 3,600 秒 | 相同的触发与解除顺序。第 4 窗模型判异常而单窗偏离未达到关注阈值，报告提示复核 |

打开 `replay.html` 查看健康曲线、证据冲突、通道方向与候选部件。HTML 完全离线，图表和明细最多展示前 200 窗，汇总使用全部窗口。完整记录保留在 JSON。

### 复用同一模型

每次 CLI 调用均从 TRAIN 重新拟合。fit 输出 JSON 包含选型、分组、耗时、健康参考和设计摘要，不保存可执行模型权重。如需核对设计是否改变，给 replay 或 validate 添加 `--expected-design-sha256`，值取自同参数生成的 `design.json` 的 `design_sha256`。比较在读取回放或验证数据之前完成。该值绑定输入、配置、提供者和选型结果，排除拟合耗时，不能认证模型权重或软件来源。

多次回放及留出验证可在同一进程共享拟合结果。每次 replay 都是独立会话，告警状态从零开始。

```python
from pathlib import Path
from phm_design.industrial import fit_project
from phm_design.industrial_contracts.json_io import read_json

root = Path("demo")
monitor = fit_project(root)
replay = monitor.replay(read_json(root / "run.json"), root / "observations.csv")
metrics = monitor.validate(read_json(root / "audit.json"), root / "validation")
print(replay["events"], replay["disagreement_windows"])
print(metrics["aggregate"])
```

## 2. 接入自己的设备

用示例生成器产出的目录作模板。先按决策时可见性、设备、采集会话、工况和数据角色划分，再切窗。保留原始采集文件和窗口来源关系。不要将同一台设备的若干窗口登记成不同实体。

| 文件 | 约束 |
|---|---|
| equipment.json | 沿用 R93 EquipmentCard，声明设备、时间列、模态、工程单位、采样率和可见性。各输入通道须采用同一已知采样率。 |
| trial.json | 沿用 TrialSpec，指定输入列顺序、任务、健康标签、候选族、预算与验证目标。 |
| train.json | R93 DatasetCard，仅 TRAIN 记录。每个 record_id 对应 train 目录下同名 CSV。异常检测的每条记录都需显式确认健康。 |
| monitor.json | 配置窗口大小、每通道统计量和最小尺度、关注与告警阈值、连续窗口数以及可选故障签名。 |
| run.json 与 observations.csv | 回放卡精确包含 schema、equipment_id、physical_id、session_id、environment_id、units、source_sha256。每次回放一台设备的单工况连续会话。单位映射按通道匹配。 |
| audit.json 与 validation 目录 | 由评估方保管。清单必须包含与训练时顺序和内容一致的 TRAIN 部分，以及有标签的 VALIDATION 记录。不得包含 CALIBRATION 或 FINAL。 |

CSV 为 UTF-8，第一列使用设备卡的时间字段，后续列严格按 trial.input_channels 排列。时间使用 UTC，形如 `2026-01-03T00:00:00.500000Z`。第 i 点距首点应为 `round(i × 10⁶ / sampling_hz)` 微秒，i 从 0 开始。训练与验证每个文件恰好一个窗口，记录时间范围为左闭右开，end_utc 是窗口结束后下一采样点的时间。回放文件可包含多个完整的不重叠窗口，决策时间为各自末样本时刻。遇到缺点、乱序、非有限值、混合采样率、额外列、标签列或不完整尾窗时拒绝整次输入。

每份 CSV 的 `source_sha256` 应在窗口准备阶段由数据保管方根据实际文件字节计算，校验和解析使用同一份字节。以下命令可复查已生成文件的摘要。

```bash
python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('demo/observations.csv').read_bytes()).hexdigest())"
```

单台设备上的记录不得时间重叠。系统额外对窗口起点和有序数值做规范化去重，阻止只换行尾或数值表示后重新使用同一段数据。修改时间戳或伪造设备身份仍可能绕过这种检查。设备身份、健康标签和现场仪表标定均依赖外部证据。

数据规模以离线内存回放为界。一个合同 JSON 最多 16 MiB，一份 CSV 最多 32 MiB，单个角色最多 10,000 个窗口及 200 万传感器值。通道和签名各最多 128 项。单次回放也受窗口和数值上限约束，通道及签名较多时还会降低窗口数上限。超限会终止操作。分批回放将重置状态，不能直接拼接成跨文件的连续告警统计。

## 3. 判断结果与证据边界

### 算法、参考和告警分开计算

1. 二分类复用 R95 与 R96 的候选生成和折内预处理，比较逻辑回归、决策树、随机森林等已声明候选。先比较最差组准确率和组平均准确率，再比较健康误报比例及候选 ID。至少 3 个训练组，按设备划分时每类至少覆盖 2 台训练设备。跨工况留组还会检查设备是否跨折。选定流程在全部 TRAIN 重新拟合，含重拟合最多 64 次估计器拟合。训练组不足时返回 ABSTAIN，保留可用的独立健康信息。
2. 仅正常样本时允许单一预设 `isolation_forest`，按工况分开拟合，时间前推场景还按设备区分。无故障监督时不做算法效果排名。仅需健康参考时可指定 `["statistical"]`。实际拟合耗时是事后记录，内存和总时间没有进程级硬限制。
3. 参考只使用对应工况的健康 TRAIN 窗口。每组至少 3 窗，按设备留出时还要求参考来自至少 2 台设备。时间前推需同台设备的新会话，满足隔离间隔。缺参考返回 UNKNOWN，不能转为正常。显式的跨工况监督研究可在新工况给出分类结果，健康仍未知。
4. 每通道可选 `mean`、`median` 或 `rms`。用训练中位数作中心，尺度取 `max(1.4826 × MAD, scale_floor)`。用户填写的最小尺度与各通道同单位，至少 1e-8，建议依据重复性和分辨率设定。令 d 为所有通道标准化偏离的绝对值最大值。健康指数为 `1 / (1 + (d/3)²)`，取值越接近 1 越接近参考。指数及其相邻窗差值均无失效概率或剩余寿命含义。
5. 单窗 d 达到 warning_z 时开始关注。连续 raise_windows 窗达到 alarm_z 后触发 OPEN，连续 clear_windows 窗不高于 clear_z 才 CLOSE。要求 `0 ≤ clear_z < warning_z < alarm_z`。演示值未经现场标定。模型是否报故障与当前 d 是否达到关注值不一致时，标记 REVIEW_DISAGREEMENT。持续告警仍独立计算。
6. 由单窗偏离生成 HIGH、LOW、NORMAL。签名列出的条件需全部满足。同一互斥组多解保留 ALTERNATIVES，不同组可并发。无规则时 UNSUPPORTED，未匹配时 UNKNOWN，证据缺失时 ABSTAIN。定位输出是部件假设。RUL 缺少寿命事件及删失合同，固定返回 UNSUPPORTED。

验证报告单列模型与单窗健康偏离的 TP、FP、TN、FN、覆盖率和拒答。空分母输出 null。它还报告所有故障中被检出的比例，防止只看已作答样本。独立记录之间没有连续性假设，不评估持续告警、定位或协方差效果。训练内部排序、验证集表现及现场外推应分开解读。

### 两个可选仓库的接入

在可访问对应源码的环境中安装经审核的版本。默认流程只用 scikit-learn 与内置规则。启用以下后端时按需导入，缺失依赖会报错，禁止静默替代。

```bash
python -m pip install "git+https://github.com/clonetimer/DOR.git@604fea653fb9f3f640ac2693496fff24d5dcd097" "git+https://github.com/clonetimer/torch_like.git@8d2916de81d003c398ebac3ef5ecff1487237583"
python -m phm_design.industrial replay --project demo --run demo/run.json --observations demo/observations.csv --backend torch_like --covariance --localization dor --output native.json
```

- `--backend torch_like` 经 R94 调用原生估计器工厂与运行时。默认 sklearn 通过相同候选接口执行，收据记录实际提供者。
- `--covariance` 在同组健康原始窗上单独拟合 MahalanobisHealthIndex，输出多通道相关性偏离和独立参考指数。它不改变阈值状态机。
- `--localization dor` 通过 DOR 的 localize_faults 复核完整签名，要求支持度 1、矛盾比例 0。若原生结果与规则候选不一致则终止。只传离散证据和本体。

## 4. 用 DOR 液压泵派生特征做对照

将 DOR 检出到本仓库的同级目录，并保留原始文件行尾。以下命令从 source_product 运行。

```bash
python scripts/replay_dor_pump.py --fixture ../../DOR/examples/hydraulic_pump --compare-supervised --output pump-evaluation.json
```

固定使用 DOR 提交 `604fea6` 的 `UCI-Hydraulic-Pump-stable` 特征表。该表不提供本流程要求的可核验设备身份与 UTC 会话，脚本单独复用健康偏离算法，沿用已有分组。模型只见 PS1、PS2、FS1、FS2、EPS1 的均值和 VS1 的 RMS。标签 0 表示泵正常，1 和 2 合并为泵异常。本节的第一阶段脚本对完整表核验哈希并检查分组，cal/test 的传感器与标签不参与训练、评分或阈值选择。

| 方法 | 训练数据 | 验证检出 | 验证误报 | 漏报 |
|---|---|---:|---:|---:|
| 全局健康参考，d ≥ 5 | 249 个泵正常周期 | 66/160（41.25%） | 3/80（3.75%） | 94 |
| 固定随机森林，40 棵树、种子 42 | 729 个有标签周期 | 160/160（100%） | 1/80（1.25%） | 0 |

全局阈值漏掉过半故障，不能据此设定现场告警。监督对照是在检查第一行结果后追加的探索性试验，两者使用的标签信息不同。该对照没有运行 R96 选型，未做独立盲测，不能证明跨设备泛化或现场准确率。

## 5. 代码与验证

| 模块 | 职责 |
|---|---|
| industrial_contracts/json_io.py、torch_like_bridge.py | R93、R95 与新入口共用 JSON 读取，R94 记录实际提供者、隔离可变参数并检查预测行数 |
| industrial/telemetry.py、selection.py | 限定输入与时间边界、字节校验、预处理和分组选择 |
| industrial/health.py、health_bridge.py、localization.py | 健康参考、告警状态、协方差指数和签名复核 |
| industrial/workflow.py、evaluation.py | 隔离训练、无标签回放和留出评估 |
| scripts/render_industrial_replay.py | 本地只读 HTML 报告 |

```bash
python -m pytest -q tests/phm_design -k industrial
python -m pytest -q tests/phm_design
```

可选依赖测试仅在提供者可用时运行。原版本核验与稳定版支持范围见 [Stable Core 说明](STABLE_080_RELEASE.md)。
