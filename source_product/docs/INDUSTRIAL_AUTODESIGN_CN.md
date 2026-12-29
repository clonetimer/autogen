# 诊断与健康评估的自动设计、新设备接入和版本更新

这套流程面向同一设备系列的离线模型管理。可以从未标注会话开始初筛，补齐经确认的数据后再重训。程序自动选择诊断流程与健康评分方法，按工况校准，用共同的留出记录验收两个模型，并保存可恢复的版本。

本轮的“评估”包含设备健康状态评估以及对模型本身的验证。健康输出是相对健康参考的偏离和持续告警。故障部件来自预先定义的签名，仍需核实。没有寿命事件和删失信息，不预测剩余寿命。所有激活操作只更改本地离线版本，不向 PLC 或现场设备发出指令。

## 一次运行完整案例

在仓库的 `source_product` 目录或解压的源码包根目录中运行。示例为 Bash 和 Python 3.12。首次运行可用独立环境，仅安装默认后端的依赖。安装开发 wheel 后，以下模型命令也可用 `phm-design-industrial`。

```bash
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
export PYTHONPATH=src
python -m scripts.run_industrial_fleet --out demo
```

PowerShell 可使用 `$env:PYTHONPATH="src"`。命令只接受新的输出目录。预期为 `ACTIVE / ACTIVE / REJECTED`。用浏览器打开 demo/review.html 核对模型排名、共同样本与被拒绝的退化版本，打开 demo/replay.html 查看高负荷泵的后续告警。回滚演示发生在数据库副本上，demo/fleet.db 保持第二版启用。

若有[可选后端](INDUSTRIAL_PHM_CN.md)，用 `python -m scripts.run_industrial_fleet --integrated --out native` 调用 torch_like 估计器和协方差指数，由 DOR 复核离散签名。启用前会检查 DOR 可用性。协方差输出与部件定位不参与本轮的单窗验收。

## 接入决策

| 手头的数据 | 执行入口 | 可得结果 |
|---|---|---|
| 已有项目，仅有 TRAIN | design | 诊断候选、健康评分比较、拟合次数、未排名原因。不会读取验证或校准数据。 |
| 旧项目已启用，新设备仅有无标签会话 | screen | 同设备卡下的初筛。无同工况参考时输出 UNKNOWN 和 NEEDS_DATA。不会改变当前模型。 |
| 已有经确认的新增设备样本、独立健康校准和全新验证 | update | 自动合并并从头重训，和当前版本配对评估。默认生成待启用版本。 |
| 设备已进入训练 | future | 对新会话做推断，明确给出历史截止时刻、时间隔离与适用版本。 |
| 通道、单位、采样率、标签体系或设备系列改变 | 独立项目和新的 register | 单独建立设备卡和基线。不能把语义不同的通道直接拼在一起。 |
| 只有健康标签，没有故障验证 | design | 可按异常检测任务使用预设孤立森林和健康参考。不声称已验证故障召回，不能通过双标签验收。 |

### 从基线到一次更新

以下命令可单独在新目录中复现。用示例生成器制作三套完整项目。实际接入时，供应方只需提交符合下节格式的新增批次，省去 increment 导出步骤。

```bash
export PYTHONPATH=src
python examples/industrial_phm/make_fleet.py --out fleet
python -m phm_design.industrial design --project fleet/base --output design.json
python -m phm_design.industrial register --project fleet/base --policy fleet/policy.json \
  --registry assets.db --activate-if-passed --output base.json
python -m phm_design.industrial screen --registry assets.db --run fleet/next/run.json \
  --observations fleet/next/observations.csv --output screen.json
python -m phm_design.industrial increment --previous fleet/base --expanded fleet/next --output incoming
python -m phm_design.industrial update --registry assets.db --incoming incoming --output pending.json
candidate=$(python -c 'import json; print(json.load(open("pending.json"))["version"])')
python scripts/render_industrial_update.py --input base.json pending.json --output review.html
```

评审通过后运行下列命令。若希望后续明确授权的离线任务自动切换，可在 update 时加 `--activate-if-passed` 并跳过 activate。已经完成的批次不应再次提交。需要防止更新期间版本变化时，可同时传入 `--expected-active` 和当前完整版本摘要。

```bash
python -m phm_design.industrial activate --registry assets.db --version "$candidate" --output switch.json
python -m phm_design.industrial future --registry assets.db --expected-active "$candidate" \
  --run fleet/next/run.json --observations fleet/next/observations.csv --embargo-seconds 3600 --output future.json
python -m phm_design.industrial events --report future.json --truth fleet/next/event-truth.json --output events.json
python -m phm_design.industrial status --registry assets.db --output history.json
python -m phm_design.industrial review --registry assets.db --version "$candidate" --output accepted.json
```

需要回到父版本时使用 `python -m phm_design.industrial rollback --registry assets.db --expected-active "$candidate" --output rollback.json`。回滚后保留历史记录，旧评审不能再次覆盖新版本。register 和 update 的退出码 0 表示评审通过，仍需读取 decision 区分 PENDING 与 ACTIVE。退出码 3 表示评审完成但被拒绝，报告仍会保存。参数或合同错误返回 2。若提交后写报告遇到磁盘故障，可用 status 和 review 重新导出。

### Python 调用

```python
from phm_design.industrial import ModelRegistry
from phm_design.industrial_contracts.json_io import read_json

models = ModelRegistry("demo/fleet.db")
current = models.status()["active"]
report = models.replay(read_json("demo/fleet/next/run.json"),
                       "demo/fleet/next/observations.csv",
                       expected_active=current, embargo_seconds=3600)
print(report["active_version"], report["events"])
```

外部采集系统完成一个带清单的批次后，可调用 `models.update(incoming, expected_active=current, activate_if_passed=True)`。常驻文件监听、自动打标签、自动连接现场总线均未开启。每次更新都保留旧训练记录，执行批量重训和重新校准。单个无标签窗口不会改变模型。

## 数据准备和职责

设备工程师维护 equipment.json、trial.json、monitor.json，并确认信号单位、采样、故障标签、最小尺度和告警持续时间。数据保管方先划分角色，再生成窗口。验证的故障真值只能用于评估。完整样本格式见[设备与采集合同](INDUSTRIAL_PHM_CN.md)和[校准及事件合同](INDUSTRIAL_CALIBRATION_CN.md)。

首次 register 读取四张设计卡及 train 目录、calibration.json 和 calibration 目录、audit.json 和 validation 目录。新设备批次的实物模板位于演示的 next-incoming。

| 新批次输入 | 要求 |
|---|---|
| equipment.json | 与旧设备卡完全一致。equipment_id 标识本项目的设备类型，physical_id 才标识单台设备。 |
| increment.json | 与 train.json 的数据集元数据一致，records 只列新增 TRAIN、可选新增 CALIBRATION 和全新 VALIDATION。每条记录包含 record_id、physical_id、session_id、environment_id、role、source_sha256、start_utc、end_utc 和 label。 |
| train/ | 新设备经确认的训练窗。分类任务使用现有二分类标签。异常检测训练只允许确认健康记录。 |
| calibration/ | 新增的同工况健康样本。若沿用现有工况可保留原校准组，新增工况需要足够独立的健康参考和校准组。 |
| validation/ | 同时覆盖原工况和新增工况。每个受评设备与工况组合均需正常和故障两类。 |
| 各目录下的 CSV | 文件名为 record_id 加 .csv。每个文件恰好一个完整窗口，首列为 UTC 时间，后续列严格按试验卡顺序。传感器列禁止夹带标签。 |

按设备留出时，训练、校准和验证必须来自互斥物理设备。新增设备可以只带来一个已知工况的训练数据。新增工况的健康参考至少需要两台训练设备的三个健康窗。α = 0.1 时每个工况至少需要 9 个健康校准组。时间前推时，同一设备必须用不同会话，按训练、校准、验证顺序并满足隔离。时间前推新设备可以随批次提供自身的三个角色，旧设备仍需新的后续验证。跨设备的标签排名仅用于按设备留出二分类。显式未见工况研究应走原有研究接口。

每轮使用新的验证记录，包含被拒绝或已回滚的记录也不能在以后混入训练或校准。批次准备阶段核验字节、数值和时间，选型阶段只有 TRAIN。历史隔离只覆盖该数据库中登记的数据。设备身份和标签真实性仍需外部审核，初筛和普通推断会话没有登记为独立测试。

## 自动选型和验收规则

1. 诊断模型在声明的候选族及预处理范围内搜索。每窗从 W × C 个读数提取 C 个均值、中位数或均方根，输入不含设备 ID。每折轮流留出一台训练设备，只在其余设备上拟合预处理和模型。首先最大化最差组召回与最差组特异度的较小者，然后比较两个端点的分组平均值的均值、正常误报率和流程编号。单类训练组只排除无分母的端点。旧 fit 命令仍按原准确率目标执行。
2. 健康评估在同一工况内留出一台训练设备，分别比较最大标准化偏离、第三近邻距离。组内 AUC 按每对异常和健康分数计算，异常更高记 1 分，并列记半分。先比较最差组 AUC，再比较组均值，同分优先简单的最大偏离。任一折缺少两类或健康参考不足时明确标为 PRESET。只用健康数据的异常检测不做有标签排名。
3. 用选中的方法重新计算健康校准分数，每台设备或每次会话只贡献一个最大值。校准样本不进入模型训练。极端值、会话长度和工况偏移会影响分数分布。健康指数仍反映通道的标准化偏离，不能直接换算为故障概率。
4. 候选模型和当前模型读取同一批已验证的窗口，输出相同的 held_sha256。按模型和单窗健康两条路径分别报告覆盖率、召回和误报。每组及总体均需完整作答、双标签和绝对性能达标。相对退步只在双方都能作答的共同组比较，旧版完全未知的组按新增覆盖单列。部分覆盖不足以确定配对时拒绝。所有历史工况必须参与验收。
5. 初始 policy.json 明确 min_devices、min_recall、max_false_alarm 和 max_regression。最后一项按比例绝对差计算。设备留出时每种工况还要满足最少验证设备数。示例值为 2、0.8、0.2、0，只为展示软件流程，实际项目应先确定验收标准。策略、后端、α 和原项目合同随版本保留。
6. 诊断留组和全量重拟合合计至多 64 次。设备数上涨时，程序在拟合前按预算缩减试验数。若保留每个候选族的最低成本仍超限，诊断环节拒答。健康评分比较另有 64 次上限。协方差拟合和校准按工况另计。近邻方法会保留训练参考，样本与维数上升时耗时增加。各通道统计会丢失窗口内的波形、瞬态顺序与相位，应另行评估振动频谱类问题。

## 版本存储和边界

SQLite 保存经校验的训练及校准 CSV、合同、分数摘要、验证清单和评估结果。相同原始字节只存一份，验证原始 CSV 不写入数据库。激活和回滚使用事务及父版本检查。新进程从源记录重新拟合并核对选型和校准摘要，不加载可执行序列化权重。若依赖、实现或数据改变导致无法复现，拒绝恢复。建议固定环境并将数据库按原始工业数据管理，限制访问，使用 SQLite 一致性备份。摘要用于完整性核对，不能替代签名或访问控制。

本流程面向有界的离线实验，数据库随迭代增长，恢复时会重算训练流程。未进行吞吐、实时性或现场资格验证。一次已使用的验证不能再当作全新盲测。持续告警需要另行按整段会话进行事件级复核。

## 示例中的可核查结果

| 阶段 | 结果 | 解释 |
|---|---|---|
| 4 台泵建立额定工况基线 | 6 种诊断流程，25 次诊断拟合 | 另有 20 组独立健康校准数据。 |
| 新增 3 台高负荷训练泵 | 相同 24 条验证记录上，两条路径作答均由 12 条增至 24 条 | 共同额定工况的 12 条记录无退步，新工况 12 条由未知转为可评估。 |
| 新增错误标签批次 | 原模型检出 12/12，候选诊断为 7/12，健康评估为 6/12 | 24 个故障训练窗被故意错标为健康，退化候选未启用。 |
| 新设备后续会话 | 第 7 窗触发，第 10 窗解除，延迟 15 秒 | 一次合成故障，不能据此推断现场延迟分布。 |

保持合成数据和策略不变，仅将 sklearn 估计器种子分别设为 2026、2027、2028。三轮均通过正常接入并拒绝错标更新。坏批次诊断检出依次为 7、7、8 条，健康评估均检出 6 条。这只测试种子敏感性，三个结果共享同一批数据。

原数据为人工生成的固定对照，没有证明某个算法普遍优于其他算法。覆盖提高包含新增设备带来的观测信息。上阶段 DOR 液压泵派生表没有可核实的设备身份与连续时钟，不能用于本轮设备接入验收。
