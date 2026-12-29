# 从设备知识卡与训练观测生成分类网络

本页介绍如何从 V10 知识卡和训练观测生成候选、汇总跨设备证据，再把八类组件接入离线分类器。给料机示例检查单分支训练与重载，换热试验台示例检查八类组件的连线。各组件的实际贡献按 [P4 合成换热台结构对照协议](MECHANISM_P4_PROTOCOL_CN.md) 评估。

所有命令从 `source_product` 运行，使用已安装项目依赖的 Python 3.11 或 3.12 环境。下面的命令按 Bash 编写。PowerShell 用户可用 `$env:PYTHONPATH="src"` 设置源码路径。

## 最短运行路径

```bash
export PYTHONPATH=src
python -m scripts.run_mechanism_selection --out feeder-demo
```

使用一个尚不存在的输出目录。脚本先生成合成给料机数据，仅读取四台训练设备的 48 个周期。每台设备独立建图，单个周期内计算增量，跨周期与跨设备均不求差。任务为周期结束时判断负荷峰所在时段。输入仅有电机电流和螺杆转速，峰值时段标签只用于训练分类头及编码器。

四台设备分别产生 180 个有效增量对。演示要求各设备使用相同的知识卡，训练前缀摘要各不相同，输入次序、合格组件与通道组合一致。固定示例中四台设备都支持短窗卷积，自动生成的模型依次经过 TCN、时间均值和三分类输出头，共 99 个参数。拟合只使用训练组的标准化参数，在 CPU 上训练 32 步，核对参数确实更新以及保存和重载后分类输出逐位相同。

| 产物 | 如何复核 |
|---|---|
| `knowledge.json` | 查阅测点字典和设备归属。示例没有预填传递路径或指定组件 |
| `groups.json` | 比较各设备的训练波形摘要、关系、证据范围和候选 |
| `plan.json` | 检查共同候选、最小支持数和四份来源摘要 |
| `topology.json` | 检查输入次序、分支索引、连线和实际参数量 |
| `transform.json` 与 `weights.pt` | 重建训练组变换、标签次序和数值权重。只加载可信来源文件 |
| `summary.json` 与 `manifest.json` | 检查训练条件、重载结果和文件摘要 |

这里的合成任务只验证链路。三台留出设备的记录不参与此次运行。该脚本没有提供独立分类指标、现场故障识别结果或组件优越性结论。

## 用自己的知识卡查看候选

输入格式与[机理建图](MECHANISM_CN.md)一致。先用以下两条命令比较同一换热示例在两种任务下的可见信息。

```bash
python -m phm_design.mechanism select --card examples/mechanism/card.json --csv examples/mechanism/series.csv --train-end 128 --task classification --max-parameters 3000000 --max-latency-ms 100 --out candidates.json
python -m phm_design.mechanism select --card examples/mechanism/card.json --csv examples/mechanism/series.csv --train-end 128 --task reconstruction --target T_in --max-parameters 3000000 --max-latency-ms 100 --out masked.json
```

第一条命令检查分类组件资格。第二条命令以进水温度为同刻重建目标，候选只能使用出水温度与运行指令。备份通道和温差会泄漏目标值，必须一起遮挡。两次调用都只生成候选方案。下文的组网接口限定为分类任务。

`--train-end` 指当前训练折前缀行数。每次调用只处理一台设备、同一采样频率的同步时序。训练样本归属由调用方核实。重放时可用 `--expected-train-sha256` 传入已核准的训练前缀摘要，数值、通道顺序、分段或截止行变化都会使核对失败。摘要用于核对数据一致性，无法独立证明来源可信。

## 需求推导与拒绝条件

`select_components` 从原始知识卡和样本重新执行 `compile_case`，使关系图、公式复核、观测和遮挡策略共享同一来源。传入的原始知识卡必须满足 V10 校验。组件的能力、支持任务和预算来自 [P1 组件目录](../src/phm_design/mechanism_components.py)。没有证据触发的组件进入 `unmatched`，已评估的候选记录实际支持数、关系、证据和拒绝原因。

| 证据 | 可提出的组件 | 限制 |
|---|---|---|
| 训练段同步增量关联 | 短窗 TCN | 只统计段内有效增量对。卷积在完整窗口内使用双侧填充 |
| 水平和增量均关联 | 多尺度时序编码器 | 并行卷积后融合。是否受益需要消融验证 |
| 有文档的热传递，或文档传递关系与同一对测点的慢变化观测 | 状态空间模型 SSM | 统计关联不能创建物理传递边。显式非零时滞和附带工况条件的传递暂缓 |
| 文档别名和同一对测点的训练同值或近重复 | 共享分组编码器 | 聚合组内测点后编码。仍需遵守任务遮挡规则 |
| 有文档的设备组成和同一子设备的至少两个测点 | 拓扑 GNN | 排除逻辑归属节点。同属测点两两相连，邻接矩阵不含自环，逐时刻传递消息后按节点平均。共享归属不证明物理影响 |
| 有文档的可用公式 | 可微物理组件 | 限双输入加、减、温差，按原顺序绑定操作数。`when` 的条件通道必须可见，华氏温差需先显式换算 |
| 同一条公式在训练有效行存在非零平均绝对偏差 | 物理残差学习 | 观测与偏差一起编码。必须接入同一条物理预测，测量噪声也可能触发候选 |
| 已有文档依据的控制关系 | 条件状态转移 | 将指令、状态标志或设定值与响应状态分开，按时间顺序送入 GRU。端口不明、显式非零时滞或附带工况条件时暂缓 |

P1c 的原始知识卡入口仍只接受完整卡和经过编译的文档证据。回顾数据不会改写成训练观测。混合假设的关系保留待验证状态。新入口把训练证据绑定到具体通道对或公式，禁止跨关系借用。

## 跨设备选型与八类组网

[`common_selection`](../src/phm_design/mechanism_selection.py) 接收按设备标识索引的至少两份 TRAIN 分类方案。知识卡摘要、输入次序、预算必须一致，训练前缀摘要不可重复。函数按组件标识、**有序通道**及具体连线取合格候选的交集。某台额外支持的组件不会进入共同方案。给料机演示另有更严格的约束，要求四台设备的合格组合完全相同。

同一设备的重复证据只取一份，跨设备支持数取各台最小值。共同方案保存各台训练和方案摘要，并给每条关系加上设备标识前缀。残差与物理预测在每台设备上都要匹配同一关系。空交集不会自动放宽筛选条件。

以下片段只使用[合成换热台](../examples/mechanism/thermal_study.py)的四台 TRAIN 设备，查看组网结果。每个周期 16 点，包含 15 个相邻增量对。输入为原始测量值，设备标识和类别标签均不进入网络。

```python
import numpy as np
from examples.mechanism.thermal_study import TRAIN_IDS, device, knowledge
from phm_design.mechanism_selection import common_selection, select_components
from phm_design.mechanism_network import build_classifier

card = knowledge()
ids = [c["id"] for c in card["channels"]]
units = [c["unit"] for c in card["channels"]]
plans, windows = {}, []
for name in TRAIN_IDS:
    x, _ = device(name)
    windows.append(x)
    segments = np.repeat(np.arange(len(x)), x.shape[1])
    sample = (ids, units, np.concatenate(x), segments, len(segments), name)
    plans[name] = select_components(
        card, sample, task="classification", data_role="TRAIN",
        resource_limits={"max_parameters": 3_000_000, "max_latency_ms": 100.0},
    )
plan = common_selection(plans)
train = np.concatenate(windows).astype(np.float64)
model = build_classifier(plan, classes=2, hidden_size=8,
                         mean=train.mean((0, 1)).tolist(), scale=train.std((0, 1)).tolist())
print([b["component_id"] for b in model.topology["branches"]])
```

[`build_classifier`](../src/phm_design/mechanism_network.py) 每类最多保留一条分支。通常优先选择支持数较大的候选，再按通道、关系和连线确定顺序。物理预测与残差优先成对选择，比较两者中较小的支持数。缺少连线或匹配的物理前驱时，可在 `topology["excluded"]` 查看原因。非法连线或没有可用分支时拒绝组网。各分支按特征维拼接，经时间均值和线性层输出分类分数。

## 量纲、决策时间与证据边界

- **原始量纲。** 按 `input_channels` 顺序提供有限浮点张量，维度为批、时间、通道，每窗 2 至 4096 点。仅用当前训练折拟合 `mean` 和正值 `scale`，它们随 `state_dict` 保存。省略两者时模型内部使用恒等变换。给料机的纯 TCN 示例已在模型外标准化，重载时只应用一次变换。
- **条件公式。** 含物理分支时必须输入原始物理量。模型先在原单位下判断工况并计算公式，再用输出测点的训练均值和尺度转换预测值。换热台仅在 `run == 1` 时比较入口减出口与差温仪读数。条件不满足时物理和残差输出均置零，时间均值仍覆盖整个窗口。
- **决策时刻。** 输入限于决策时已完整取得的同步窗口。双侧卷积和全窗均值会使用窗口后部样本，示例只能在周期结束后判别。若需逐点实时输出，须另行验证因果性、通道到达时间与推理时延。
- **预算与效果。** 组件预算依据目录静态声明。组网另核实实际总参数量，`max_latency_ms` 不能替代目标硬件计时。上述片段只构建模型。训练折内选型、冻结后留出评估及组件消融按 [P4 对照协议](MECHANISM_P4_PROTOCOL_CN.md) 分开执行。留出结果不得用于修改本轮设计。

## 复核换热台的结构选择

按 [P4 对照协议](MECHANISM_P4_PROTOCOL_CN.md) 分开运行 `freeze` 和 `evaluate`。二者都要求新的输出目录。评估只加载可信来源的权重，并核对训练脚本、建图与组网代码、数据生成器和协议的文本摘要。跨平台复现时建议使用同一版本的 Python、NumPy 和 CPU 版 PyTorch。独立复训会重新计时，因此整份清单的摘要会变化。

| 记录位置 | 复核内容 |
|---|---|
| 训练 `study.json` 的 `devices`、`folds` | 每台的候选依据、每折实际采用的三台设备、均值和尺度 |
| `trials`、`selection.ranking` | 18 个模型的逐设备逐种子预测及两组排名。宏 F1 等比率由混淆计数按分数求均值，汇总后再转浮点，避免累加误差误判同分 |
| `selection.full_minus_drop` | 完整方案减去各删减方案的配对差异。每次重训会改变其他参数的初始化与优化过程，无法将差异解释为单个组件的独立因果效应 |
| `final`、`refits` 和 12 份权重 | 四台训练设备的公共方案、变换、每个入选模型的实际结构和参数量。拟合计时只覆盖优化循环 |
| 验证 `validation.json` | 逐设备和种子预测、混淆计数、平均分、最差设备、三个种子各自跨设备均值的总体标准差及 D 减 B、D 减 C 的配对差异 |

运行入口只实现这项合成换热实验。D 在完整方案和八种删减中选择；输入集合、设备结构和候选上限由实验预先固定。不同结构的计算量有差异。没有把统计相关当作传递关系，也没有为任意新设备自动确定物理方程。
