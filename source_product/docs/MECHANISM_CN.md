# V10 工业设备机理知识与信息关系图

把设备资料、测点字典、分段观测和已有规则编译成可审计的图。图中有向关系的含义取决于关系类型。设备组成、控制假设、计算依赖和因果效应需要分别判断。所有输出限离线研究，`production_approved` 固定为 `false`。

## 用自己的设备试运行

在安装开发版的环境中，切到 `source_product` 或开发包顶层。源码运行可设置 `PYTHONPATH=src`。以下命令均使用新输出路径，不覆盖原有文件。

```bash
python -m phm_design.mechanism schema --out mechanism.schema.json
python -m phm_design.mechanism build --card examples/mechanism/card.json --out static
python -m phm_design.mechanism observe --card examples/mechanism/card.json --csv examples/mechanism/series.csv --train-end 128 --out loop
python -m phm_design.mechanism verify --run loop
python -m phm_design.mechanism view --run loop --out loop.html
```

示例为合成换热回路。160 行中前 128 行构图。`T_in` 与转发值 `backup` 共同遮挡。重建 `T_in` 或 `T_out` 时也禁用温差 `delta`。仅运行命令为 1 时核对温差，60 行满足条件，平均绝对误差为 0 K。这只能检验示例算术和选行。

### 最少要提供什么

复制 [card.json](../examples/mechanism/card.json) 修改。即使没有关系说明，也可保留一个 `kind=scope` 的逻辑范围、通道字典、一条字典来源以及空的 `relations`。无波形可先编译静态图。无物理拓扑的测点保留归属缺失或仅归属范围的提示。

| 字段 | 约定 |
|---|---|
| `schema, id, title, context, split` | 固定版本 `phm.autogen.mechanism.v1`，设备卡编号、标题、采集与工况说明、划分原则。文字划分原则用于审阅，数值截止行由调用方明确指定 |
| `entities[]` | 每个设备、子系统或范围提供 `id, label, kind` |
| `channels[]` | `id, label, unit, hz, role, use`。建议加物理量标识 `quantity` 和原字典分类 `source_type`。Hz 是当前导出序列的频率 |
| `evidence[]` | `id, kind, scope, source, note`，可附 `sha256`。说明摘要覆盖的具体对象及版本 |
| `relations[]` | `id, kind, inputs, outputs, evidence, condition, note`。端口和证据为非空编号列表。可加 `domain`、`lag_steps`、`formula`、`when` |
| `exclude_fields[]` | 波形之外的标签、场景、设备编号、批次、工单等。已列在通道内的量用 `use` 管理 |

编号以英文字母开头，后接字母、数字、句点、下划线或连字符，最长 96 个字符。忽略大小写查重，引用须逐字匹配，保留 `inferred.` 前缀。单卡最多 512 个实体、256 个通道、1024 条来源、4096 条声明。输入模式为 JSON Schema Draft 2020-12。`validate` 另行核对引用、角色、频率、公式单位、证据及环路，不能只通过 JSON 类型检查。

角色为 `sensor, status, command, setpoint, derived, context, unknown`。`input` 表示可进入候选范围，`review` 暂缓，`exclude` 明确排除。角色未知的字段不能标为输入。单位用原文精确匹配，大小写和记号差异需先确认。`quantity` 与 `domain` 是可扩展标识，不自动换算物理量或证明跨设备等价。

### 可选的已对齐 CSV

```csv
segment,sample,T_in,T_out,delta,backup,run
0,0,24,23,1,24,0
0,1,24.25,23.125,1.125,24.25,0
1,0,25,23,2,25,1
```

UTF-8，首两列固定。`segment` 为非负、单调不减的段号，每段 `sample` 从 0 连续增长。换设备、工况中断、时钟重置和长缺口应切段。空单元格为缺测，禁止显式 NaN、无穷及重复列。只读取指定前缀，`--train-end` 为不含表头的行数。最多 32 MiB、15 万训练行、32 个同频通道，允许只提供字典子集。时钟同步和单位确认由上游负责，程序不从文件名推断时间，不自动插值。多频率可分开运行。来自不同设备的观测应单独构图和划分，不能拼接为一次连续采集。

## 关系、证据与条件

| `kind` | 有向端口或分组含义 | 约束 |
|---|---|---|
| `contains` | 系统 → 部件 | 实体之间，禁止组成环 |
| `measures` | 实体 → 通道 | 支持共享测点，`scope` 只表示字典归属 |
| `transfer` | 物理传递假设或资料关系 | 同为实体或同为通道，允许反馈 |
| `control` | 控制输入 → 受控对象 | 通道关系至少一个输入为命令、状态或设定值 |
| `derives` | 有序输入集合 → 单个派生量 | 同刻依赖无环，公式保留完整输入顺序 |
| `association` | 无向统计关联 | 不产生因果方向，不直接触发遮挡 |
| `alias` | 同单位、同采样率的两路重复候选 | 保留各自测点标识 |
| `mask` | 需要共同隐藏的一组通道 | 必须来自显式策略 |

无向关系的两端合起来表示一个集合。图以关系为单位，保留多输入和多输出。一个通道对可以同时有文档、回顾与独立训练证据，计数时各条记录分别计入。

- `document / REFERENCE` 用于图纸、字典、规范等。`hypothesis / PROPOSED` 是待验证假设。观测单独不能支持有向关系。
- `observation / RETROSPECTIVE` 是回顾记录。`policy / PROPOSED` 仅用于明确提出的同步遮挡规则。规则可能来自历史审阅，须单独记录和做移除对照。
- `TRAIN_ONLY` 由统计模块对训练前缀产生，知识卡不能自行声明。外部 `observations.json` 含训练数据摘要、统计支持量和分类，复用时核对结构、字段、单位和摘要。摘要不能认证采集者或证明原始划分正确。严格验证应从原始训练数据重算。
- `condition` 保留文字条件。`when` 可表示最多 16 个条件的合取，例如 `[{"channel":"run","op":"eq","value":1,"unit":"0–1"}]`。允许 `eq,lt,le,gt,ge`。公式残差只统计所有条件满足的完整训练行。缺条件通道或没有满足条件的行返回 `unavailable`。控制与传递边上的条件仅作结构化声明。不会根据工况自动放宽遮挡。
- `lag_steps` 表示同频通道之间的非负步数。数值公式目前只支持同刻，正延迟关系不进入同刻数值闭包。

### 公式核对

只允许以下运算，不执行任意表达式。结果只用于复核。

| 运算 | 按序输入 | 输出与假设 |
|---|---|---|
| `water_heat` | 体积流量、回水温度、供水温度 | `sign × rho_kg_m3 × cp_j_kg_k × V̇ × (T回 − T供)`，转成 SI 计算。美制 GPM、L/min 或 m3/s，输出 W 或 kW，符号取 ±1 |
| `temperature_span` | 同标度温度 A、B | A 减 B，输出 K，华氏温差乘 5/9 |
| `dc_power` | 直流电压 V、电流 A | W |
| `sum, difference` | 两个同单位非温度量 | 同单位和或差。字段物理意义需由提供者确认 |

### 自动发现与信息可见性

1. 统计只用训练前缀。成对有效点至少 64、覆盖率至少 50%，两个标准差都大于 10⁻¹²。水平或段内相邻增量的 Pearson 相关绝对值达到 0.70 即可入选，增量至少 32 对。慢变化看至少 16 个段均值，每段至少 8 对且覆盖 75%。不足时改用段内不重叠的完整 32 点块。均值相关门槛为 0.80。缺测两侧不跨空档差分。
2. 同单位且覆盖至少 90% 时，完全同值或满足严格近重复门槛才作为别名候选。近重复要求水平相关至少 0.9999，增量相关至少 0.80，均方根误差和最大误差分别不超过较小标准差的 2% 和 10%。门槛属于探索性启发式，慢漂移、共同输入和自相关均可制造关联。
3. 对每个重建目标隐藏自身、明确遮挡组、资料或训练段支持的别名，再沿同刻数值依赖和条件传播到派生量。回顾性别名本身不改变训练输入。全局排除、待核实量及其别名和同刻数值后代也不可见。无唯一计算来源的派生量暂缓，派生量不能自动成为重建目标。
4. `targets[].allowed` 是候选上限。V9 桥接只对实际采集的同刻跨通道重建任务重新选取可见通道和最佳参考。采样率允许偏差 5%，单位必须一致。无剩余输入、目标受限或关联分数低于 V9 门槛时拒绝。未改变原 V9 命令，预测、时段填补及在线控制不使用此策略。

## 五套公开数据复现

```bash
python -m scripts.run_mechanism --kit KIT --out five
python -m scripts.run_mechanism --kit KIT --motor-zip motor.zip --chiller-zip chiller.zip --out five_full
python -m phm_design.mechanism guard --card five/metro/knowledge.json --config KIT/samples/metro/config.json --data KIT/samples/metro --out guarded.json
```

`KIT` 指上一阶段公开数据包 v1 解压后含 `catalog.json` 的目录。固定读取冷水机组 Brick 投影及三套随包节选。可选原包缺省时，电机和冷水机组只生成静态图。冷水机组另支持已核验的两段原包字节范围。原包与真实观测均不进入代码库。公开结果是本次固定切片的描述性计算。

| 数据 | 字典字段 | 进入统计 | 使用前缀 | 训练候选 | 总关系 |
|---|---:|---:|---|---:|---:|
| [LBNL 冷水机组](https://doi.org/10.6084/m9.figshare.22338244.v1) | 77 | 15 | 正常仿真 18,000 行 | 21 | 124 |
| [ZeMA 液压台](https://doi.org/10.24432/C5CW21) | 17 | 4 | 1,323 个完整周期 | 6 | 25 |
| [MetroPT-3](https://doi.org/10.24432/C5VW3R) | 15 | 5 | 压力节选 7,200 行 | 2 | 21 |
| [电机温度](https://doi.org/10.34740/KAGGLE/DSV/2161054) | 12 | 12 | 会话 17 的 9,578 行 | 18 | 32 |
| [Kelmarsh 风机](https://doi.org/10.5281/zenodo.16807551) | 11 | 10 | WT1 2021 年上半年 26,064 行 | 12 | 25 |
| 总计 | 132 | 46 | 独立建图 | 59 | 227 |

59 条中有 57 条统计关联、1 条同值和 1 条近重复。冷水机组保留 18 个实体、17 条组成和 79 条测点归属，含一处三方共享。其余四套只建立字典范围。液压台六对温度都落在慢变化类。跨设备泛化和故障识别尚未验证。

`summary.json` 中的 `automatic_groups` 去除了预先声明的遮挡、别名和关联。`guard.json` 与 `guard-automatic.json` 分别给出含先验和移除先验后的 MetroPT-3 结果。两者均保留 TP2、H1，TP3 和 Reservoirs 互相遮挡后最高绝对相关分别为 0.1730 与 0.1743，均低于 0.25。该对照只能说明本切片上的筛选一致。

每套目录包含 `knowledge.json`、`graph.json`、`policy.json` 和 `receipt.json`，有波形时另含 `observations.json` 和 `checks.json`。`verify` 核对文件集合、规范 JSON 摘要、图重建和策略重算。原始波形未写入，不能凭这些材料重算残差。运行目录中请勿添加其他文件。`index.html` 可离线查看，选择节点或关系查看证据、公式、训练统计与复核提示。
