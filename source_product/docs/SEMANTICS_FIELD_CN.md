# V8 现场接入指南 · 从一次检修决定开始

**已有原始波形但缺少可靠标签时**，请先按[无标签波形入口](SEMANTICS_RUN_CN.md)交付采集记录，填写 `label` 为 `null`。这一步不需要工单和故障类别。以下章节适用于准备监督建模或追溯证据的阶段。

先请值班人员找出一次**当时需要判断、事后有人复核**的记录。把当时可见的画面、实际导出文件和后续工单放在一起，按时间重放。若记录里只有一句“已换阀”，先查清当时的症状、换件依据和复测结果，再决定能否标记为阀故障。

本指南给出项目内的输入约定。下文的单窗示例均为合成记录，采样率、延迟和判断条件仅用于演示文件如何相互对应。完整实验由 `examples/semantics/field_cases.py` 生成，另有自己的通道、目标和时间参数，请成套使用。

## 1. 先完成一张现场核对表

| 谁来核对 | 从现场取什么 | 怎样交给下一环节 |
|---|---|---|
| 运维负责人 | 哪个工况、哪个时刻、谁需要什么判断，收到结果会做什么 | 写入 `needs.json` 的 `decision`、`action`、`decision_delay_s`。区分当前诊断和未来预警 |
| 设备管理人员 | 台账编号、安装位置、机组换装历史、测点与工单设备号对照 | 统一为稳定的 `physical_id`。同一台设备换班、换传感器或更改点名后仍保持同一身份。整机更换另立身份 |
| 自动化与数据人员 | PLC 点表、历史库导出、时区、质量码、实际采样间隔、最晚可读时间、单位及聚合方式 | 在 `observations.json` 的 `sources` 登记来源，用 `bindings` 把原始点名绑定到模型通道。另存换算、时钟校正和点位变更记录 |
| 检修或检验人员 | 症状、初判、处置、复测、最终判断、确认时间与原始编号 | 在任务说明中写清真值规则。将确认结果与观测窗逐条关联。告警、检修建议及换件动作分别保留，避免混作真值 |
| 数据责任人 | 可用于本项目的字段、用途、授权范围、保留期限 | 按来源填 `permission`。未核实填 `unknown`。保留审批依据，输入文件里不写人员姓名、密钥或无关工单正文 |
| 算法与业务人员 | 哪些信息不可缺少，哪些只是希望利用，如何验收 | 用 `requirements` 指定通道、信息类型、优先级与最低观测条件。另在任务卡中定义类别、目标单位和评价指标 |

**先看导出的原始记录。** 画面每秒刷新一次，历史库可能只保存每分钟均值，或者仅在变化时写入。分别核对传感器采样、归档和接口实际到达时间。无法确认时登记缺口，不用默认采样率、零延迟或“正常”占位。

**按现场能重复的规则切窗。** 例如，以当时已收到的加载开始信号为起点，取随后固定时长的记录。保留同工况下没有报修的运行段，另行复核。只回查维修前的窗口，会漏掉大量无需维修的运行记录，无法据此估计日常误报负担。

## 2. 选择能兑现的数据形式

每个案例用 `cards/` 保存[原有四份设计描述](COMPOSITION_PROTOCOL_CN.md)，用 `info/` 保存 `observations.json` 和 `needs.json`，用 `raw/` 保存下表中的记录。说明文档和图片可以登记为来源，当前执行入口只读取按约定整理的数值观测与确认记录。

若尚无可靠的测点映射，可先登记已知的 `sources`，让 `bindings` 保持为空数组。监督依据待核实时把 `label.verification` 记为 `unknown`。这能保留调查进度，仍会阻止缺少证据的训练。

| 现有资料 | 可回答的问题 | 接入方式与限制 |
|---|---|---|
| 历史库逐点数据和明确对应的复核工单 | 当前窗口内出现怎样的变化，是否需要人工复核 | `historian` 读窗口、测点和工单三表。要求定长、同频、同步，检查逐点可用时间 |
| 点检数值表和独立复测结果 | 在点检结束时估计本次复测值，或识别当前类别 | `v7` 读数值表及到达与确认表。已有等间隔波形也可使用 V7 索引和逐窗信号文件 |
| 只有告警清单、月度统计、工单文字或照片 | 能整理事件与补采清单。原始波形内部的变化次序仍未知 | 先登记 `event_csv`、`text`、`image` 等形式。保留原始证据，补取触发前后的测量值，或由业务方重新定义只需汇总量的任务 |

### 如何把业务问题翻译成信息需求

| 想分辨什么 | `information` | 核对重点 |
|---|---|---|
| 水平、波动大小或极值 | `level`、`dispersion`、`extrema` | 明确统计覆盖的时段。全窗均值无法还原单次尖峰 |
| 末点或首末变化 | `last_value`、`net_change` | 确认首末样点有效。净变化为零也可能经历过往复变化 |
| 相邻点先后关系、全窗交互 | `local_order`、`global_context` | 核对时间分辨率与覆盖范围。全窗交互本身不保证能识别排列 |
| 多个通道共同作用、点检记录中的数值 | `channel_interaction`、`tabular_value` | 前者至少两路并核对工况与时间对齐。后者只利用表格已有数值 |

每条需求用 `channels` 指定测点，`min_samples` 表示窗口内最低样点数，`min_hz` 表示最低采样率。缺少 `required` 信息会阻止对应方案，`preferred` 允许记录缺口后继续比较。组件能力从实际算子和接线推导。能形成计算路径，只说明具备利用该信息的条件，仍需用未参与选型的设备检验效果。

## 3. 示例一 · 压缩机压力窗口与事后工单

假设值班人员需要在加载段结束后 0.2 秒内，判断本次是否出现往复波动。以下两组压力读数的均值、标准差、极值、首末点都相同。

| 窗口 | 第 1 点 | 第 2 点 | 第 3 点 | 第 4 点 |
|---|---:|---:|---:|---:|
| 往复变化 | 6.1 | 6.7 | 6.1 | 6.7 |
| 单次上升 | 6.1 | 6.1 | 6.7 | 6.7 |

因此本例要求利用相邻点的先后关系。如果导出文件只剩均值，增加卷积层也无法恢复原始排列。即使识别出往复变化，具体故障原因仍需另行核实。

**关联设计卡。** 在 `data.json` 设 `sequence`、`window_samples=4`，通道 `pressure` 的单位为 `bar`，采样率 2 Hz。在 `task.json` 定义分类目标 `pressure_pattern`，类别为 `OSCILLATING` 和 `SINGLE_RISE`，依据复核后的记录标注。示例只考虑这两种模式，遇到稳定、下降或无法判断的实际记录，应先明确其他类别和复核规则。这里只展示一个窗口的文件对应关系，单窗不足以训练模型。

**info/observations.json**

```json
{
  "schema": "phm.autogen.observations.v1",
  "adapter": "historian",
  "as_of_utc": "2026-05-20T00:00:00Z",
  "sources": [
    {
      "id": "hist", "kind": "historian", "form": "long_csv",
      "permission": "approved", "availability": "online",
      "description": "加载段出口压力逐点导出，保留测量和可用时间。"
    },
    {
      "id": "cmms", "kind": "work_order", "form": "event_csv",
      "permission": "approved", "availability": "offline",
      "description": "检修人员对本次加载段的复核结论。"
    }
  ],
  "bindings": [
    {
      "channel": "pressure", "source": "hist", "field": "PT_01",
      "unit": "bar", "representation": "raw", "sampling_hz": 2,
      "max_delay_s": 0.4
    }
  ],
  "label": {"source": "cmms", "field": "target", "verification": "confirmed"}
}
```

**info/needs.json**

```json
{
  "schema": "phm.autogen.needs.v1",
  "target": "pressure_pattern",
  "decision": "加载段结束时判断本窗压力是否出现往复变化。",
  "action": "将往复变化窗口提交值班人员复核。",
  "decision_delay_s": 0.2,
  "horizon_s": 0,
  "requirements": [
    {
      "id": "adjacent", "information": "local_order", "channels": ["pressure"],
      "priority": "required", "min_samples": 4, "min_hz": 2,
      "rationale": "区分幅值分布相同、相邻变化方向不同的两类窗口。"
    }
  ]
}
```

**raw/train.windows.csv** 定义每台设备的观测区间。窗口含起点、不含终点，同一设备的窗口不可重叠。

```csv
record_id,physical_id,session_id,environment_id,start_utc,end_utc
r01,cmp01,run01,loading,2026-05-19T10:00:00Z,2026-05-19T10:00:02Z
```

**raw/train.points.csv** 每个测点每个时刻一行。`time_utc` 是现场测量时刻，`available_utc` 是诊断程序最早能读到该值的时刻。归档后补写的值要保留真实到达时间。

```csv
physical_id,source,field,time_utc,available_utc,value,unit,quality
cmp01,hist,PT_01,2026-05-19T10:00:00Z,2026-05-19T10:00:00.1Z,6.1,bar,GOOD
cmp01,hist,PT_01,2026-05-19T10:00:00.5Z,2026-05-19T10:00:00.6Z,6.7,bar,GOOD
cmp01,hist,PT_01,2026-05-19T10:00:01Z,2026-05-19T10:00:01.1Z,6.1,bar,GOOD
cmp01,hist,PT_01,2026-05-19T10:00:01.5Z,2026-05-19T10:00:01.8Z,6.7,bar,GOOD
```

**raw/train.orders.csv** 只提供监督依据。`confirmed_utc` 是本次判断得到确认的时刻，不能把报修时间、关单时间或任一维修动作直接当作确认时间。

```csv
order_id,physical_id,record_id,source,confirmed_utc,status,target
WO_0519,cmp01,r01,cmms,2026-05-19T11:00:02Z,CONFIRMED,OSCILLATING
```

**按时间重放。** 最后一次采样发生在 10:00:01.5，读数在 10:00:01.8 可见，延迟 0.3 秒，满足 0.4 秒上限。窗口结束于 10:00:02，决策截止于 10:00:02.2。一小时后确认的工单能用于次日的离线训练，不能回填到当时的模型输入。

- 每个测量值都要满足 `time_utc ≤ available_utc ≤ end_utc + decision_delay_s`，且传输延迟不超过该通道的 `max_delay_s`。只看到导出文件创建时间时，无法证明逐点到达时间。
- 复核时间满足 `end_utc ≤ confirmed_utc ≤ as_of_utc`。快照截点也须覆盖决策截止时刻。`horizon_s=0` 表示判断当前窗口。后续才确认真值，与预测未来故障是两回事。当前入口不执行正预测跨度。
- 按 `physical_id` 和 `record_id` 精确关联。每窗一条确认记录，每个确认编号只用一次。一张工单覆盖多次运行时，请先复核能明确归属的窗口。不要按最近时间关联，或复制工单号、改编号扩充样本。

## 4. 示例二 · 点检读数与实验室复测

假设点检结束时已经可以读取现场油温，实验室随后给出本次取样的黏度。用 `v7` 适配器录入数值表格。这里仅演示一个输入字段的格式，油温能否有效估计黏度仍待验证。

- 输入来源用 `inspection`、`table_csv`，通道 `oil_temp` 绑定 `snapshot`、`degC`，不填 `sampling_hz`。本例假设在线可读，允许的输入延迟和决策延迟均为 5 秒。
- 标签来源标识为 `lab01`，类型为 `lab`，字段为 `target`，复测值单位在回归任务卡中定义。要求 `tabular_value`，最低 1 个数值，`min_hz=0`。

**raw/train.csv** 在 `target` 之后按通道顺序填写输入。本例模型只读取 `oil_temp`。

```csv
record_id,physical_id,session_id,environment_id,start_utc,end_utc,target,oil_temp
r02,unit02,run02,rated,2026-05-19T09:59:00Z,2026-05-19T10:00:00Z,43.5,52.1
```

**raw/train.availability.csv** 的 `source` 对应标签来源。`available_utc` 记录本窗全部输入就绪的时间，`confirmed_utc` 是复测结果确认时间。

```csv
record_id,physical_id,available_utc,source,reference_id,confirmed_utc,status
r02,unit02,2026-05-19T10:00:03Z,lab01,LAB_02,2026-05-19T13:00:00Z,CONFIRMED
```

表格输入的就绪时间从 `end_utc` 起算。若实际点检表在当晚才录入，不能假设当天上午已能读取。已有 V7 时序索引时，另提供 `signals/<record_id>.csv`，按窗口最后一个采样点核对就绪时间。V7 附表只记录整窗最晚就绪时刻，无法证明每个通道的逐点延迟。

## 5. 不满足条件时交回谁处理

| 发现的问题 | 处理建议 |
|---|---|
| 只有告警，工单待核实，或从未见过故障 | 检修人员保留 `weak` 或 `unknown`，安排复核并单独记录确认正常的窗口。无工单不能推定正常。只有健康窗时，当前监督分类无法验证故障召回 |
| 设备号映射不明或权限待定 | 台账负责人复核设备更换日期和测点绑定。数据负责人核实使用范围，确认前停用相关字段 |
| 存在坏点、缺点、重复点、不同频率或非等间隔 | 自动化人员检查采集与归档设置，保留质量码。优先取同频原始数据，或另行设计只使用决策前信息的对齐方法并留存转换记录。避免随意填零、插值或将坏点重标为 `GOOD` |
| 已知输入来不及到达，或实际延迟超过声明 | 核对现场时区、历史补录和接口队列。可移除迟到通道，或由业务方批准更晚的判断时间后重新验算 |
| 资料满足任务要求，但候选网络丢失关键信息 | 算法人员检查实际路径。如先做全窗均值再接全连接，无法区分前述两种排列。保留简单统计基线，另比较均值之前处理相邻关系的方案 |

交付前按 UTF-8、英文逗号和示例列序导出，时间统一转换为 UTC 并带 `Z`。训练和独立评估使用不同物理设备。评估文件把 `train` 前缀换为 `validation`，避免复用训练记录和确认编号。**格式通过、证据可用、模型有效和允许现场使用应分别复核。**

## 6. 与公开记录对照

以下资料帮助核对现场假设。示例没有使用这些数据集的样本进行训练。

- [UCI MetroPT-3 压缩机数据](https://archive.ics.uci.edu/dataset/791/metropt%203%20dataset)的传感器记录没有逐点标签，另列故障报告区间。页面两处还分别写了 1 Hz 与 0.1 Hz。接入时应核对原文件时间戳和采集说明，不能仅凭简介确定频率或赋予窗口标签。
- [UCI 液压试验台数据](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)按 60 秒周期组织，压力、流量和温度分别采用 100、10、1 Hz，状态按周期标注。需要先处理不同时间尺度。多个循环不能代替多台独立设备。
- [NIST 发布的维修工单研究](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=926042)讨论了结构化字段与自由文本混用的工单。[另一项工单标注研究](https://www.nist.gov/publications/agreement-behavior-isolated-annotators-maintenance-work-order-data-mining)区分了症状、可能原因和采取的措施。现场应另行明确哪些证据足以确认具体任务的标签。
