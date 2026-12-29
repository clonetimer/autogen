# 从四份描述到可复核的模型

先读[组件协议与字段示例](COMPOSITION_PROTOCOL_CN.md)。首次使用建议运行给料机示例，对照同一组观测完成两种任务。示例为合成数据，标签规则、资源预算和精度均不能直接作为工厂验收标准。

## 一次复现

在源码的 `source_product` 目录中使用独立 Python 环境。已安装含本功能的 wheel 并配好 `scripts`、`examples` 时，跳过安装命令。以下以 Linux 和 Python 3.12 为例。

```sh
python -m pip install .
python -m scripts.run_composition --out demo
```

打开 `demo/phase/network.html`，切换候选图、点击节点查看形状、内部算子和参数量。页面展示训练内比较，独立评估另存于 `validation.json`。可下载四份描述或指定候选图，离线使用。复现实验采用 CPU 单线程。不同计算环境可能造成浮点差异。

| 目录 | 改变的因素 | 样本路径 | 核对重点 |
|---|---|---|---|
| `phase`、`mass` | 任务描述及索引的目标值 | 各自的 `samples` | 两份波形、数据、组件和策略逐字节相同 |
| `sorting`、`quality` | 表格分类、表格回归 | 各自的 `samples` | 输入为向量，跳过时序编码与读出，只有训练内比较 |
| `pump` | 泵的二分类基准 | `pump/samples` | 训练设备与独立评估设备隔离 |
| `custom` | 仅改组件目录 | `pump/samples` | 新的 `mean_tail4` 能参与比较，简单均值基线胜出 |
| `pump-update`、`pump-body`、`pump-all` | 仅改迁移策略 | 共用 `pump-update/samples` | 三次拟合均从同一个 `pump/fit/model.json` 开始 |

每个案例用 `cards/` 存四份输入，用 `fit/` 存候选和排除原因（plan）、选型与拟合审计（report）、接线（graph）、数值快照（model）。每个文件均为 JSON。根目录的 `summary.json` 汇总各案例，`controls.json` 保存独立的结构对照实验。生成器在所有候选和迁移策略确定后才打开独立评估样本。

## 从零逐步运行

以下命令使用新路径，避免覆盖旧证据。单独生成输入、导出规范、验证单个文档均可在未安装 Torch 的源码环境用 `PYTHONPATH=src` 完成。组网分析、训练和推理需安装项目依赖。

```sh
python -m scripts.run_composition --inputs-only --out input
python -m phm_design.composition schema --out schemas
python -m phm_design.composition validate --kind components --input input/phase/cards/components.json
python -m phm_design.composition plan --cards input/phase/cards --samples input/phase/samples --output before.json
python -m phm_design.composition fit --cards input/phase/cards --samples input/phase/samples --out first
python -m scripts.render_composition --cards input/phase/cards --plan first/plan.json --report first/report.json --output first.html
python -m phm_design.composition evaluate --cards input/phase/cards --samples input/phase/samples --model first/model.json --output held.json
python -m phm_design.composition inspect --cards input/phase/cards --graph first/graph.json --output detail.json
```

- 不提供 `--samples` 的 `plan` 只检查结构与单样本资源。加入样本后会核对 TRAIN、类别覆盖和全批训练内存估算。只做模型设计时不要提供独立评估数据来挑选网络。
- 将 `--graph first/graph.json` 传给初始 `plan` 或 `fit` 可固定拓扑。固定图仍需通过类型和预算核对。图不含权重，换用另一个任务会由输出头重新解析输出宽度。
- `predict --cards input/phase/cards --model first/model.json --input batch.json --output predictions.json` 接受按通道排序的数值数组。时序形状为 `[批量,采样点,通道]`，表格为 `[批量,特征]`。传入原始数值，沿用快照的归一化。
- 自有样本沿用[输入索引和波形格式](design_input_guide_zh.md)。时序用 `train.csv` 的 `record_id` 对应 `signals/<record_id>.csv`，评估另用 `validation.csv`。表格特征直接放索引。标签列名固定为 `target`，具体语义来自任务描述。已有 V6 初始包可用 `convert --bundle 目录 --out 新目录`，先审阅转换回执。V6 更新包不能当作初始模型。

## 引擎怎样选图

1. 检查端口与算子约束。按目录顺序和深度生成串联、共享前缀及双路融合结构，限制为最多 96 条单路路径、384 次提案。搜索有上限，目录顺序可能影响覆盖，不保证全局最优。
2. 展开组件，检查每条边的形状、权重数、乘加量和估算内存。按展开结果去重。先保留一个低成本简单基线，再优先覆盖更多不同组件。泵示例共检查 384 张图，其中 161 张的逐元素融合尺寸不一致，223 张可行，预算允许训练 6 张。
3. 只用 TRAIN，按物理设备留一选型。初次设计至少两台设备，分类时每个类别至少由两台设备提供。二分类采用最差召回率与特异度指标时，每台设备均需两类。各折单独拟合归一化。先比较最差设备，再比较设备等权平均，最后按参数量、估算乘加量、算子数和图摘要确定顺序。MAE 越小越好。
4. 用全部 TRAIN 重拟合入选结构。假设有 K 个候选、D 台设备，总计 K × D + 1 次拟合，最多 64 次。例如 6 个候选、4 台设备共 25 次。单次拟合时间在训练过程中核对，内存为估算值。需要硬限制时应在外部设置作业资源上限。

## 用新设备更新指定组件

下例接续上面的 `input` 目录。泵示例中的 `n0` 为卷积，其他模型先检查自身的 `graph.json`。选择 `head` 只更新输出头，`all` 更新全网，`n0,n2` 表示两个可训练实例。

```sh
python -m phm_design.composition fit --cards input/pump/cards --samples input/pump/samples --out parent
python -m phm_design.composition transfer --cards input/pump/cards --parent parent/model.json --trainable n0 --steps 10 --out changed
python -m phm_design.composition fit --cards changed --parent parent/model.json --samples input/pump-update/samples --out child
python -m phm_design.composition evaluate --cards changed --model child/model.json --parent parent/model.json --samples input/pump-update/samples --output paired.json
```

父模型摘要、观测、任务和组件目录必须匹配。子模型继承拓扑与归一化，重建优化器，只读取有标签的新 TRAIN。分类增量批次应覆盖全部类别。下一批可以再绑定子模型。历史检查覆盖训练设备、记录标识和非恒定波形摘要。评估清单需另行管理，程序不会跨实验登记所有已看过的验证集。父子得分用于人工复核，程序不会自动替换现场模型。数据通道、任务定义或目录变更时应重新设计和评估。

## 合成实验结果与解释

给料机的 84 个周期来自 7 台合成设备。4 台共 48 个周期参与训练，3 台共 36 个周期独立评估。两个任务均选中共享统计读出，将 14 维统计量与其 8 维非线性变换拼接后输出。分类头宽度 3，回归头宽度 1。

| 任务 | 参数量 | 独立设备等权平均 | 最差设备 |
|---|---:|---:|---:|
| 峰值时段三分类 | 189 | 宏 F1 为 0.8261 | 0.7407 |
| 净重回归 | 143 | MAE 为 0.5696 g | 0.6359 g |

泵的父模型有 38 个参数。新批次来自 3 台设备，共 12 个有标签窗口。三种更新分别解冻输出头的 14 个参数、卷积的 24 个参数和全部 38 个参数。在 6 台独立设备共 72 个窗口上，父模型与三种子模型的最差召回率和特异度均为 1。该样例能检验冻结和配对评估流程，未显示迁移带来性能增益。

另用 5 张预先固定的图和 3 个种子检验时序信息。相邻卷积和膨胀率 4 的卷积均为 38 个参数，每窗估算 588 次乘加。在专门按相邻关系构造的波形上，两者平均平衡准确率为 1.0 和 0.5，均值与统计读出为 0.5，加入并行支路为 1.0。交换周期中间两点会同时翻转真值，相邻卷积相对原标签的分数降至 0。这只说明模型利用了该合成任务的局部顺序，无法推断真实设备上的优势。

当前执行范围为同步定长数值时序和数值表格的监督分类、回归。新组件可组合受支持的算子。新增底层算子仍需开发形状推导、资源估算、计算实现和测试。异常检测、寿命估计、预测等任务可以保留描述，但这条组网路径会拒绝执行。现场标签、算力、延迟、误报漏报成本和允许的退化量均待按设备确认。
