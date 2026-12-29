# 自动结构搜索与跨设备迁移学习

本功能面向同一设备类型、相同测点与采样合同下的离线二分类。既有表格模型和只有健康样本的监测流程保持原有入口。第四阶段用原始波形设计诊断器，继续用独立的健康参考、阈值校准与设备级验收管理更新。没有现场数据时，文中的参数、工况和成绩均来自合成泵。

## 1. 运行实验

在独立的 Python 3.11 或 3.12 环境中安装开发版。若使用源码，进入 `source_product` 或解压后的源码包根目录，执行 `python -m pip install .`。从交付 ZIP 根目录使用开发版 wheel 时，执行包内 README 的安装命令。以下模块命令在带有 `scripts` 和 `examples` 的根目录运行，输出路径必须是新路径。

```bash
python -m scripts.run_industrial_transfer --out demo
python -m scripts.run_industrial_transfer --multi-seed --out repeats
python -m scripts.probe_industrial_transfer --out sensitivity.json
```

先打开 `demo/review.html`。第一轮显示全部候选的结构与参数量，第二轮给出新工况上的五个对照，第三轮展示错标批次被拒绝的原因。`demo/replay.html` 用后续会话检查持续告警时序。演示会显式启用通过的版本，在数据库副本上回滚。若某轮未达到预设演示结果，脚本保留原始结果并返回 3。

可选的 `--integrated` 在已安装匹配版本的 DOR 和 torch_like 的环境中运行，增加部件假设和协方差健康指数。原始波形网络使用 PyTorch CPU，独立验收仅覆盖诊断和校准后的单窗健康判断。可选输出、连续事件和寿命预测均不计入验收。

## 2. 准备设备与数据

复用[数据格式](INDUSTRIAL_PHM_CN.md)、[校准合同](INDUSTRIAL_CALIBRATION_CN.md)和[增量接入规范](INDUSTRIAL_AUTODESIGN_CN.md)。可复制演示目录中的结构来组织自有数据。

| 对象 | 输入要求 | 用途 |
|---|---|---|
| 设备卡与监测卡 | 固定测点顺序、单位、同步采样率、窗口长度和健康特征。窗口为 2 至 4096 点，最多 128 个通道 | 单窗输入布局为 [批量, 时间点, 通道]，仅传数值波形 |
| 试验卡 | classification，两类含 healthy_label，unseen_physical_device 与 physical_group 配套。候选族从 linear、cnn1d、tcn、gru 选取 | 固定模型族、类别定义、计算预算和随机种子 |
| TRAIN | 建库至少两台物理设备，每台均有已确认的健康和故障窗。新增 1 至 15 台，每台仍需两类 | 学习结构、策略和模型参数，按设备分折 |
| CALIBRATION | 每个需覆盖的工况均应有独立健康设备。每台的最大偏离用于校准 | 只确定健康分数阈值，不训练网络 |
| VALIDATION | 每轮使用新的独立物理设备。每台各工况均有两类标签，覆盖所有新旧工况和策略规定的最低台数 | 固定模型后进行一次配对验收，含历史被拒和回滚版本的隔离检查 |
| 后续会话 | 已参与训练的设备、已知工况、新会话、满足隔离时间 | 检查持续告警，不属于独立设备验证 |

请在采集端维护真实设备与会话标识。文件摘要、带时间的信号摘要与角色互斥检查无法认证物理身份，也无法识别故意改时间戳并换标识的所有副本。不同设备共享采集源或重叠切窗时，应先按共同来源分组，避免跨角色。缺测、单位变化或测点不兼容时需重新核对数据合同。

**单台新设备的边界**　已有工况可沿用健康参考。单台新增训练设备无法在目标设备间留一，预设冻结编码器，只作独立验收。全新工况需至少两台训练设备合计提供至少三个健康窗，且通过独立健康校准和验证，才具备完整监测条件。未满足时可能因缺少训练参考而拒绝校准，或因覆盖不足而无法启用。只有无标签会话时可先用 screen，程序不会自标注或改写模型。

## 3. 冻结试验方案

在 `trial.json` 中指定 `"candidate_families":["linear","cnn1d","tcn","gru"]`。演示的试验预算为 `max_trials=6`、`max_fit_seconds=120`、`max_memory_mb=1024`、`seed=2026`。把以下内容保存为 `neural.json`。使用空对象也会按这些默认值补全。

```json
{
  "widths": [6, 10],
  "kernels": [3, 5],
  "max_parameters": 4096,
  "max_candidates": 6,
  "steps": 32,
  "transfer_steps": 10,
  "learning_rate": 0.02
}
```

- 网络族内按参数量升序，按声明的模型族顺序轮流取候选。线性基线使用每通道的均值和总体标准差。CNN 使用局部卷积和均值、最大值池化。TCN 加入因果扩张卷积和残差。GRU 使用最后时刻隐状态。各自输出两类 logits，0 表示健康，1 表示故障。没有校准分类概率。
- 卷积核为 1 至 31 的奇数，宽度为 1 至 128 的整数。单模型上限 100000 个参数，训练步数为 1 至 1000，学习率在 (0, 1]。超出窗长的卷积核及超参数量的结构会被跳过。候选数还受试验预算和 `floor(63 / 设备数)` 限制，剩余一次用于最终重训。查看 `neural.study.untried_families` 确认未试模型族。设备过多时可能只够试一个结构。
- 各折只用训练子集按通道计算标准化统计，按类别样本数的倒数加权交叉熵，全批次 Adam 优化，梯度范数上限 5。先最大化所有设备召回率和特异度中最低的值，再比较设备等权的平均平衡准确率，随后取参数较少、结构编号排序更靠前的方案。
- 每次设计或迁移最多 64 次诊断拟合。健康评分选型独立计数。每个角色仍限制为 10000 窗、200 万个数值，训练批量乘窗长乘隐藏宽度最多 400 万。试验卡的内存检查是张量估算，单次拟合耗时结束后检查。需要严格资源隔离时请在外部限额进程中运行。

### 接入新设备时比较什么

更新固定父版本结构。五项对照只在新增 TRAIN 设备间轮流留一，评估目标和优先级沿用最差指标及设备等权平均。每个候选另用所有可用训练行拟合最终实例，供后续配对验证。训练内同分依次优先 frozen、source_only、finetune、scratch、pooled，此优先顺序是工程约定，持平不能证明获益。线性基线没有可训练编码器，其冻结和全量微调等价。

| 策略 | 初始化、尺度与数据 | 更新成本 |
|---|---|---|
| source_only | 原权重与标准化参数，直接用于波形对照 | 0 步 |
| frozen | 继承权重及标准化，只用新增设备更新分类头 | transfer_steps |
| finetune | 继承权重及标准化，用新增设备更新全网 | transfer_steps |
| scratch | 相同结构随机初始化，用新增设备估计尺度并训练 | transfer_steps |
| pooled | 相同结构随机初始化，原有与新增训练记录合并 | steps |

所有策略共用独立验证窗。原工况上的完整模型与健康偏离不能超过回退容许量。对于新增设备覆盖的工况，额外比较选中分类器与 source_only、scratch 的召回率和误报率，按设备与工况逐组检查，再检查目标合计。任何超限都拒绝更新。目标工况可与旧工况重叠。单独的原始分类器即使能处理波形，正式监测也可能因缺少健康参考而返回 UNKNOWN。对照中的原模型预测不会让监测提前开通。禁止用验证结果改选其他策略。被拒后需使用新一轮独立验证设备。

## 4. 从设备卡到更新、启用与回滚

以下命令使用合成项目，并以 Bash 为例。首次注册需要指定 `--neural-config`，与 `--backend` 互斥。既有非神经网络库只能按原策略更新，切换设计路线请新建库。恢复版本时保留同版本 PyTorch 和原有可选依赖。相同种子重训时，建议固定软件版本、硬件和线程数。浮点运算顺序可能影响权重摘要。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m examples.industrial_phm.make_transfer --out signals
printf '{}\n' > neural.json
phm-design-industrial design --project signals/base --neural-config neural.json --output search.json
phm-design-industrial register --project signals/base --policy signals/policy.json \
  --neural-config neural.json --registry pumps.db --activate-if-passed --output base.json
phm-design-industrial screen --registry pumps.db --run signals/next/run.json \
  --observations signals/next/observations.csv --output screen.json
phm-design-industrial increment --previous signals/base --expanded signals/next --output incoming
phm-design-industrial update --registry pumps.db --incoming incoming --output pending.json
```

先检查 `pending.json` 的 `gate`、`transfer_audit`、`neural.study`。在演示中，初版已通过并显式启用，第二版通过后等待手动启用。下列操作针对这一状态。生产系统应按自身审批要求管理权限，离线数据库没有多用户角色控制。

```bash
version=$(python -c 'import json; print(json.load(open("pending.json"))["version"])')
phm-design-industrial activate --registry pumps.db --version "$version" --output activated.json
phm-design-industrial future --registry pumps.db --expected-active "$version" \
  --run signals/next/run.json --observations signals/next/observations.csv \
  --embargo-seconds 3600 --output replay.json
phm-design-industrial events --report replay.json --truth signals/next/event-truth.json --output events.json
phm-design-industrial rollback --registry pumps.db --expected-active "$version" --output rollback.json
```

Python 接口为 `design_project(project, neural={})`、`ModelRegistry(path).register(project, policy=policy, neural={})` 和 `registry.update(incoming, expected_active=version)`。只有 design 和 register 接受新配置。历史 fit、calibrate、validate 和 replay 命令沿用表格路径。波形模型使用版本库的 screen 和 future 执行推断。

验收拒绝时 register 和 update 返回 3，仍保存证据。输入异常时命令返回 2。版本库保存训练与校准 CSV、验证元数据、选中网络的数值权重、标准化参数和报告。恢复时校验版本、权重、来源与结构摘要，重新计算健康参考和校准，直接加载神经网络。控制组模型只保留结果和摘要。摘要用于发现内容变动，不提供数字签名或访问控制。请以受控方式备份本地 SQLite 文件。

## 5. 怎样解释本次对照

假设是频率差异比单窗幅值更能区分合成泵的两类信号。每窗 32 个采样点，额定工况主频设为 2 或 9 Hz，高负荷设为 3 或 10 Hz。故障幅值既可能上升，也可能下降。新工况幅值和频率都略有偏移。这一生成规则刻意让时序信息可用，现场需重新验证。

- 4 台源设备提供 48 个训练窗。三次初始化均选中宽度 6、卷积核 3 的 CNN，共 50 个参数。线性统计基线的训练留一宏平均平衡准确率为 50%。多个时序结构达到 100%，由较小参数量决定胜者。
- 3 台新增设备各提供 2 个健康窗和 2 个故障窗。新设备训练留一时五项策略均满分，按约定选冻结方案，本轮该模型只更新 26 个分类头参数。整个策略比较仍需 16 次诊断拟合。每个工况另用 20 台独立健康设备共 40 窗校准。
- 更新验收用新旧工况各两台独立设备，每个工况各 12 个故障窗和 12 个健康窗。五种波形策略均全部判对，无法证明迁移优于从零训练或直接沿用。旧工况的诊断和健康评估均未退步。错标压力批次使候选误判并被拒，已启用版本不变。
- 单独的训练侧探索只在留出时改变增益。三次初始化复用相同数据，不增加独立设备数量。原增益时 1 步冻结优于从头训练，但原模型直接使用也达到 100%。10 步且增益减半，冻结为 88.89%，从头训练为 100%。这些结果没有用于改选模型，尚不能推断现场迁移收益。适配步数未包括源预训练成本。
