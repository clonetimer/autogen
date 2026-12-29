# 第五阶段　无标签预训练、工况校正和时频融合

本版面向采样合同一致、具备少量已确认故障标签和更早无标签会话的工业设备。上一阶段的增益压力试验显示，幅值减半时冻结编码器可能落后。这里检验两个假设。第一，提前采集的目标波形可以用于估计通道统计量，减轻稳定的尺度变化。第二，预训练编码器学习波形周期结构可能改善样本稀少时的迁移效果。保留无校正、简单校正、不同训练预算以及时频融合等对照。

所有示例采用合成泵，结果仅适用于本实验。诊断、健康状态、持续告警及设备控制的权限边界沿用[原操作指南](INDUSTRIAL_PHM_CN.md)。系统不发送控制指令。

## 1. 一键运行

在含有 scripts 和 examples 的源码根目录执行。需安装本版 phm-design 和 PyTorch，建议独立 Python 3.12 环境。使用源码包时可在解压后的项目根目录执行 `python -m pip install .`。输出路径必须是新路径。

```bash
python -m scripts.run_industrial_adaptation --out demo
python -m scripts.run_industrial_adaptation --matrix --out study
```

- 打开 `demo/review.html` 查看结构、十种策略、预训练记录、独立验收和错标拒绝。打开 `demo/replay.html` 查看已进入训练的新设备在未来会话中的表现。回滚在数据库副本上执行。
- `study/matrix.json` 是 3 种初始化与 3 种稳定增益的完整结果。每个组合单独建库，保留被拒绝的方案。未通过的版本不会用于继续更新。不同条件复用相同设备与底层信号。
- 可选 `--integrated` 需本地配置 DOR 和 torch_like，分别用于部件假设和额外健康指数。网络训练使用 PyTorch CPU。DOR 和协方差结果不作为分类验收证据。

## 2. 数据合同与无标签会话

沿用[第四阶段模型与设备合同](INDUSTRIAL_TRANSFER_CN.md)。初始 TRAIN 在物理设备间留一，已确认的健康与故障标签用于建立二分类模型。通道顺序、单位、采样率、窗口长度和两类定义在同一版本链上固定。

| 数据 | 本版使用范围 | 示例 |
|---|---|---|
| 源 TRAIN | 结构选型、重训、健康参考 | 4 台额定设备共 48 个标注窗 |
| 新增 TRAIN | 每台需同时覆盖两类，目标工况一致 | 3 台高负荷设备各 4 个标注窗 |
| 无标签会话 | 同一批新增训练设备，每台至少两个窗，所有会话早于该设备首个标注训练窗 | 3 台各 16 窗，合计 48 窗 |
| CALIBRATION | 独立健康设备，仅用于按工况校准健康阈值 | 每工况 20 台各 2 窗 |
| VALIDATION | 每轮使用全新的独立设备，覆盖所有新旧工况 | 每工况 3 台各 12 窗，每类各 18 窗 |
| 后续会话 | 检查持续告警时序，独立于上述验收指标 | 10 窗，故障在第 6 至 8 窗 |

额外目录通过 `--unlabeled` 指定。目录内放置 `unlabeled.json` 和 `unlabeled/<record_id>.csv`。CSV 必须符合既有时钟、字段、窗长和数值合同。完整可用样本见 `demo/fleet/next-unlabeled`。下面只展示单条记录的格式，省略的摘要必须替换为实际 64 位小写十六进制 SHA-256。

```json
{
  "schema": "phm.autogen.unlabeled.v1",
  "equipment_id": "synthetic_transfer_pump",
  "records": [{
    "record_id": "s_adapt_05_2937600_00",
    "physical_id": "adapt_05",
    "environment_id": "high_load",
    "session_id": "s_adapt_05_2937600",
    "start_utc": "2026-02-04T00:00:00Z",
    "end_utc": "2026-02-04T00:00:01Z",
    "source_sha256": "..."
  }]
}
```

无标签清单禁止 label、role 等附加字段。新增设备必须各有独立的无标签会话，时间区间不得重叠。程序检查记录、会话、文件、带时钟的数值摘要，并比较不含时间的完整波形摘要，阻止将原波形平移到新时间后混入其他角色。重复的完整数值序列也可能来自恒值测点，遇到拒绝需核对实际采集源。既有第四阶段版本没有保存历史验证窗的纯值摘要，报告 `transfer_audit.legacy_versions_without_wave_hashes` 给出这类历史版本数量。仍需核实设备身份和采集过程，精确摘要不能发现所有相似或重采样的副本。

**只有无标签数据时**，可以用 screen 做初筛，或调用下述独立预训练函数进行离线研究。完整版本更新仍需少量可靠标注、健康参考、独立校准和验证。无标签窗不会被标为健康，也不会改变已启用的健康基线。

## 3. 网络与训练设计

### 可组合的时频特征

在初始注册或 design 的神经配置中加入 `"spectral_fusion": true`。也可在未开启该选项的既有神经版本上使用无标签更新，不会更换父模型结构。未启用时保留第四阶段搜索空间。

输入为 [B,T,C]，依次表示窗口数、时间点和通道数。原始观测用训练尺度标准化后转为 CPU float32。时域分支沿用 CNN、TCN 或 GRU；频域分支去除直流，计算沿时间轴的实数 FFT，将功率划分为最多四个连续频带，每通道归一化为能量占比。偶数长度的奈奎斯特频点只计一次。常量通道的占比为零。拼接两支特征后经线性分类头输出两类 logits。频带占比丢失了相位和绝对幅值，保留时域分支有助于比较这种信息压缩的影响。

频域分支来自同一信号。额外头部参数为 2 × C × min(4, floor(T/2))，频域变换的计算量随 B × C × T × log(T) 增长。示例中附加 8 个参数。先轮询各基础族，再评估可行的融合结构，受参数、候选和按设备留一的拟合预算约束。以最弱设备指标、宏平均平衡准确率、参数量依次决胜。

### 两种无标签学习方式

1. **通道校正**。先计算各设备每通道的均值与方差，再对设备等权汇总，包含设备均值之间的方差。用目标中心和尺度替换目标工况的标准化参数，保留网络权重。等效增益为源尺度除以目标尺度。其值同时受工况、载荷和样本组成影响，不能作为传感器标定值。双向尺度变化超过 4 倍、尺度塌陷或设备数据不足时终止本轮更新。
2. **遮挡自监督预训练**。在原标准化或校正后标准化两种输入上分别预训练。对每窗随机遮挡连续 floor(T/4) 点，所有通道使用相同遮挡位置。编码器接临时投影头，从遮挡后的输入预测完整窗的归一化自相关。令 z 为每窗每通道去均值波形，用 Σz[t]z[t+k] / Σz[t]² 作为目标。使用不大于 T/2 的滞后 1、2、4。常量窗的该通道不参与损失。仅对编码器和投影头优化均方误差，随后丢弃投影头，冻结编码器，用新设备标注窗训练分类头。预训练损失变化只描述训练过程。

独立预训练入口为 `phm_design.industrial.self_supervised.pretrain_encoder(parent, x, seed=..., steps=..., learning_rate=..., trial=...)`。parent 是通过 neural_fit 校验的兼容数值模型，x 是已核验的无标签三维列表。返回中间模型和训练记录。中间模型的旧分类头未针对变化后的编码器重新拟合，不应直接启用。

### 自动选型与停止条件

每次适配一个目标工况。目标设备逐台留一，同时排除该设备的全部标注和无标签会话。每折重新估计标准化和优化网络。加权交叉熵、学习率、覆盖度和独立验收规则沿用第四阶段。自监督学习率取 0.003 与配置学习率的较小者。下表按同分优先顺序排列，U 为 transfer_steps，S 为 steps，本例分别是 10 和 32。

| 策略 | 学习内容 | 每次新增优化步数 |
|---|---|---:|
| source_only | 原参数和原尺度 | 0 |
| aligned | 只校正通道统计量 | 0 |
| frozen | 只训练分类头 | U |
| aligned_frozen | 校正后只训练分类头 | U |
| finetune | 全网微调 | U |
| scratch | 目标标签从头训练 | U |
| scratch_long | 目标标签从头训练，匹配总优化步数 | 2U |
| pooled | 合并新旧标签重训 | S |
| ssl_frozen | 原尺度预训练和分类头训练 | U + U |
| aligned_ssl | 校正、预训练和分类头训练 | U + U |

比较留出设备中召回率与特异度的最低值，其次比较设备等权的宏平均平衡准确率。同分按表中顺序选用。单台新增设备无法做设备间留一，预设仅校正，报告标记无排名。该工况仍须有足够训练健康参考和独立验证。十路适配要求可学习编码器、T 至少 4、U 至多 500，每批 1 至 4 台新训练设备。每个分割需 1 次校正估计、2 次自监督预训练和 8 次监督训练。3 台设备含最终拟合合计 44 次，受 64 次上限约束。匹配优化步数不能保证运行耗时或计算量相等。内存按张量估算，耗时在每次训练结束后检查。

独立验证比较候选与现役版本的诊断和单窗健康评估，并额外按组及目标总体检查候选与原权重、目标从头训练、仅校正三种分类器的退化。任何一项超限均拒绝，不能在验证集上更换胜者。示例策略要求每工况至少两台独立设备、故障召回率至少 80%、健康误报率不超过 20%、允许退化为零。实际项目需在查看验证结果前制定验收标准。

工况路由只替换目标工况的诊断器。未适配的其他工况继续使用原诊断器，健康参考和阈值按现有流程重新评估。版本一旦按工况分开，后续每批也只接收一个目标工况。缺少健康参考时，正式监测仍返回 UNKNOWN。

## 4. 通过命令行接入

以下命令从新的合成项目开始，使用 Bash。重训可能受硬件、软件和线程数影响。需要在实际项目中复用现有神经版本时，从增量接入开始。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m examples.industrial_phm.make_adaptation --out signals --gain 0.5
printf '{"spectral_fusion":true}\n' > neural.json
phm-design-industrial design --project signals/base --neural-config neural.json --output search.json
phm-design-industrial register --project signals/base --policy signals/policy.json \
  --neural-config neural.json --registry pumps.db --activate-if-passed --output base.json
phm-design-industrial screen --registry pumps.db --run signals/next/run.json \
  --observations signals/next/observations.csv --output screen.json
phm-design-industrial increment --previous signals/base --expanded signals/next --output incoming
phm-design-industrial update --registry pumps.db --incoming incoming \
  --unlabeled signals/next-unlabeled --output pending.json
```

检查 `pending.json`。重点查看 `neural.study.candidates` 的每折设备集合、`neural.study.pretraining`、`neural.model.routing`、`transfer_audit` 和 `gate`。本轮胜者的优化开销在 `neural.model.update`。模型原有 steps 与 trainable_parameters 可能来自上次监督拟合。下列步骤用于通过审核的演示版本，最后回滚到初版。

```bash
version=$(python -c 'import json; print(json.load(open("pending.json"))["version"])')
phm-design-industrial activate --registry pumps.db --version "$version" --output activated.json
phm-design-industrial future --registry pumps.db --expected-active "$version" \
  --run signals/next/run.json --observations signals/next/observations.csv \
  --embargo-seconds 3600 --output replay.json
phm-design-industrial events --report replay.json --truth signals/next/event-truth.json --output events.json
phm-design-industrial rollback --registry pumps.db --expected-active "$version" --output rollback.json
```

Python 调用为 `registry.update(incoming, unlabeled=directory, expected_active=version)`。不提供无标签目录时使用原有五路监督更新。在既有非神经版本中使用无标签适配会显式报错。返回码 3 表示候选未通过验收，2 表示输入或执行错误。恢复和回滚复用已保存的数值权重与工况映射。版本库存储无标签会话元数据和摘要，不保存其原始波形。为便于复核请另外受控保留原始采集。

## 5. 实验结果与限制

三种初始化均选中 50 参数 CNN。宽度 6、核长 3 的时频融合 CNN 为 58 参数，在本次源设备上与原 CNN 的留一结果持平。总计 9 组条件中 7 组沿用原权重，另 2 组仅校正通道。后两组均为种子 2027。高负荷增益为 0.5 时，直接沿用的故障召回率为 9/18，校正后为 18/18。增益为 2 时，直接沿用出现 3/18 健康误报，校正后为 0/18。目标标签从头训练同样全部判对，不能将效果归因于自监督预训练。所有错标批次均被拒绝。

本实验在目标工况的无标签、标注、校准和验证期间采用相同增益。第四阶段压力测试只改变推断时的增益，验证的是另一种失效情形。新结果不能证明已解决投运后突然漂移、故障比例变化、未知转速或跨厂泛化。当前没有现场性能或闭环控制资格。
