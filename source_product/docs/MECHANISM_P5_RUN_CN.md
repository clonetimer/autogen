# P5 复现实验与读数

P5 面向合成换热台的周期末差温偏差识别。先读[预定协议](MECHANISM_P5_PROTOCOL_CN.md)。当前实现沿用 P4 分类器及其九个纯数据候选，使用新的设备生成器、组合搜索与健康参考。原始 P4 协议、模型源码及数据生成器保持不变。若要核对现场数据，请单独使用[现场预检](MECHANISM_FIELD_INTAKE_CN.md)。

## 1. 先冻结训练结果

在仓库的 `source_product` 目录运行。建议 Python 3.12、NumPy 2.3.5、scikit-learn 1.8.0、CPU PyTorch 2.10.0。使用全新输出目录，避免复用旧结果。PowerShell 用户将首行替换为 `$env:PYTHONPATH="src"`。

```bash
export PYTHONPATH=src
python -m scripts.run_mechanism_shift freeze --out p5-train
```

记录最后一行的 64 位清单摘要并单独保管。在读取独立验证前固定代码、划分、排名和权重。若只需要检查训练结果，到下一条命令为止。把命令中的 `TRAIN_SHA256` 换成已保管的摘要。

```bash
python -m scripts.run_mechanism_shift check --frozen p5-train --expected-sha256 TRAIN_SHA256
```

检查会从合成训练波形重新生成共同机理证据、健康参考与标准化统计，核验训练标签与折内排名，逐一重建六组共 18 个模型，并严格加载权重。不执行优化。不能只依赖同一文件夹内的清单验证来源，请仅重放可信实验。独立复训会记录新的耗时，清单摘要因此会变化。软件版本、浮点计算环境发生变化时，若重算的变换和冻结记录不同，程序会拒绝加载。

## 2. 进行独立评估

```bash
python -m scripts.run_mechanism_shift evaluate --frozen p5-train --expected-sha256 TRAIN_SHA256 --out p5-validation
```

只有检查通过后才生成六台独立验证设备。验证程序会再次核对跨设备和跨集合的完整波形重复情况，保留失败记录所在目录，不会覆盖既有文件。CI 只执行训练和完整性核对。独立评估结果用于报告，不能作为下一轮调参后的独立证据。

## 3. 如何逐项复核

| 位置 | 读取方式 |
|---|---|
| `study.json → folds` | 按被留出的训练设备索引。每折的 `reference.devices` 仅含另五台设备的健康周期，`cycle_index` 从 0 开始。每折共 80 个健康周期，全部训练设备共 96 个 |
| `reference` | `reference_interval_95_k` 是健康周期均值的经验区间。`median_ci_95_k` 是按设备重采样得到的中位数区间。阈值组 H 使用前者的上界 |
| `trials` 与 `selection` | 纯数据 B、未校准 D、校准 E 各有 9 个候选，每个候选含 6 折 × 3 种子的预测、参数量与优化时间 |
| `final` 与 `refits` | `raw` 和 `calibrated` 分开记录变换。A、B、C、D 用前者，M、E 用后者。M 与 D 始终使用相同结构，若 M 和 E 恰好相同，不能据此宣称重选结构产生额外收益 |
| `validation.json → predictions` | 每个神经组 18 条设备与种子记录。H 每台一条。每条包含 32 个周期的预测、标签和混淆计数。相同周期的多种子判断具有相关性 |
| `scores`、`strata` 与 `false_alarms` | 总体指标、三种情形下的分项指标，以及每个健康周期触发次数。设备是独立分组单位。少量合成设备不能代表现场分布 |
| `comparisons` 与 `supported` | 先看 E 减 B、E 减 D 是否均通过，再看 M 减 D、E 减 M 与 E 减 H。单项改善不能替代主判据 |

组合名由时间编码和测点编码两部分组成。`all` 包含慢动态 SSM、短窗 TCN、多尺度分支，`fast` 保留短窗与多尺度，`local` 只保留短窗。`both` 包含拓扑和共享分支，`graph` 只保留拓扑，`shared` 只保留共享。其余三支为控制、物理计算和残差学习。

## 4. 何时不适用

该任务需要独立差温读数、可靠的开泵状态、完整同步周期，以及确知无正偏的早期运行点。若偏差在启动前已经存在，扣除本周期零点会削弱甚至掩盖异常。若只有派生温差或没有独立标签，请保留为待核实数据，不要将其用于健康参考或性能验证。
