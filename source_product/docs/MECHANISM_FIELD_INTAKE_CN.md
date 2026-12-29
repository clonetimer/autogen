# P5 换热设备训练数据预检

这个入口只核对外部 TRAIN 记录。用于判断周期末能否识别**独立差温仪在开泵一段时间后出现的正偏**。预检成功仅说明记录满足结构要求。设备身份、独立传感器来源、标签可信度和实际工况仍需核对原始台账、点表及检验记录。请保管好原始证据，仅在导出表中引用去标识化编号。

现有 [V10 换热样例](MECHANISM_CN.md) 使用合成波形，且差温由两路温度直接计算，不具备此次训练所需的独立读数与标签。只有无标签波形或工单尚待复核时，先按[现场接入指南](SEMANTICS_FIELD_CN.md)梳理资料。

## 1. 只导出已划入 TRAIN 的设备

先在台账中按物理设备隔离训练、验证、最终测试三部分。确认同一设备换班、重命名、换测点后仍使用原物理身份。验证和最终测试记录留在分开的存储位置，不要传给本入口。预检只能核对声明和本批文件内部的一致性，无法识别错误划分后重新贴上 TRAIN 标签的数据。

从 `source_product` 运行以下命令，在新目录生成空白清单和两份 CSV 表头。不覆盖已有目录。

```bash
python -m scripts.check_mechanism_field --template field-train
```

每台至少提供 8 个独立确认的健康周期和 1 个正偏周期，至少两台。每周期 16 个整秒同步点，采样率 1 Hz。泵连续开启 10 至 13 个点，只有一段。正偏须在前 5 至 7 个开泵点之后出现，并持续到关泵。若开泵前或刚启动时已存在偏差，校准可能将故障当成零点扣除，此时应另设任务。

## 2. 按表头填写

两个表都用 UTF-8、逗号分隔，不增删列。时间统一为 UTC 整秒，采用 `YYYY-MM-DDTHH:MM:SSZ` 格式。编号使用英文字母或数字开头，可含句点、下划线和连字符，最长 96 个字符，引用需逐字一致。以下字段出现在两个表中。

| 字段 | 约定 |
|---|---|
| `role` | 仅限 `TRAIN`，逐行核对 |
| `physical_id`、`group_id` | 设备及其划分组，和清单一一对应。换名或复制设备不能形成新组 |
| `cycle_id` | 同一设备内唯一，忽略大小写查重。两表按设备与周期联合匹配 |

### cycles.csv

每个周期填写一行。不同设备可同时采集，同一设备的 16 个点不得与其他周期重叠。

| 字段 | 约定 |
|---|---|
| `start_utc`、`decision_utc` | 首个采样时刻及当时允许作判断的时刻。判断时已取得所有输入 |
| `label`、`onset_utc` | `0` 为独立复核的健康周期，起偏时间留空。`1` 为正偏，填写独立证据确认的首个偏差点时间，例如第 6 个开泵点表示此前有 5 个正常开泵点 |
| `label_method`、`reference_id` | 独立参照仪器 `independent_reference` 或计量复核 `metrology_review`，每个周期引用唯一检验明细编号。不得直接以模型输出、测点差值阈值或没有报修记录生成真值 |
| `confirmed_utc` | 复核结论的确认时间，不早于判断时刻且不晚于资料截止时刻。不得用确认时间或起偏时间作输入 |

### signals.csv

每秒一行，五个观测值必须同刻对齐。不得用零填补缺失，禁止显式 NaN、无穷、重复采样及额外标签列。表内顺序可以改变，检查后按设备和时间排序。

| 字段 | 约定 |
|---|---|
| `timestamp_utc`、`available_utc` | 同步采样时刻与该行最晚一个输入实际可用的时刻。可用时刻在采样与判断之间 |
| `T_in`、`T_out`、`delta` | 进水温度、出水温度、独立差温读数。差温方向为进水减出水。独立读数必须来自另一台仪器 |
| `backup`、`run` | 入口测点原样转发，数值与 `T_in` 相同。泵指令只允许 0 或 1 |

跨设备、跨周期检查完整五通道波形是否重复。按模型的 float32 表示查重，统一正负零。每台设备在健康开泵点如果全部满足 `abs(delta - (T_in - T_out)) <= 0.00001 K`，预检会提示先排查数值派生。这个筛查不能验证传感器确实独立，需另行确认仪表接线和数据链路。

### manifest.json

保留模板所列版本、角色、采样率及单位。按台账填写 `devices`，每台包含 `physical_id`、`group_id` 和独立差温仪的 `delta_sensor_id`。三个字段各自忽略大小写查重。核对后将 `delta_kind` 设为 `independent_sensor`。分别登记观测导出批次 `observation_source` 与独立复核资料批次 `label_source`，两者必须不同。`as_of_utc` 为训练资料截止时刻。

每份 CSV 最大 32 MiB，清单最大 1 MiB，请使用普通文件。将最终导出的两份 CSV 的 SHA-256 小写十六进制值按文件名填入 `sha256`。下列命令按实际字节打印摘要，在编辑软件中重新保存或改变换行符后需重新核对。

```bash
python -c "from pathlib import Path; from hashlib import sha256; print({p.name:sha256(p.read_bytes()).hexdigest() for p in Path('field-train').glob('*.csv')})"
python -m scripts.check_mechanism_field field-train
```

通过时会打印清单摘要 `manifest_sha256`、设备数、周期数、健康周期数及未执行训练的状态。未通过时返回非零退出码。将清单摘要与纸面或独立保存的导出记录关联，复查时用 `--expected-sha256` 传入该摘要。摘要只能核对内容一致性。

## 3. 交给健康参考拟合

有独立保管的摘要后，可以在安装了研究依赖的环境中按以下接口读取。CLI 本身不训练模型。

```python
from scripts.check_mechanism_field import load_train
from phm_design.mechanism_calibration import fit_reference

def reference_for_fold(folder, approved_digest, held_device):
    groups = load_train(folder, expected_sha256=approved_digest)
    groups.pop(held_device)
    return fit_reference(groups)
```

`load_train` 返回物理设备编号到 `(x, y)` 的映射。每台设备的 `x` 是 `float32[B,16,5]`，列序为 `T_in,T_out,delta,backup,run`，`y` 是独立的 `int64[B]`。同一台设备的下标按周期开始时间从早到晚排列。健康参考只用训练折的健康周期。若要在 TRAIN 内逐台留一，排除该台后仍须有至少两台，即一开始至少准备三台。外部数据不自动替换合成实验，也不会解除独立验证与最终测试的封存。
