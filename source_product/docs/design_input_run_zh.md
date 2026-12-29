# 从输入合同到可审核的模型

本页配合 [输入与采集指南](design_input_guide_zh.md) 使用。适用于第六阶段开发版，协议 `phm.autogen.design-input.v1`。范围为本地离线试验。所有示例均为合成数据，数值、采样频率和验收条件都需按实际项目重定。

## 一、从哪里开始

1. 采集人员打开 `autogen-input-form.html`，从空白任务或相近示例起步。填写哪些量在何时可用、标签依据、设备和划分方式，下载 ZIP 并解压。保留 `contract.json` 和所需 CSV。表单不会上传或持久保存输入，关闭前先下载。
2. 仅核对需求时用 `validate`。报告的 `requirements` 直接给出应采集的 CSV 列、波形行数、设备与标签覆盖条件。先订正合同，再按表头准备数据。表单的波形模板需复制为每条记录对应的文件。
3. 用 `samples` 检查训练索引、信号和声明使用的早期无标签会话。核对 `train_support` 与 `capability_limits`。若只是采集人员，至此即可交给算法团队。
4. 用 `check` 检查建模可行性。用 `design` 实际比较并拟合。具备独立校准与验证数据后，再由数据负责人运行 `register` 或 `update`。

输入包中的 `check-input.pyz` 可在 Python 3.11 或 3.12 下运行前两项检查，无需安装数值计算包。以下命令在解压后的输入包根目录执行。

```sh
python check-input.pyz validate --bundle bundles/pump --output collection.json
python check-input.pyz samples --bundle bundles/pump --output samples.json
python check-input.pyz samples --bundle bundles/life --output life.json
```

`fields.csv` 给出每个字段的类型和局部限制，`design-input.schema.json` 使用 JSON Schema Draft 2020-12。还需运行 Python 校验器以检查跨字段关系、受保护列、重复键和实际样本。合同采用 UTF-8 JSON，不能含注释。命令的 `--output` 需指向尚不存在的文件。省略时写入终端。

## 二、运行完整开发版

使用独立的 Python 3.11 或 3.12 环境。交付包中有预览版 wheel 和源码包。wheel 不含数值计算依赖的安装包，安装时需可取得 `torch==2.10.0`、`numpy==2.3.5` 和 `scikit-learn==1.8.0` 及其依赖。本阶段示例无需 DOR 或 torch_like。下列命令从开发包根目录运行。若直接使用仓库源码，在 `source_product` 中执行 `python -m pip install -e .`，跳过第一行。

```sh
python -m pip install dist/phm_design-0.8.0+industrial.6-py3-none-any.whl
python -m scripts.run_design_input --out demo
python -m phm_design.design_input check --bundle demo/bundles/pump --output pump-check.json
python -m phm_design.design_input design --bundle demo/bundles/quality --output quality-design.json
```

`run_design_input` 在全新目录生成六套输入、字段字典、离线表单、逐项报告和独立的合成示例库。脚本仅为复现实验，在该示例库内显式执行初始激活、更新审核、切换和回滚。它会将示例增量合同中的全零占位符换为本次实际父版本。结果见 `demo/reports/summary.json`，最终活动版本回到初始版本。用 `--kit-only` 仅生成样本、表单、字段字典和 Schema。单独生成时可用以下命令。

```sh
python -m examples.design_input.make_bundles --out my-examples
python -m scripts.render_design_input_form --examples my-examples --output form.html
python -m phm_design.design_input schema --output schema.json
```

### 预检和实际选型

| 入口 | 读取范围 | 意义 |
|---|---|---|
| `validate` | 合同 | `VALID` 说明描述成立。检查 `capability_limits` 和 `requirements` |
| `samples` | 合同、训练样本、声明的无标签会话 | `SAMPLES_VALID` 说明源样本通过格式与局部关系检查。不会核对版本或训练 |
| `check` | 同上。更新可指定注册库核对父版本 | `READY` 或 `READY_FOR_UPDATE_REVIEW` 表示可进入相应步骤。仍需实际运行并审核 |
| `design` | 初始合同和 TRAIN | `DESIGNED` 为训练内部选型，结果不包含独立验证结论 |
| `register`、`update` | 另需校准、独立验证和本地版本库，增量校准按覆盖情况补充 | `PENDING` 通过验收待审核，`REJECTED` 保持原版本，`ACTIVE` 仅表示本地活动版本 |

- `issues` 含字段路径、错误码和提示。缺样本或来源未确认返回 `NEEDS_DATA`，无有效父版本返回 `NEEDS_PARENT`，语义不匹配返回 `INCOMPATIBLE`，超预算返回 `INFEASIBLE`，尚无实现返回 `UNSUPPORTED`。命令退出码 0 为该步骤成功，2 为输入或兼容问题，3 为独立验收拒绝，4 为条件不足、能力或预算限制。
- `plan.candidates` 给出候选。波形结构记录输入形状、归一化、编码器、池化、融合维数、读出头、参数量和张量开销。`plan.excluded` 给出因内存或激活规模被排除的结构。窗口长度、核尺寸、参数和候选数会先限定搜索集合。CPU 内存估算不等于进程峰值，拟合时间为单次拟合后检查。
- 波形二分类省略 `search` 时，依次考虑统计线性基线、CNN、TCN、GRU，受试验数限制。默认宽度 6、10，核长 3、5，至多 4096 个参数，32 步训练，迁移 10 步。仅显式启用 `spectral_fusion` 时考虑时频拼接。只给 1 次试验且不指定编码器时只试线性基线。每个设备独立留出，优先最大化最弱设备上召回率、特异度两者的较低值。
- 表格比较岭模型、折内标准化后岭模型、浅层树，设备在训练和评分中等权。分类优先提高最低设备宏 F1，按每折实际或预测中出现的类别求均值。回归优先降低最高设备 MAE。健康态异常检测每个工况只拟合预设孤立森林，健康偏离使用 `peak_z`，不对无故障样本的模型做召回排名。
- `planned_fit_calls` 为诊断或迁移步骤拟合次数，独立健康评分选型次数见 `health_selection_fit_calls`。候选数与拟合次数分别受约束。首轮按设备留一时，拟合次数为候选数乘设备数再加一次胜者重拟合，诊断上限 64。更新时沿用结构，对比 5 种有标签策略，或 10 种包含无标签适配的策略。只有 1 台新增设备时使用预设策略，不给出跨新设备排名。
- `design` 的 CLI 输出是可查阅的研究报告。Python 调用 `model, report = design_bundle(path)` 可取得内存模型。表格模型接受按通道顺序排列的二维数值行，普通波形分类接受三维窗口批，两者用 `model.predict(...)`。带健康监测的时序任务返回工业 `Monitor`。失败时模型为 `None`。模型入口位于 `phm_design.design_input`。

## 三、登记与新增设备

实际数据使用独立目录和全新的注册库。以下以 `initial`、`increment` 为输入目录，示例命令不要求共享演示数据库。只对启用健康监测的物理分组时序二分类开放。默认只提出候选，不切换本地版本。

```sh
python -m phm_design.design_input register --bundle initial --registry fleet.sqlite --output first.json
```

审核 `first.json` 的 `review.gate`、`review.candidate` 和 `status`。仅在状态为 `PENDING` 且确认采用时，使用报告顶层 `version` 的实际值替换下方 `FIRST_HASH`，激活本地版本。增量合同复制初始合同，只修改 `lifecycle`，将 `parent_version` 设为相同摘要。

```sh
python -m phm_design.industrial activate --registry fleet.sqlite --version FIRST_HASH --output first-active.json
python -m phm_design.design_input check --bundle increment --registry fleet.sqlite --output preflight.json
python -m phm_design.design_input update --bundle increment --registry fleet.sqlite --output second.json
```

核对 `review.neural.study.selected_strategy`、`review.transfer_audit`、`review.gate.reasons` 和新旧工况的独立验证。若胜者为 `source_only`，原诊断权重保留，健康参考与校准仍可能变化。通过后按相同流程显式激活。若需回滚，以当前活动版本摘要替换 `SECOND_HASH`。

```sh
python -m phm_design.industrial rollback --registry fleet.sqlite --expected-active SECOND_HASH --output rollback.json
```

`--activate-if-passed` 是登记和更新的显式可选项。未通过验收时始终禁止切换。设备、合同、训练批和计划均有摘要绑定，摘要验证一致性，设备身份和标注真实性仍需现场核实。新合同库不与旧版无合同注册库混用。版本库包含历史数据，按项目权限隔离。采集、选型和独立验收应分权，给选型人员提供源数据副本，避免人为查看验证数据后反复调参。

## 四、如何扩展到其他场景

同样的数据形态、任务和划分协议可更换设备族、通道名称、单位及目标，不按设备名称编写分支。新增任务或数据布局须同步补充以下内容。

1. 在 `catalog.py` 声明字段、条件、目标和允许指标，在 `requirements.py` 声明采集规则。
2. 在 `samples.py` 提供按角色读取和完整性检查，明确时间边界、输入可得性、删失与缺失规则。
3. 在 `planner.py` 声明支持范围、输入输出尺寸、可行组件、预算和拒绝条件。实际训练与预检共用候选生成逻辑。
4. 实现折内训练、无泄漏对照、评价和必要的版本迁移。补上合成成功、拒绝、边界、旧版本兼容和复现实验。未接入训练与验收前保留明确的能力限制。
