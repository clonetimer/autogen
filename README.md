> **Current software release: `phm-design 0.8.0 Stable Core`.** The supported **core framework** covers frozen package/runtime and command-line interfaces, original `0.7.0` limited offline simulation capability, verified R93 data contracts and **SOURCE-only diagnostic design proposal**, Windows/Linux clean-wheel usage, and regression-tested research APIs. **Actual `torch_like` native fit/save/reload and full AAS host integration are OPTIONAL EXPERIMENTAL integrations, not 0.8.0 Stable guarantees.** No independent real industrial equipment quality/flight-safety qualification. See [0.8.0 Stable release contract](source_product/docs/STABLE_080_RELEASE.md).

# PHM AutoDesign — `phm-design` 0.8.0 Stable Core

> Repository `clonetimer/autogen` hosts the PHM AutoDesign (`phm-design`) source tree and release-delivery records.
>
> **Research-only / NOT for flight safety.** This is a research-grade multi-family compositional network design toolkit for Prognostics and Health Management (PHM). It must **not** be used for real spacecraft flight-safety decisions or online real-time closed-loop control. See [Safety & Scope](#safety--scope).

PHM AutoDesign designs and qualifies multi-family compositional diagnostic networks, targeting the spacecraft (SAT / Basilisk simulation) domain. The prior **`0.7.0 Stable`** release has limited qualification for 15 specified SAT/Basilisk simulation-domain offline diagnostic cases under `RELEASE_DECISION_R60.md`; `0.6.0` is retained as a rollback artifact.

## 工业设备离线诊断与健康管理（开发分支）

从带校验值的 CSV 建立按工况隔离的健康参考，对带故障标签的数据执行分组候选比较，并将模型输出、持续告警和部件假设分开记录。支持可选的 DOR 定位复核和 `torch_like` 健康指数。提供合成泵、双工况空压机与 DOR 液压泵派生数据回放。该路径限离线研究，未纳入已发布的 Stable 支持范围。

[中文操作指南与数据合同](source_product/docs/INDUSTRIAL_PHM_CN.md) · [合成示例生成器](source_product/examples/industrial_phm/make_example.py)

[机理驱动的组件选型与分类组网](source_product/docs/MECHANISM_SELECTION_CN.md)将训练段观测与机理关系一起用于选型。运行合成给料机示例可复核四台训练设备的共同候选、网络连线、参数更新和重载一致性。

[P4 合成换热台对照实验](source_product/docs/MECHANISM_P4_PROTOCOL_CN.md)覆盖八类组件，支持物理预测串联残差学习及多分支融合。在四台训练设备内比较纯数据搜索和机理删减方案，冻结后单独评估三台留出设备。实验仅研究周期末差温测量偏差识别。

[P5 健康残差校准与组合搜索](source_product/docs/MECHANISM_P5_RUN_CN.md)在新的零点偏移、噪声和负荷变化条件下，比较纯数据、机理组网、同结构校准和健康参考上限规则。研究与[现场训练数据预检](source_product/docs/MECHANISM_FIELD_INTAKE_CN.md)分开运行。开泵时已经存在的故障不属于此次任务。

第十阶段提供[工业设备机理知识协议与信息关系图](source_product/docs/MECHANISM_CN.md)。从设备与通道字典、拓扑、公式和分段波形构图，保留证据范围。按同刻重建目标遮挡近重复与派生信息，在剩余通道中重选输入。可先运行[换热回路示例](source_product/examples/mechanism/card.json)。

第九阶段支持[无标签波形的信息结构发现与自监督任务自动设计](source_product/docs/DISCOVERY_CN.md)。从同步 CSV 识别重复、时滞、通道关联与周期候选，在训练段设计预测、遮挡重建、跨通道估计和读数变化任务，分段验证并输出可回放的模型与离线看板。

第八阶段用[现场信息描述与无标签波形复核](source_product/docs/SEMANTICS_RUN_CN.md)连接原始数据、任务需求与组件能力。支持先检查波形和工况、生成离线人工复核清单，再按已确认的证据决定是否具备监督建模条件。[现场接入指南](source_product/docs/SEMANTICS_FIELD_CN.md)列出点表、工单、点检和化验的交付约定。

第七阶段将[观测、任务、神经组件、学习策略](source_product/docs/COMPOSITION_PROTOCOL_CN.md)拆成独立描述，自动组合带类型的计算图。支持定长时序和数值表格的分类、回归，按物理设备留一选型、冻结或按节点迁移，独立评估父子模型。参见[复现实验与命令](source_product/docs/COMPOSITION_RUN_CN.md)。

第六阶段提供[模型设计输入规范](source_product/docs/design_input_guide_zh.md)和[可执行示例](source_product/docs/design_input_run_zh.md)。通过一份任务合同、训练索引和按需提供的同步波形，预检数据是否可用，推导组件尺寸、候选与预算。支持表格分类、表格回归、时序二分类和健康态异常检测。

第五阶段支持[自监督预训练、通道校正与时频融合搜索](source_product/docs/INDUSTRIAL_ADAPTATION_CN.md)。在新设备提供少量标注和更早的无标签会话时，十种方案按设备留一比较。每个工况单独更新，保留旧工况模型与独立验收。运行 `python -m scripts.run_industrial_adaptation --out adaptation-demo` 可在 `source_product` 目录复现合成试验。

第四阶段增加[自动结构搜索和跨设备迁移学习](source_product/docs/INDUSTRIAL_TRANSFER_CN.md)。对原始多通道波形按物理设备留一，比较线性统计基线、一维 CNN、TCN 和 GRU。接入新设备时比较五种策略，保留独立对照、旧工况退化检查和权重回滚。运行 `python -m scripts.run_industrial_transfer --out transfer-demo` 可在 `source_product` 目录复现实验。

第三阶段支持[诊断与健康评估自动设计、新设备接入和版本更新](source_product/docs/INDUSTRIAL_AUTODESIGN_CN.md)。程序用训练设备做模型比较，用独立健康记录校准，在同一批新验证设备上对照新旧模型。支持先评审再启用、自动验收后切换和回滚。

第二阶段增加[按设备或会话校准阈值与事件复核](source_product/docs/INDUSTRIAL_CALIBRATION_CN.md)。默认告警策略保持不变。可选校准会单列未作答工况、提前告警和故障窗口覆盖情况。

## Package

| | |
|---|---|
| **Name** | `phm-design` |
| **Version** | `0.8.0` |
| **Python** | `>=3.11,<3.14` (tested on CPython 3.11 / 3.12) |
| **Core deps** | `torch==2.10.0`, `numpy==2.3.5`, `scikit-learn==1.8.0` |
| **Optional** | `dev` (pytest), `simulation` (Basilisk `bsk`, `colorama`, `sgp4`), `automl` (optuna) |

## CLI entry points

`phm-design`, `phm-design-platform`, `phm-design-limited`, `phm-design-algorithm-dag`, `phm-design-expert-dag`, `phm-design-open`, `phm-design-readiness`.

## Install (from source)

```bash
cd source_product
python -m pip install --no-build-isolation --no-deps .
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/phm_design
```

The published **0.8.0 Stable Core** wheel, source archive and matching checksums are available in the [official v0.8.0 Release](https://github.com/clonetimer/autogen/releases/tag/v0.8.0). The tag pins commit `5248049275167bbcf396fac775bcb71a60c3e76e`. See the [post-release maintenance and research-PR policy](source_product/docs/STABLE_080_POSTRELEASE_MAINTENANCE.md). The historical **0.7.0** qualified wheel/sdist remain in `artifacts/` and [README_RELEASE_R60.md](README_RELEASE_R60.md); these are not 0.8.0 binaries.

## Safety & Scope

- **Do not use for real flight-safety decisions or online closed-loop control.** Support is limited to offline discrimination over whole-trajectory data within supported simulation distributions.
- The retained `0.7.0` is a **limited simulation-domain Stable** release, not certification for real flight-safety decisions, online diagnosis, or arbitrary datasets. A newly trained `design` model is `DEVELOPMENT_ONLY` and does **not** automatically inherit the bundled 15-cell diagnostic qualification.
- Do not re-label past failed evaluation worlds as new blind tests, and do not expand Stable support scope without fresh independent training / calibration / sealing evidence.

## Repository layout

```
artifacts/      Released wheel & sdist (0.7.0 + 0.6.0 rollback)
source_product/ Core Python package (src/, tests/, scripts/, configs/, pyproject.toml)
evidence/       Validation evidence (small)
rc_evidence/    RC evidence
fixtures/       Test fixtures
testbed/        Test bed
*.json *.md     Release audit, qualification certificate, SHA256 manifests,
*.sh  *.py      build / verify scripts, and release-decision records
README_RELEASE_R60.md   Install / recovery / scope guide for the 0.7.0 Stable release
```

## Excluded from version control

`qualification/` (≈141 MB / 9700+ generated qualification-world artifacts), `__pycache__/`, `failed_attempts/`, and `*.log` build/run logs are excluded via `.gitignore`. The full 900-world qualification evidence package can be regenerated from the release/qualification scripts or obtained as a separate archive; daily install and inference do not require re-running the qualification worlds.

## Cross-equipment algorithm-design research (R93–R99, experimental)

The generic industrial `EquipmentCard`, `DatasetCard`, and `TrialSpec`
research contracts, with strictly TRAIN-only design plans, are documented in
[source_product/docs/R93_EQUIPMENT_DATA_TRIAL_CONTRACTS.md](source_product/docs/R93_EQUIPMENT_DATA_TRIAL_CONTRACTS.md).

R93–R99 introduce **opt-in research-only diagnostic algorithm design tools**:
source-restricted device and data contracts (R93), reusable AAS/torch_like
candidate execution adapters (R94), bounded algorithm/sensor/hyperparameter
search (R95), fold-local preprocessing pipelines (R96), physical frequency
features (R97), envelope/order/fusion graph design with strict physical
prerequisites (R98), and explainable bounded revisions, partial-cost receipts,
and a sealed external-evidence review gate (R99). See
[source_product/docs/R99_EXPLAIN_REVISE_VALIDATE.md](source_product/docs/R99_EXPLAIN_REVISE_VALIDATE.md).

**Merging research code into `main` does not promote it into the frozen
`phm-design 0.7.0` 15-case Basilisk simulation-domain qualification.**
The published `phm-design 0.8.0 Stable Core` distributes R93–R99 research APIs,
but those APIs have no additional equipment-specific model qualification. Industrial equipment identity,
predictions from frozen executables, authentic cross-equipment external
generalization, end-to-end resource fairness and production approval are
not established by these additions. No deployment/flight-safety claim is made.
The previous `0.7.0` limited Stable artifacts and qualification evidence are retained unchanged for rollback; the separately published `0.8.0` Stable Core package is the current software version.

## License

No license file is included in this delivery. All rights reserved unless otherwise stated.

## References

- Detailed install / recovery / scope guide: [README_RELEASE_R60.md](README_RELEASE_R60.md)
- Source package readme: [source_product/README.md](source_product/README.md)
- Release decision & audit: `RELEASE_DECISION_R60.md`, `FINAL_RELEASE_AUDIT.json`, `QUALIFICATION_CERTIFICATE.json`, `R60_15_CELL_QUALIFICATION.csv`.
