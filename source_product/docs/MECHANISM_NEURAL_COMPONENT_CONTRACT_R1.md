# R1.0 P1 — Mechanism-to-neural-component contract

## Purpose and boundary

This protocol converts reviewed information needs from a mechanism graph into auditable neural-component candidates. It is a design-time compiler contract, not a causal discovery engine, trainer, model selector, or deployment approval.

The first implementation is dependency-free and deterministic:

1. A caller supplies information-needs tags, graph relation kinds, evidence kinds, task, channel/sample counts, known applicability conditions, and resource limits.
2. A registered `ComponentSpec` declares capabilities, required relation/evidence kinds, supported tasks, input/output contracts, applicability constraints, resource ceilings, and limitations.
3. `match_component` returns an eligibility decision with matched/missing capabilities and explicit refusal reasons.
4. `compile_topology` accepts only eligible components and an explicit dependency map, then emits a deterministic DAG or refuses cycles/unknown dependencies.

No automatic inference fills missing graph relations. In particular, `association` cannot satisfy a required `transfer`, `control`, `contains`, `measures`, or `derives` relation. A component may be a candidate even when it has partial capability coverage, but its score is reduced; hard applicability, relation, evidence, task and resource gates cannot be overridden by that score.

## Initial component catalogue

| Component | Information capability | Hard relation/evidence gate |
|---|---|---|
| `slow_dynamics_ssm` | slow dynamics, long memory | transfer + document |
| `transient_tcn` | transient, local dynamics | observation |
| `multiscale_temporal` | multi-scale, cross-timescale | observation |
| `equipment_topology_gnn` | equipment topology, spatial dependency | contains + measures + document |
| `differentiable_physics` | numeric derivation, physical constraint | derives + document |
| `conditional_state_transition` | control response, conditional dynamics | control + document |
| `shared_group_encoder` | redundancy, shared information | alias + document + observation |
| `physics_residual_learner` | mechanism-observation gap, residual learning | derives + document + observation |

These eight entries are initial candidate specifications, not claims that the corresponding architecture is always appropriate or superior.

## Matching protocol

A match receipt should preserve the exact input graph summary and evidence references in the calling layer. The matcher itself only sees declared evidence kinds; it does not authenticate source documents or validate their hashes. The caller must bind evidence IDs, source spans, graph digest, dataset role and split digest before using the decision in a study.

Hard refusals include unsupported task, invalid channel/sample counts, channel count outside bounds, insufficient samples, unmet applicability condition, missing required relation, missing required evidence, no capability overlap, undeclared resource budgets, invalid resource budgets, and resource ceiling exceeded. Every resource dimension declared by a component (for example, maximum parameters and latency) must have an explicit finite non-negative caller budget; omission is not interpreted as unlimited capacity. The matcher is deterministic and does not call an LLM.

## Topology compilation

The compiler accepts a dependency DAG only. It does not guess tensor shapes or silently insert projections. The input/output contracts are emitted as component metadata for a subsequent shape/type checker. Cycles and dependencies on unselected components are rejected.

The emitted topology has `status=DESIGN_ONLY`, `training_performed=false`, and `production_approved=false`. Component eligibility requires explicit resource budgets for every declared cost dimension; matching without a budget is refused. Training, fit-budget accounting, fold-local preprocessing, group isolation, sealed validation and candidate selection remain separate gates.

## Required next increments

- P1b: bind component decisions to V10 graph node/channel/relation IDs and source evidence IDs; include graph and data-role digests in receipts.
- P2: add typed tensor/units/time-axis compatibility checking and explicit adapter components; no implicit shape coercion.
- P3: implement actual PyTorch component factories behind the protocol and verify train/save/reload parity.
- P4: preregister matched baseline/ablation experiments; compare fixed, data-only search, mechanism-matched and mechanism-matched adaptive candidates under identical source groups, splits and compute budgets.
- P5: permit topology adaptation only from TRAIN feedback; frozen VALIDATION is read-only and FINAL remains sealed.

## Scientific safeguards

- Statistical association is not causal influence.
- A documented topology edge is structural evidence, not proof of a dynamic transfer function.
- A formula is usable only after unit and source review.
- Residuals are not automatically fault labels; sensor bias, alignment error and model discrepancy are competing explanations.
- More components are not presumed better. Keep a component only when its incremental value is reproducible and its cost/complexity is justified.
- An ineligible design is a valid outcome; do not lower thresholds to force a generated network.
