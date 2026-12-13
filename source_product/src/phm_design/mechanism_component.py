"""Mechanism-informed neural component contracts and deterministic matching.

This module is deliberately a design-time protocol: it does not train models,
infer physical causality, or promote a candidate architecture.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence


class ContractError(ValueError):
    """Raised when a component or topology contract is malformed."""


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    capabilities: frozenset[str]
    required_relations: frozenset[str]
    supported_tasks: frozenset[str]
    min_channels: int
    max_channels: int
    evidence_required: frozenset[str]
    applicable_conditions: Mapping[str, Any]
    input_contract: Mapping[str, Any]
    output_contract: Mapping[str, Any]
    limitations: tuple[str, ...]
    cost: Mapping[str, float]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ComponentSpec":
        required = {
            "component_id", "capabilities", "required_relations",
            "supported_tasks", "min_channels", "max_channels",
            "evidence_required", "applicable_conditions", "input_contract",
            "output_contract", "limitations", "cost",
        }
        missing = required - set(value)
        if missing:
            raise ContractError(f"component missing fields: {sorted(missing)}")
        component_id = value["component_id"]
        if not isinstance(component_id, str) or not component_id.strip():
            raise ContractError("component_id must be a non-empty string")
        low, high = value["min_channels"], value["max_channels"]
        if (isinstance(low, bool) or isinstance(high, bool)
                or not isinstance(low, int) or not isinstance(high, int)
                or low < 1 or high < low):
            raise ContractError("invalid channel bounds")
        for key in ("capabilities", "required_relations", "supported_tasks", "evidence_required"):
            items = value[key]
            if not isinstance(items, (list, tuple, set)) or any(not isinstance(x, str) or not x for x in items):
                raise ContractError(f"{key} must be a collection of non-empty strings")
        for key in ("applicable_conditions", "input_contract", "output_contract", "cost"):
            if not isinstance(value[key], Mapping):
                raise ContractError(f"{key} must be an object")
        if not isinstance(value["limitations"], (list, tuple)) or any(not isinstance(x, str) for x in value["limitations"]):
            raise ContractError("limitations must be a list of strings")
        costs = {}
        for key, raw_cost in value["cost"].items():
            if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
                raise ContractError("cost values must be numeric")
            numeric_cost = float(raw_cost)
            if not math.isfinite(numeric_cost) or numeric_cost < 0:
                raise ContractError("cost values must be finite and non-negative")
            costs[str(key)] = numeric_cost
        return cls(
            component_id=component_id,
            capabilities=frozenset(value["capabilities"]),
            required_relations=frozenset(value["required_relations"]),
            supported_tasks=frozenset(value["supported_tasks"]),
            min_channels=low,
            max_channels=high,
            evidence_required=frozenset(value["evidence_required"]),
            applicable_conditions=dict(value["applicable_conditions"]),
            input_contract=dict(value["input_contract"]),
            output_contract=dict(value["output_contract"]),
            limitations=tuple(value["limitations"]),
            cost=costs,
        )


@dataclass(frozen=True)
class MatchDecision:
    component_id: str
    eligible: bool
    score: float
    matched_capabilities: tuple[str, ...]
    missing_capabilities: tuple[str, ...]
    missing_relations: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    refusals: tuple[str, ...]


class ComponentRegistry:
    def __init__(self, specs: Iterable[ComponentSpec] = ()) -> None:
        self._specs: dict[str, ComponentSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ComponentSpec) -> None:
        if spec.component_id in self._specs:
            raise ContractError(f"duplicate component: {spec.component_id}")
        self._specs[spec.component_id] = spec

    def get(self, component_id: str) -> ComponentSpec:
        try:
            return self._specs[component_id]
        except KeyError as exc:
            raise ContractError(f"unknown component: {component_id}") from exc

    def list(self) -> tuple[ComponentSpec, ...]:
        return tuple(self._specs[key] for key in sorted(self._specs))


def match_component(
    spec: ComponentSpec,
    *,
    information_needs: Iterable[str],
    relation_kinds: Iterable[str],
    evidence_kinds: Iterable[str],
    task: str,
    channel_count: int,
    sample_count: int,
    available_conditions: Mapping[str, Any] | None = None,
    resource_limits: Mapping[str, float] | None = None,
) -> MatchDecision:
    """Return a deterministic eligibility decision; no probabilistic guessing."""
    needs = frozenset(information_needs)
    relations = frozenset(relation_kinds)
    evidence = frozenset(evidence_kinds)
    conditions = dict(available_conditions or {})
    limits = dict(resource_limits or {})
    if isinstance(channel_count, bool) or not isinstance(channel_count, int) or channel_count < 1:
        raise ContractError("channel_count must be a positive integer")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
        raise ContractError("sample_count must be a non-negative integer")

    matched = tuple(sorted(needs & spec.capabilities))
    missing = tuple(sorted(needs - spec.capabilities))
    missing_relations = tuple(sorted(spec.required_relations - relations))
    missing_evidence = tuple(sorted(spec.evidence_required - evidence))
    refusals: list[str] = []

    if task not in spec.supported_tasks:
        refusals.append("UNSUPPORTED_TASK")
    if not spec.min_channels <= channel_count <= spec.max_channels:
        refusals.append("CHANNEL_COUNT_OUT_OF_RANGE")
    if sample_count < int(spec.applicable_conditions.get("min_samples", 1)):
        refusals.append("INSUFFICIENT_SAMPLES")
    for key, expected in spec.applicable_conditions.items():
        if key == "min_samples":
            continue
        if key not in conditions or conditions[key] != expected:
            refusals.append(f"CONDITION_NOT_MET:{key}")
    for key, maximum in spec.cost.items():
        if key not in limits:
            refusals.append(f"RESOURCE_BUDGET_UNDECLARED:{key}")
            continue
        budget = limits[key]
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(float(budget)) or budget < 0:
            refusals.append(f"RESOURCE_BUDGET_INVALID:{key}")
        elif maximum > float(budget):
            refusals.append(f"RESOURCE_LIMIT_EXCEEDED:{key}")
    if missing_relations:
        refusals.append("REQUIRED_RELATION_MISSING")
    if missing_evidence:
        refusals.append("REQUIRED_EVIDENCE_MISSING")
    if not matched:
        refusals.append("NO_INFORMATION_CAPABILITY_MATCH")

    denominator = max(1, len(needs))
    score = round(len(matched) / denominator, 6)
    eligible = not refusals
    return MatchDecision(
        component_id=spec.component_id,
        eligible=eligible,
        score=score if eligible else 0.0,
        matched_capabilities=matched,
        missing_capabilities=missing,
        missing_relations=missing_relations,
        missing_evidence=missing_evidence,
        refusals=tuple(sorted(set(refusals))),
    )


def compile_topology(
    decisions: Sequence[MatchDecision],
    dependencies: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Compile eligible components into a deterministic DAG or refuse."""
    component_ids = [d.component_id for d in decisions]
    if len(component_ids) != len(set(component_ids)):
        raise ContractError("DUPLICATE_COMPONENT_DECISION")
    eligible = {d.component_id for d in decisions if d.eligible}
    if not eligible:
        raise ContractError("NO_ELIGIBLE_COMPONENTS")
    unselected_sources = set(dependencies) - eligible
    if unselected_sources:
        raise ContractError(
            f"DEPENDENCY_SOURCE_NOT_SELECTED:{','.join(sorted(unselected_sources))}"
        )
    normalized_dependencies: dict[str, tuple[str, ...]] = {}
    for component, deps in dependencies.items():
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Sequence):
            raise ContractError(f"DEPENDENCIES_MUST_BE_SEQUENCE:{component}")
        if any(not isinstance(dep, str) or not dep for dep in deps):
            raise ContractError(f"INVALID_DEPENDENCY_ID:{component}")
        if len(deps) != len(set(deps)):
            raise ContractError(f"DUPLICATE_DEPENDENCY:{component}")
        if component in deps:
            raise ContractError(f"SELF_DEPENDENCY:{component}")
        normalized_dependencies[component] = tuple(deps)
    unknown = {
        dependency
        for deps in normalized_dependencies.values()
        for dependency in deps
        if dependency not in eligible
    }
    if unknown:
        raise ContractError(f"DEPENDENCY_NOT_SELECTED:{','.join(sorted(unknown))}")

    incoming = {node: set(normalized_dependencies.get(node, ())) for node in eligible}
    ready = sorted(node for node, deps in incoming.items() if not deps)
    order: list[str] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for other in sorted(incoming):
            if node in incoming[other]:
                incoming[other].remove(node)
                if not incoming[other] and other not in order and other not in ready:
                    ready.append(other)
                    ready.sort()
    if len(order) != len(eligible):
        raise ContractError("TOPOLOGY_CYCLE")
    return {
        "schema": "phm.autogen.neural-topology.v1",
        "status": "DESIGN_ONLY",
        "components": order,
        "edges": [
            {"from": dependency, "to": component}
            for component in order
            for dependency in sorted(normalized_dependencies.get(component, ()))
        ],
        "training_performed": False,
        "production_approved": False,
    }
