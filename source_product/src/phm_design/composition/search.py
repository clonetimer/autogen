"""Bounded, type-directed assembly. Enumeration never receives observations or scores."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, islice, product, zip_longest

from ..industrial_contracts.design_engine import MAX_SOURCE_FITS
from ..io import digest
from .protocol import validate_cards

MAX_PROPOSALS = 384
MAX_PATHS = 96
_NETWORK = "phm.autogen.network.v1"


class NoCandidate(ValueError):
    def __init__(self, excluded):
        self.excluded = excluded
        reasons = ", ".join(e["reason"] for e in excluded[:5])
        super().__init__("NO_FEASIBLE_GRAPH: 请核对组件、接口与预算 " + reasons)


def capability_check(cards):
    """Reject execution outside the supported domain, including for fixed graphs."""
    d = cards["data"]
    if d["data"]["origin"] == "unknown":
        raise ValueError("UNVERIFIED_ORIGIN: 建模前需确认数据来源")
    if d["data"]["split"] != "physical_group":
        raise ValueError("UNSUPPORTED_SPLIT: 当前仅支持按物理设备隔离")
    if cards["task"]["task"]["kind"] not in ("classification", "regression"):
        raise ValueError("UNSUPPORTED_TASK: 目前仅支持固定窗口或表格的分类与回归")
    if d["input"]["layout"] == "sequence":
        hz = {c["sampling_hz"] for c in d["input"]["channels"]}
        if len(hz) != 1 or min(hz) < 1e-6:
            raise ValueError("UNSUPPORTED_CLOCK: 时序通道需同频同步")


def _interleave(iterables):
    for group in zip_longest(*iterables):
        yield from (v for v in group if v is not None)


def _paths(by_role, sequence, depth):
    """Typed unary paths. Alternate encoder and vector depths to avoid starving either."""
    reads = by_role["readout"] if sequence else [None]

    def level(n):
        def paths_for(encoders):
            # Fastest-changing position is the first block. Limit each level
            # before building combinations, including for large user libraries.
            nfeatures = n - encoders
            choices = ([by_role["feature"]] * nfeatures + [reads]
                       + [by_role["encoder"]] * encoders)
            for path in product(*choices):
                yield tuple(k for k in reversed(path) if k is not None)

        counts = range(n, -1, -1) if sequence else (0,)
        return islice(_interleave(paths_for(i) for i in counts), MAX_PATHS)

    # Always visit shallow paths before sampling deeper paths.
    for n in range(depth + 1):
        yield from level(n)


def _network(left, head, *, right=None, join=None, after=None):
    """Intern common prefixes as actual shared nodes, never as repeated computation."""
    nodes, cache = [], {}

    def apply(component, *refs):
        key = (component, refs)
        if key not in cache:
            name = f"n{len(nodes)}"
            cache[key] = name
            nodes.append(dict(id=name, component=component, inputs=list(refs)))
        return cache[key]

    def branch(path):
        value = "input"
        for component in path:
            value = apply(component, value)
        return value

    ref = branch(left)
    if right is not None:
        ref = apply(join, ref, branch(right))
    if after is not None:
        ref = apply(after, ref)
    return dict(schema=_NETWORK, nodes=nodes, output=apply(head, ref))


def _proposals(cards):
    roles = defaultdict(list)
    for item in cards["components"]["items"]:
        roles[item["role"]].append(item["id"])
    if not roles["head"]:
        raise ValueError("MISSING_HEAD: 需要一个与目标匹配的输出头")
    sequence = cards["data"]["input"]["layout"] == "sequence"
    if sequence and not roles["readout"]:
        raise ValueError("MISSING_READOUT: 时序输入必须先归约为向量")
    strategy = cards["strategy"]
    paths = list(islice(_paths(roles, sequence, strategy["max_depth"]), MAX_PATHS))
    heads = roles["head"]
    streams = [(_network(path, head) for path, head in product(paths, heads))]
    if strategy["allow_parallel"] and roles["fusion"]:
        # Diagonals reach both shared-prefix and raw/encoded branch pairs early.
        def parallel(post):
            for r in range(1, len(paths)):
                right = paths[r]
                for l in range(r - 1, -1, -1):
                    for join, head, suffix in product(roles["fusion"], heads, post):
                        yield _network(paths[l], head, right=right, join=join, after=suffix)
        streams.append(parallel([None]))
        if roles["feature"] and strategy["max_depth"] > 1:
            streams.append(parallel(roles["feature"]))
    yield from _interleave(streams)


def _shortlist(specs, limit):
    """Try a cheap baseline first, then cover distinct modules, before observing labels."""
    selected, used = [], set()

    def cost(s):
        return s["parameters"], s["macs"], s["primitive_count"], s["graph_sha256"]

    def ids(s):
        return {n["component"] for n in s["nodes"]}

    def simple(s):
        return not any(n["role"] in ("encoder", "feature", "fusion") for n in s["nodes"])

    pool = list(specs)
    while pool and len(selected) < limit:
        if not selected:
            pick = min(pool, key=lambda s: (not simple(s), cost(s)))
        else:
            # Prefer one new component per change. Keep a serial encoder control
            # and a parallel control if there is room for both.
            target = {1: "encoder", 2: "fusion"}.get(len(selected))
            def rank(s):
                has_role = any(n["role"] == target for n in s["nodes"])
                extra = len(ids(s) - used)
                return (not extra, target is not None and not has_role,
                        len(s["nodes"]), -extra, cost(s))
            pick = min(pool, key=rank)
        used.update(ids(pick))
        selected.append(pick)
        pool.remove(pick)
    return selected


def plan(cards, *, records=0, devices=0, parent=None, graph=None):
    """Plan without fitting. Zero counts request shape-only planning for one example."""
    return _plan(cards, records=records, devices=devices, parent=parent, graph=graph,
                 choose=_shortlist)


def _plan(cards, *, records, devices, parent, graph, choose):
    """Apply the project selection rule after compiling, before the fit budget cuts the pool."""
    validate_cards(cards)
    capability_check(cards)
    if (type(records) is not int or type(devices) is not int or not 0 <= devices <= records <= 10_000
            or bool(devices) != bool(records)):
        raise ValueError("INVALID_COUNTS")
    strategy = cards["strategy"]
    transfer = strategy["mode"] == "transfer"
    if transfer:
        if parent is None:
            raise ValueError("PARENT_REQUIRED: 迁移必须提供匹配的父模型")
        if graph is not None:
            raise ValueError("TRANSFER_GRAPH_FIXED: 迁移不允许替换父图")
        from .learning import verify_parent

        verify_parent(cards, parent)
        graph = parent["graph"]
    elif parent is not None:
        raise ValueError("INITIAL_CANNOT_USE_PARENT")
    elif devices == 1:
        raise ValueError("NEED_TWO_DEVICES: 初始选型至少需要两台独立设备")
    from .compiler import analyze, estimate_bytes

    limit = strategy["max_candidates"]
    if devices and not transfer:
        limit = min(limit, (MAX_SOURCE_FITS - 1) // devices)
        if not limit:
            raise ValueError("NO_REFIT_BUDGET: 设备留一及重拟合超过拟合次数上限")
    source = _proposals(cards) if graph is None else iter([graph])
    counts, examples = Counter(), {}
    checked, unique = 0, {}
    for proposal in islice(source, MAX_PROPOSALS):
        checked += 1
        try:
            spec = analyze(cards, proposal, validated=True)
            size = estimate_bytes(spec, records or 1)
            if size > strategy["max_memory_mb"] * 1024**2:
                raise ValueError("TRAIN_MEMORY_ESTIMATE")
            key = digest(spec["expanded"])
            if key in unique:
                raise ValueError("DUPLICATE_EXPANSION")
            unique[key] = {**spec, "estimated_train_bytes": size}
        except ValueError as exc:
            if graph is not None:
                raise
            reason = str(exc).split(":", 1)[0][:160]
            counts[reason] += 1
            examples.setdefault(reason, proposal)
    excluded = [dict(reason=k, count=v, example=examples[k]) for k, v in counts.items()]
    if not unique:
        raise NoCandidate(excluded)
    chosen = choose(unique.values(), limit)
    if not 0 < len(chosen) <= limit:
        raise ValueError("INVALID_SHORTLIST_SIZE")
    mode = "inherited" if transfer else ("automatic" if graph is None else "specified")
    result = dict(schema="phm.autogen.composition-plan.v1", method=mode,
                  cards_sha256=digest(cards), documents={k: digest(v) for k, v in cards.items()},
                  records=records, devices=devices, memory_batch=records or 1,
                  planned_fit_calls=(1 if transfer else len(chosen)*devices + 1) if devices else None,
                  proposal_limit=MAX_PROPOSALS, unary_path_limit=MAX_PATHS,
                  proposal_limit_reached=checked == MAX_PROPOSALS, evaluated_graphs=checked,
                  feasible_graphs=len(unique), deferred_graphs=len(unique) - len(chosen),
                  candidates=chosen, excluded=excluded, data_used_for_ranking=False,
                  independent_validation=False, production_approved=False)
    return {**result, "plan_sha256": digest(result)}
