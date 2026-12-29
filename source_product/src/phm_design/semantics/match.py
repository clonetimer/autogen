"""Intersect task requirements with compiled paths before the candidate budget is applied."""
from collections import Counter
import re

from .capability import trace


class Matcher:
    """A missing optional source cannot be supplied by a neural component."""

    def __init__(self, needs, issues):
        self.requirements = needs["requirements"]
        self.missing = {int(m[1]) for issue in issues
                        if (m := re.match(r"^/needs/requirements/([0-9]+)(?:/|$)", issue["path"]))}
        self.rows, self.witnesses = {}, {}
        self.exclusions = Counter()
        self.compatible = 0

    def _match(self, spec):
        info = trace(spec)
        matches, missing = [], set()
        for i, req in enumerate(self.requirements):
            tag = req["information"]
            structural = tag in info["provides"]
            met = structural and i not in self.missing
            if not met and req["priority"] == "required":
                missing.add(tag)
            matches.append(dict(id=req["id"], information=tag, met=met,
                                priority=req["priority"], data_supported=i not in self.missing,
                                mechanism_present=structural))
        if missing:
            reason = "MISSING_PATH:" + ",".join(sorted(missing))
            self.exclusions[reason] += 1
            self.witnesses.setdefault(reason, spec["graph"])
            return False
        key = spec["graph_sha256"]
        self.rows[key] = dict(graph_sha256=key, components=[n["component"] for n in spec["nodes"]],
                              parameters=spec["parameters"], macs=spec["macs"],
                              provides=info["provides"], matches=matches)
        return True

    def choose(self, specs, limit):
        pool = [s for s in specs if self._match(s)]
        self.compatible = len(pool)
        if not pool:
            raise ValueError("NO_MATCHING_PATH: 已检查的可行图均缺少必需的信息处理路径。")

        def cost(s):
            return s["parameters"], s["macs"], s["primitive_count"], s["graph_sha256"]

        def tags(s):
            return {m["id"] for m in self.rows[s["graph_sha256"]]["matches"]
                    if m["met"] and m["priority"] == "preferred"}

        def modules(s):
            return {node["component"] for node in s["nodes"]}

        # One slot favors preferences. With room, also keep a simple admissible control.
        chosen, covered, used = [], set(), set()
        while pool and len(chosen) < limit:
            def rank(s):
                return (-len(tags(s) - covered), not bool(modules(s) - used),
                        len(s["nodes"]), cost(s))

            selected = min(pool, key=cost if not chosen and limit > 1 else rank)
            pool.remove(selected)
            chosen.append(selected)
            covered.update(tags(selected))
            used.update(modules(selected))
        return chosen

    def summary(self, proposal):
        return dict(evaluated_graphs=proposal["evaluated_graphs"],
                    feasible_graphs=proposal["feasible_graphs"],
                    compatible_graphs=self.compatible,
                    shortlisted=len(proposal["candidates"]),
                    excluded=[{k: v for k, v in e.items() if k != "example"}
                              for e in proposal["excluded"]] + self.rejections(),
                    candidates=[self.rows[s["graph_sha256"]] for s in proposal["candidates"]],
                    bounded_search=True, labels_used_to_shortlist=False, evidence="STRUCTURAL_ONLY")

    def rejections(self):
        return [dict(reason=k, count=v, example=self.witnesses[k])
                for k, v in sorted(self.exclusions.items())]
