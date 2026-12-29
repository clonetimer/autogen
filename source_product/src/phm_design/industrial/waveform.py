"""Bind a TRAIN-only waveform study and its checked weights to one design."""
from __future__ import annotations

from copy import deepcopy

from ..industrial_contracts.contracts import _fingerprint
from .telemetry import require


_DEFAULTS = {
    "widths": [6, 10], "kernels": [3, 5], "max_parameters": 4096,
    "max_candidates": 6, "steps": 32, "transfer_steps": 10, "learning_rate": 0.02,
}


def fit_options(backend, neural):
    """Resolve defaults once. The registry fixes this choice for all descendants."""
    if neural is None:
        require(backend in (None, "sklearn", "torch_like"), "INVALID_BACKEND")
        return {"backend": backend or "sklearn"}
    require(backend in (None, "torch"), "NEURAL_BACKEND_CONFLICT")
    require(type(neural) is dict and neural.keys() <= _DEFAULTS.keys() | {
        "spectral_fusion", "filter_infeasible"}, "NEURAL_CONFIG")
    require(type(neural.get("filter_infeasible", False)) is bool, "NEURAL_CONFIG_FILTER")
    config = deepcopy({**_DEFAULTS, **neural})
    require(type(config.get("spectral_fusion", False)) is bool, "NEURAL_CONFIG_FUSION")
    if not config.get("spectral_fusion"):
        config.pop("spectral_fusion", None)  # Preserve legacy config fingerprints.
    for name, limit in (("max_parameters", 100_000), ("max_candidates", 63),
                        ("steps", 1000), ("transfer_steps", 1000)):
        require(type(config[name]) is int and 1 <= config[name] <= limit,
                "NEURAL_CONFIG_" + name.upper())
    rate = config["learning_rate"]
    require(type(rate) in (int, float) and 0 < rate <= 1, "NEURAL_CONFIG_RATE")
    for field, size, bound in (("widths", 128, 128), ("kernels", 16, 31)):
        values = config[field]
        require(type(values) is list and 1 <= len(values) <= size
                and all(type(v) is int and 1 <= v <= bound
                        and (field == "widths" or v % 2) for v in values)
                and len(values) == len(set(values)), "NEURAL_CONFIG_" + field.upper())
    return {"backend": "torch", "neural": config}


def route_summary(routes):
    return {"target": routes["target"], "fallback": routes["fallback"]["artifact_sha256"],
            "overrides": {env: model["artifact_sha256"]
                          for env, model in routes["overrides"].items()}}


class WaveformPredictor:
    def __init__(self, artifact, trial, routes):
        from .neural_fit import load_predictor

        self.routes = routes
        self.overrides = {}
        if routes:
            require(routes["overrides"].get(routes["target"]) == artifact,
                    "NEURAL_ROUTING_TARGET")
            others = [routes["fallback"], *routes["overrides"].values()]
            require(all(m["spec"] == artifact["spec"] for m in others), "NEURAL_ROUTING_SPEC")
            self.overrides = {k: load_predictor(m) for k, m in routes["overrides"].items()}
        self.predict_binary = load_predictor(routes["fallback"] if routes else artifact)
        healthy = trial["healthy_label"]
        self.labels = (healthy, next(label for label in trial["labels"] if label != healthy))

    def predict(self, samples, environment):
        predict = self.overrides.get(environment, self.predict_binary)
        return [{"predicted_label": self.labels[i]} for i in predict(samples)]


def waveform_model(records, data, trial, config, *, parent=None, new_devices=None,
                   restored=None, routes=None, unlabeled=None):
    # Keep the numerical-only and lightweight CLI installations importable.
    try:
        import torch
    except ImportError:
        require(False, "NEURAL_REQUIRES_TORCH")
    from .networks import FAMILIES

    require(set(trial["candidate_families"]) <= set(FAMILIES), "NEURAL_UNSUPPORTED_FAMILY")
    controls = None
    if restored is not None:
        require(parent is None and new_devices is None and unlabeled is None,
                "NEURAL_RESTORE_CONFLICT")
        artifact, study = restored
    else:
        values = {rid: window.values for rid, window in data.items()}
        if parent is None:
            from .neural_search import search_network

            require(new_devices is None, "NEURAL_PARENT_REQUIRED")
            artifact, study = search_network(records, values, trial, config)
        else:
            if unlabeled is not None:
                from .adaptation import adapt_network

                artifact, study, controls = adapt_network(
                    records, values, trial, config, parent=parent, new_devices=new_devices,
                    unlabeled=unlabeled)
            else:
                from .neural_transfer import transfer_network

                artifact, study, controls = transfer_network(
                    records, values, trial, config, parent=parent, new_devices=new_devices)
            require(artifact == controls[study["selected_strategy"]], "NEURAL_STRATEGY_MISMATCH")

    require(study["selected_artifact_sha256"] == artifact["artifact_sha256"]
            and study["config_sha256"] == _fingerprint(config)
            and study["trial_sha256"] == _fingerprint(trial)
            and study["train_sha256"] == _fingerprint([
                records, [_fingerprint(data[r["record_id"]].values) for r in records]])
            and study["selection_sha256"] == _fingerprint(
                {k: v for k, v in study.items() if k != "selection_sha256"}),
            "NEURAL_STUDY_MISMATCH")
    if routes is not None:
        if restored is None:
            routes = {**routes, "overrides": {**routes["overrides"], routes["target"]: artifact}}
        require(set(routes["overrides"]) <= {r["environment_id"] for r in records},
                "NEURAL_UNKNOWN_ROUTE")
    predictor = WaveformPredictor(artifact, trial, routes)
    spec = artifact["spec"]
    require(study["selected_spec"] == spec and spec["family"] in trial["candidate_families"]
            and spec["parameters"] <= config["max_parameters"]
            and spec["channels"] == len(trial["input_channels"])
            and spec["samples"] == len(next(iter(data.values())).values), "NEURAL_SPEC_MISMATCH")
    identity = {k: artifact[k] for k in (
        "artifact_sha256", "weight_sha256", "encoder_sha256", "parent_weight_sha256",
        "trainable_parameters", "freeze_encoder", "class_counts", "steps")}
    if routes:
        identity["routing"] = route_summary(routes)
        selected = next(c for c in study["candidates"]
                        if c["strategy"] == study["selected_strategy"])
        identity["update"] = {key: selected[key] for key in (
            "steps", "trainable_parameters", "pretraining_steps", "pretraining_parameters",
            "alignment_fits") if key in selected}
    pipeline = {"algorithm_family": spec["family"], "preprocessing": "channel_standardization",
                "input_channels": trial["input_channels"], "structure": spec,
                "artifact_sha256": artifact["artifact_sha256"]}
    receipt = {
        "status": "FITTED", "provider": "torch", "provider_version": str(torch.__version__),
        "selection_method": study["selection_method"],
        "selection_objective": study["selection_objective"],
        "selected_pipeline": pipeline, "actual_fit_calls": study["actual_fit_calls"],
        "source_oof": None, "study_sha256": _fingerprint([config, study, identity]),
    }
    return (predictor, receipt, artifact,
            {"config": config, "study": study, "model": identity}, controls)
