"""Offline industrial PHM with separate design, calibration and event labels."""
import argparse
import json
import sqlite3
from pathlib import Path

from ..industrial_contracts.json_io import read_json, read_replay_json
from .autodesign import design_project
from .events import evaluate_events
from .intake import write_increment
from .registry import ModelRegistry
from .project import fit_project
from .telemetry import require


_REGISTRY_COMMANDS = {
    "register": "Design both models, calibrate and evaluate the initial fleet",
    "update": "Append a new-device batch and evaluate a candidate against the active version",
    "activate": "Activate an approved candidate whose parent is still current",
    "rollback": "Return to the active version's parent",
    "status": "List offline versions and switches",
    "review": "Export a stored version assessment",
    "screen": "Check a new asset with the active model without updating it",
    "future": "Replay a later session of a known training asset",
}


def _model_flags(sub, *, design=False):
    group = sub.add_mutually_exclusive_group() if design else sub
    group.add_argument("--backend", choices=("sklearn", "torch_like"),
                       default=None if design else "sklearn")
    if design:
        group.add_argument("--neural-config", type=Path,
                           help="JSON object enabling PyTorch CPU architecture search and transfer")
    sub.add_argument("--localization", choices=("builtin", "dor"), default="builtin")
    sub.add_argument("--covariance", action="store_true",
                     help="Include torch_like Mahalanobis reference scores during replay")


def _registry_args(commands):
    for name, help_text in _REGISTRY_COMMANDS.items():
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--registry", type=Path, required=True, help="Local fleet SQLite file")
        sub.add_argument("--output", type=Path, required=True, help="A new JSON file")
        if name in ("register", "update"):
            sub.add_argument("--activate-if-passed", action="store_true",
                             help="Opt in to automatic offline switching on a passing verdict")
        if name == "register":
            _model_flags(sub, design=True)
            sub.add_argument("--project", type=Path, required=True)
            sub.add_argument("--policy", type=Path, required=True)
            sub.add_argument("--alpha", type=float, default=0.1)
        if name == "update":
            sub.add_argument("--incoming", type=Path, required=True)
            sub.add_argument("--unlabeled", type=Path,
                             help="Earlier unlabeled sessions on the new TRAIN devices. "
                                  "Enable per-environment adaptation and paired controls.")
        if name in ("update", "rollback", "future", "screen"):
            sub.add_argument("--expected-active", required=name == "rollback")
        if name in ("activate", "review"):
            sub.add_argument("--version", required=True)
        if name in ("future", "screen"):
            sub.add_argument("--run", type=Path, required=True)
            sub.add_argument("--observations", type=Path, required=True)
        if name == "future":
            sub.add_argument("--embargo-seconds", type=int, required=True)


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _registry_args(commands)
    increment = commands.add_parser("increment", help="Extract an append-only new-device batch")
    increment.add_argument("--previous", type=Path, required=True)
    increment.add_argument("--expanded", type=Path, required=True)
    increment.add_argument("--output", type=Path, required=True, help="A new directory")
    for name in ("design", "fit", "calibrate", "replay", "validate", "events"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True, help="A new JSON file")
        if name == "events":
            sub.add_argument("--report", type=Path, required=True)
            sub.add_argument("--truth", type=Path, required=True)
            continue
        sub.add_argument("--project", type=Path, required=True)
        _model_flags(sub, design=name == "design")
        if name not in ("fit", "design"):
            sub.add_argument("--expected-design-sha256",
                             help="Check the TRAIN design before opening the other files")
        if name == "calibrate":
            sub.add_argument("--manifest", type=Path, required=True,
                             help="TRAIN + confirmed healthy CALIBRATION metadata only")
            sub.add_argument("--calibration-dir", type=Path, required=True)
            sub.add_argument("--method", choices=("knn", "peak_z"), default="knn")
            sub.add_argument("--alpha", type=float, default=0.1)
        if name in ("replay", "validate"):
            sub.add_argument("--profile", type=Path, help="Optional calibrated profile")
            sub.add_argument("--expected-calibration-sha256", help="Archived calibration digest")
        if name == "replay":
            sub.add_argument("--run", type=Path, required=True)
            sub.add_argument("--observations", type=Path, required=True)
        if name == "validate":
            sub.add_argument("--audit", type=Path, required=True)
            sub.add_argument("--validation-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in _REGISTRY_COMMANDS and args.registry.resolve() == args.output.resolve():
        parser.error("PHM_OUTPUT_REGISTRY_CONFLICT")
    if args.output.exists() or args.output.is_symlink():
        parser.error("PHM_OUTPUT_ALREADY_EXISTS")
    if args.command in ("replay", "validate"):
        if (args.profile is None) != (args.expected_calibration_sha256 is None):
            parser.error("PHM_PROFILE_AND_ARCHIVED_DIGEST_REQUIRED_TOGETHER")
    return parser, args


def _neural_config(args):
    if args.neural_config is None:
        return None
    config = read_json(args.neural_config)
    require(type(config) is dict, "NEURAL_CONFIG")
    return config


def _registry_command(args):
    registry = ModelRegistry(args.registry)
    if args.command == "register":
        return registry.register(args.project, neural=_neural_config(args),
                                 policy=read_json(args.policy), alpha=args.alpha,
                                 backend=args.backend, localization=args.localization,
                                 covariance=args.covariance, activate_if_passed=args.activate_if_passed)
    if args.command == "update":
        return registry.update(args.incoming, unlabeled=args.unlabeled,
                               activate_if_passed=args.activate_if_passed,
                               expected_active=args.expected_active)
    if args.command == "screen":
        return registry.screen(read_json(args.run), args.observations,
                               expected_active=args.expected_active)
    if args.command == "future":
        return registry.replay(read_json(args.run), args.observations,
                               embargo_seconds=args.embargo_seconds,
                               expected_active=args.expected_active)
    if args.command == "activate":
        return registry.activate(args.version)
    if args.command == "rollback":
        return registry.rollback(expected_active=args.expected_active)
    if args.command == "review":
        return registry.review(args.version)
    return registry.status()


def _execute(args):
    if args.command in _REGISTRY_COMMANDS:
        return _registry_command(args)
    if args.command == "design":
        return design_project(args.project, backend=args.backend, neural=_neural_config(args),
                              localization=args.localization, covariance=args.covariance)[1]
    if args.command == "events":
        return evaluate_events(read_replay_json(args.report), read_json(args.truth))
    fitted = fit_project(args.project, backend=args.backend,
                         localization=args.localization, covariance=args.covariance)
    if getattr(args, "expected_design_sha256", None) is not None:
        require(fitted.receipt["design_sha256"] == args.expected_design_sha256,
                "DESIGN_CHANGED_AFTER_FIT")
    if args.command == "fit":
        return fitted.receipt
    if args.command == "calibrate":
        calibrated = fitted.calibrate(read_json(args.manifest), args.calibration_dir,
                                      method=args.method, alpha=args.alpha)
        return calibrated.calibration_profile
    if args.profile is not None:
        fitted = fitted.with_calibration(read_json(args.profile),
                                         expected_sha256=args.expected_calibration_sha256)
    if args.command == "validate":
        return fitted.validate(read_json(args.audit), args.validation_dir)
    return fitted.replay(read_json(args.run), args.observations)


def main(argv=None):
    parser, args = _arguments(argv)
    try:
        if args.command == "increment":
            info = write_increment(args.previous, args.expanded, args.output)
            print(json.dumps(info, ensure_ascii=False))
            return 0
        # Reserve the output before committing any model change. A failed operation
        # leaves no placeholder. A committed report is also retrievable via review.
        stream = args.output.open("x", encoding="utf-8", newline="\n")
        try:
            with stream:
                report = _execute(args)
                json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    except (OSError, ValueError, OverflowError, TypeError, RecursionError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(f"{report['schema']} -> {args.output}")
    if args.command in ("register", "update"):
        print(f"{report['decision']} version={report['version']}")
        if report["decision"] == "REJECTED":
            return 3
    if args.command == "calibrate":
        print(f"calibration_sha256={report['calibration_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
