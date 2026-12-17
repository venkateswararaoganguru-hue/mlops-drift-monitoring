"""Command-line interface for the model lifecycle.

Examples::

    python -m app.cli train --n 4000 --seed 42 --promote
    python -m app.cli status
    python -m app.cli simulate-drift --shifted
    python -m app.cli simulate-drift --no-shift
    python -m app.cli promote --version 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from app.data import generate_synthetic
from app.drift import assess_drift
from app.registry import LocalModelRegistry, RegistryError
from app.training import predict_probabilities, train_and_register


def _registry(args) -> LocalModelRegistry:
    return LocalModelRegistry(
        args.registry_dir or os.environ.get("MLOPS_REGISTRY_DIR", "artifacts/registry")
    )


def cmd_train(args) -> int:
    record = train_and_register(
        _registry(args), n=args.n, seed=args.seed, promote=args.promote
    )
    print(json.dumps(record, indent=2))
    return 0


def cmd_status(args) -> int:
    print(json.dumps(_registry(args).list_versions(), indent=2))
    return 0


def cmd_promote(args) -> int:
    try:
        result = _registry(args).promote(args.version)
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_simulate_drift(args) -> int:
    registry = _registry(args)
    try:
        model, metadata, reference, reference_predictions = registry.load_production()
    except RegistryError as exc:
        print(f"error: {exc} (run `python -m app.cli train --promote` first)", file=sys.stderr)
        return 1

    current = generate_synthetic(n=args.n, seed=args.seed, shifted=args.shifted)
    current_predictions = predict_probabilities(model, current)
    report = assess_drift(
        reference,
        current,
        reference_predictions=reference_predictions,
        current_predictions=current_predictions,
    )
    summary = {
        "model_version": metadata.get("version"),
        "batch": "shifted" if args.shifted else "same-distribution",
        "rows": args.n,
        "seed": args.seed,
        "drifted_features": report["drifted_features"],
        "feature_psi": {k: v["psi"] for k, v in report["features"].items()},
        "prediction_drift": report["prediction_drift"],
        "trigger_retraining": report["trigger_retraining"],
        "reasons": report["reasons"],
    }
    print(json.dumps(summary, indent=2))
    decision = "RETRAIN" if report["trigger_retraining"] else "no retraining needed"
    print(f"\nDecision: {decision}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlops-drift", description=__doc__)
    parser.add_argument("--registry-dir", default=None, help="registry directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train, register, optionally promote")
    p_train.add_argument("--n", type=int, default=4_000)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--promote", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_status = sub.add_parser("status", help="show registry versions and production pointer")
    p_status.set_defaults(func=cmd_status)

    p_promote = sub.add_parser("promote", help="promote a version to production")
    p_promote.add_argument("--version", type=int, required=True)
    p_promote.set_defaults(func=cmd_promote)

    p_drift = sub.add_parser("simulate-drift", help="assess a simulated batch for drift")
    p_drift.add_argument("--n", type=int, default=1_000)
    p_drift.add_argument("--seed", type=int, default=7)
    group = p_drift.add_mutually_exclusive_group()
    group.add_argument("--shifted", dest="shifted", action="store_true", default=True)
    group.add_argument("--no-shift", dest="shifted", action="store_false")
    p_drift.set_defaults(func=cmd_simulate_drift)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
