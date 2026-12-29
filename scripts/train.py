"""Unified CLI launcher for all registered experiments in mechatronics-rl-lab."""

from __future__ import annotations

import argparse
import sys

# Ensure built-in experiments are registered
import mechatronics_rl_lab.experiments  # noqa: F401
from mechatronics_rl_lab.core.registry import get_experiment, list_experiments
from mechatronics_rl_lab.experiments.exp01_reaction_wheel_cube import train as exp01_train


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechatronics RL Lab — Unified Training CLI")
    parser.add_argument(
        "--exp",
        type=str,
        default="exp01_reaction_wheel_cube",
        help="Registered experiment name.",
    )
    parser.add_argument("--list", action="store_true", help="List available experiments and exit.")
    args, remaining = parser.parse_known_args()

    if args.list:
        print("Available experiments:")
        for spec in list_experiments():
            print(f"  - {spec.name}: {spec.description} ({spec.default_config_path})")
        return

    spec = get_experiment(args.exp)
    if spec.name == "exp01_reaction_wheel_cube":
        sys.argv = [sys.argv[0], *remaining]
        exp01_train.main()
    else:
        raise NotImplementedError(f"No CLI runner wired yet for experiment '{spec.name}'.")


if __name__ == "__main__":
    main()
