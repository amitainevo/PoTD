"""The argument parser is built at import time from `constants.PHASE_OF`, and nothing else
exercises it -- a refactor once left a stale name in a subparser that every other test missed.
"""

from __future__ import annotations

import pytest

from potd import cli, constants


def test_parser_builds_and_every_subcommand_is_reachable():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.choices and "train" in a.choices)
    assert {"train", "checks", "experiment", "figures"} <= set(sub.choices)


def test_experiment_names_come_from_the_phase_table():
    parser = cli.build_parser()
    args = parser.parse_args(["experiment", "glue", "--config", "configs/experiments/glue-test.yaml"])
    assert args.name in constants.PHASE_OF


def test_an_unknown_experiment_is_rejected():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["experiment", "not-a-phase"])
