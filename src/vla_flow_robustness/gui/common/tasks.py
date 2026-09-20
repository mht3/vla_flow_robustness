"""LIBERO suites and the task dropdown's labels."""

from __future__ import annotations

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10", "libero_90"]


def list_tasks(suite: str) -> list[str]:
    """``"{i}: {language}"`` for every task in a suite."""
    # Imported here: importing libero asks on stdin for its paths unless sim.config.write_config ran first.
    from lerobot.envs.libero import _get_suite

    return [f"{i}: {t.language}" for i, t in enumerate(_get_suite(suite).tasks)]


def task_id_of(label: str) -> int:
    return int(label.split(":", 1)[0])
