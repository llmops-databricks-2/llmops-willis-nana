"""Trace destination and run metadata for the call agent."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import mlflow

from arxiv_curator.config import ProjectConfig


def configure_tracing(config: ProjectConfig, env: str = "dev") -> str:
    """Send the traces of this process to the MLflow experiment of the environment.

    Returns the experiment id, the trace destination shown in the MLflow UI (Traces tab).
    Agent metadata (agent_version, git_sha, environment) is read from the environment by the agent.
    """
    os.environ.setdefault("ENV", env)
    os.environ.setdefault("AGENT_VERSION", _read_version())
    if "GIT_SHA" not in os.environ:
        try:
            sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
            os.environ["GIT_SHA"] = sha.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            os.environ["GIT_SHA"] = "unknown"
    return mlflow.set_experiment(config.experiment_path).experiment_id


def _read_version() -> str:
    """Version of the sources being run: version.txt of the repo, else the installed package metadata."""
    version_file = Path(__file__).resolve().parents[2] / "version.txt"
    if version_file.exists():
        return version_file.read_text().strip()
    try:
        from importlib.metadata import version

        return version("arxiv-curator")
    except Exception:  # noqa: BLE001
        return "local"
