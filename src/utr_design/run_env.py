"""Effective-run provenance for GA and OOD commands.

``optimize`` copies its input TOML verbatim, so CLI overrides (``--model-path``,
``--adapter``, ``--reference-seq``) left no trace in the run directory: a run's
``config.toml`` could disagree with what actually executed, and the only hint
that a run used the clean-room adapter was the ``_clean`` suffix someone typed
into the directory name.  With the clean-room implementation now the default,
that ambiguity would make new and old runs indistinguishable, so the effective
values are written next to the results.

Deliberately narrow: this records what ran, not what the results mean.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_ENV_FILENAME = "run_env.json"

_REPO_ROOT = Path(__file__).resolve().parents[2]


def git_commit(repo: Path | str | None = None) -> str:
    """HEAD of ``repo`` (default: this repository).  Empty string if unavailable."""
    target = Path(repo) if repo is not None else _REPO_ROOT
    if not target.exists():
        return ""
    try:
        result = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def _package_repo(module_name: str) -> str:
    """Filesystem root of an installed package, for git provenance."""
    try:
        import importlib

        module = importlib.import_module(module_name)
        return str(Path(module.__file__).resolve().parent)
    except Exception:
        return ""


def _version(module_name: str) -> str:
    try:
        import importlib

        return str(getattr(importlib.import_module(module_name), "__version__", ""))
    except Exception:
        return ""


def file_sha256(path: Path | str | None) -> str:
    """sha256 of ``path``.  Empty string if unset; ``"error: ..."`` if unreadable.

    Checkpoints live outside git, so ``git_commits`` cannot pin a retrained one.
    This is what distinguishes the published evaluator from our own.
    """
    if not path:
        return ""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as e:
        return f"error: {e}"


def capture_run_env(**effective: Any) -> dict[str, Any]:
    """Assemble the provenance record.  ``effective`` holds resolved CLI/config values."""
    clean_root = _package_repo("utrinsight_clean")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "cwd": str(Path.cwd()),
        "effective": {k: (str(v) if isinstance(v, Path) else v) for k, v in effective.items()},
        "checkpoint_sha256": {
            k: file_sha256(v) for k, v in effective.items()
            if k.endswith("model_path") and v
        },
        "git_commits": {
            "utr_design": git_commit(),
            "utrinsight_clean": git_commit(clean_root) if clean_root else "",
        },
        "paths": {
            "utrinsight_clean": clean_root,
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": _version("torch"),
            "numpy": _version("numpy"),
            "pymoo": _version("pymoo"),
            "sklearn": _version("sklearn"),
            "RNA": _version("RNA"),
        },
    }


def save_run_env(output_dir: Path, **effective: Any) -> Path | None:
    """Write ``run_env.json`` into ``output_dir``.  Never raises."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / RUN_ENV_FILENAME
        with open(path, "w", encoding="utf-8") as f:
            json.dump(capture_run_env(**effective), f, indent=2, ensure_ascii=False)
            f.write("\n")
        return path
    except Exception as e:  # provenance must not abort a run
        print(f"  Warning: could not write {RUN_ENV_FILENAME}: {e}")
        return None
