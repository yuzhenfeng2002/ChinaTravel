#!/usr/bin/env python3
"""Build the self-contained TPC 2026 Phase 2 harness archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

SKIP_NAMES = {
    ".DS_Store",
    ".git",
    ".pytest_cache",
    "__pycache__",
    "agent_env/phase2_logs",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".zip"}

FILES = {
    "README.md": ROOT / "PHASE2_SUBMISSION_README.md",
    "requirements.txt": ROOT / "phase2_requirements.txt",
    "agent_env/__init__.py": ROOT / "agent_env" / "__init__.py",
    # The tracked example is the canonical submission profile.  Rename it in
    # the archive so a clean checkout can reproduce the submitted harness
    # without depending on an ignored, possibly secret local config.toml.
    "agent_env/config.toml": ROOT / "agent_env" / "config.toml.example",
    "agent_env/scripts/solve_script_with_harness.py": ROOT
    / "agent_env"
    / "scripts"
    / "solve_script_with_harness.py",
    "chinatravel/agent/base.py": ROOT / "chinatravel" / "agent" / "base.py",
    "chinatravel/agent/load_model.py": ROOT / "chinatravel" / "agent" / "load_model.py",
    "chinatravel/agent/utils.py": ROOT / "chinatravel" / "agent" / "utils.py",
    "chinatravel/data/load_datasets.py": ROOT / "chinatravel" / "data" / "load_datasets.py",
}

TREES = {
    "chinatravel/agent/tpc_agent": ROOT / "chinatravel" / "agent" / "tpc_agent",
    "chinatravel/environment/database": ROOT / "chinatravel" / "environment" / "database",
    "chinatravel/environment/database_en": ROOT / "chinatravel" / "environment" / "database_en",
    "chinatravel/environment/tools": ROOT / "chinatravel" / "environment" / "tools",
    "chinatravel/evaluation": ROOT / "chinatravel" / "evaluation",
    "chinatravel/symbol_verification": ROOT / "chinatravel" / "symbol_verification",
    "tests": ROOT / "tests",
}

ENVIRONMENT_FILES = (
    "__init__.py",
    "concept_labels.py",
    "distance.py",
    "language.py",
    "world_env.py",
)


def excluded(relative: Path) -> bool:
    text = relative.as_posix()
    if any(part in SKIP_NAMES for part in relative.parts):
        return True
    if text in SKIP_NAMES:
        return True
    if relative.suffix.casefold() in SKIP_SUFFIXES:
        return True
    if relative.name == "difficult_case_behavior_report.md":
        return True
    if "default_splits" in relative.parts:
        return True
    if "TPC_IJCAI_2026_phase1" in text:
        return True
    return False


def copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.is_symlink():
        raise RuntimeError(f"Refusing to package symlink: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if excluded(relative) or path.is_dir():
            continue
        copy_file(path, destination / relative)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(stage: Path, version: int) -> None:
    entries = []
    for path in sorted(stage.rglob("*")):
        if path.is_file() and path.name != "submission_manifest.json":
            entries.append(
                {
                    "path": path.relative_to(stage).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    manifest = {
        "team": "LLM4OR4TPC",
        "phase": 2,
        "version": int(version),
        "startup_command": "python agent_env/scripts/solve_script_with_harness.py --method <method> --split <split>",
        "output_pattern": "results/<method>/<uid>.json",
        "official_evaluator_commit": "456b60a28ce0626875a968666c07094e3c90520e",
        "file_count": len(entries),
        "files": entries,
    }
    (stage / "submission_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build(version: int = 2) -> Path:
    if int(version) < 1:
        raise ValueError("submission version must be a positive integer")
    archive_path = DIST / "LLM4OR4TPC_v{}.zip".format(int(version))
    DIST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="llm4or4tpc-build-") as temp:
        stage = Path(temp)
        for relative, source in FILES.items():
            copy_file(source, stage / relative)
        for relative, source in TREES.items():
            copy_tree(source, stage / relative)
        for name in ENVIRONMENT_FILES:
            copy_file(
                ROOT / "chinatravel" / "environment" / name,
                stage / "chinatravel" / "environment" / name,
            )
        write_manifest(stage, version=int(version))

        temporary_archive = DIST / ".LLM4OR4TPC_v{}.zip.tmp".format(int(version))
        with zipfile.ZipFile(
            temporary_archive,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage).as_posix())
        temporary_archive.replace(archive_path)
    return archive_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=2)
    args = parser.parse_args()
    output = build(version=args.version)
    print(f"built={output}")
    print(f"bytes={output.stat().st_size}")
    print(f"sha256={sha256(output)}")
