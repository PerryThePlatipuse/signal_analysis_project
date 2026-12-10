"""Verify that cached notebook results belong to the current inputs and code."""

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version


LIBRARIES = ("numpy", "scipy", "scikit-learn", "wfdb", "torch")


def versions():
    result = {"python": platform.python_version()}
    for package in LIBRARIES:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def snapshot(root, config, raw_files, paths):
    source = [root / "pyproject.toml", *sorted((root / "ecg").glob("*.py"))]
    digests = {}
    for path in sorted(set(source + list(paths))):
        with path.open("rb") as stream:
            digests[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    raw_inventory = {}
    for path in raw_files:
        info = path.stat()
        raw_inventory[str(path.relative_to(root))] = [info.st_size, info.st_mtime_ns]
    return {"config": config, "versions": versions(), "sha256": digests, "raw_inventory": raw_inventory}


def valid_cache(manifest, root, config, raw_files, paths):
    if not manifest.is_file() or not all(path.is_file() for path in paths):
        return False
    try:
        saved = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return False
    return saved == snapshot(root, config, raw_files, paths)
