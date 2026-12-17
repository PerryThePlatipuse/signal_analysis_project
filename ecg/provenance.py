"""Fingerprints for reproducing completed experiments."""

import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version
from os.path import relpath


LIBRARIES = ("numpy", "scipy", "scikit-learn", "wfdb", "torch")


def versions():
    result = {"python": platform.python_version()}
    for package in LIBRARIES:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def snapshot(root, config, paths):
    source = [root / "pyproject.toml", *sorted((root / "ecg").glob("*.py"))]
    digests = {}
    for path in sorted(set(source + list(paths))):
        with path.open("rb") as stream:
            digests[relpath(path, root)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"config": config, "versions": versions(), "sha256": digests}
