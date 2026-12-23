"""Persistent compiled-kernel cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Host prefixes that should never land in published reports or committed JSON.
_HOST_PREFIXES = (
    "/agent/repos/rattle-spark/",
    "/agent/repos/rattle-spark",
    "/workspace/",
    "/workspace",
)
_HOME_RE = re.compile(r"/home/[^/\s]+")
_BAZEL_USER_RE = re.compile(r"_bazel_[A-Za-z0-9._-]+")


def default_cache_dir() -> Path:
    root = os.environ.get("RATTLE_SPARK_CACHE", ".rattle-cache")
    return Path(root).expanduser().resolve()


def published_path(path: Path | str | None, *, root: Path | None = None) -> str | None:
    """Return a repo-relative or home-redacted path suitable for reports."""
    if path is None:
        return None
    resolved = Path(path).expanduser()
    try:
        resolved = resolved.resolve()
    except OSError:
        pass
    base = (root or REPO_ROOT).resolve()
    try:
        return str(resolved.relative_to(base))
    except ValueError:
        pass
    try:
        rel = "~/" + str(resolved.relative_to(Path.home().resolve()))
        return _BAZEL_USER_RE.sub("_bazel_$USER", rel)
    except ValueError:
        return redact_host_paths(str(resolved), root=base)


def redact_host_paths(text: str, *, root: Path | None = None) -> str:
    """Strip machine-local prefixes from compiler logs and report strings."""
    if not text:
        return text
    base = str((root or REPO_ROOT).resolve())
    if not base.endswith("/"):
        text = text.replace(base + "/", "").replace(base, ".")
    else:
        text = text.replace(base, "")
    for prefix in _HOST_PREFIXES:
        text = text.replace(prefix, "" if prefix.endswith("/") else ".")
    text = _HOME_RE.sub("~", text)
    text = _BAZEL_USER_RE.sub("_bazel_$USER", text)
    return text


def fingerprint(parts: dict) -> str:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass
class CacheEntry:
    key: str
    directory: Path

    @property
    def binary(self) -> Path:
        return self.directory / "kernel"

    @property
    def shared_object(self) -> Path:
        return self.directory / "kernel.so"

    @property
    def source(self) -> Path:
        return self.directory / "main.rt"

    @property
    def library_source(self) -> Path:
        return self.directory / "lib.rt"

    @property
    def abi(self) -> Path:
        return self.directory / "abi.json"

    @property
    def meta(self) -> Path:
        return self.directory / "meta.json"

    def valid(self) -> bool:
        return self.binary.is_file() and self.meta.is_file() and self.source.is_file()

    def valid_library(self) -> bool:
        return (
            self.shared_object.is_file()
            and self.meta.is_file()
            and self.library_source.is_file()
            and self.abi.is_file()
        )


class KernelCache:
    def __init__(self, root: Path | None = None):
        self.root = (Path(root) if root is not None else default_cache_dir()).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def entry(self, key: str) -> CacheEntry:
        directory = self.root / key
        directory.mkdir(parents=True, exist_ok=True)
        return CacheEntry(key=key, directory=directory)

    def lookup(self, key: str) -> CacheEntry | None:
        entry = self.entry(key)
        return entry if entry.valid() else None

    def lookup_library(self, key: str) -> CacheEntry | None:
        entry = self.entry(key)
        return entry if entry.valid_library() else None
