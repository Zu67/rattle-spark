"""Persistent compiled-kernel cache."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path


def default_cache_dir() -> Path:
    root = os.environ.get("RATTLE_SPARK_CACHE", ".rattle-cache")
    return Path(root).expanduser().resolve()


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
