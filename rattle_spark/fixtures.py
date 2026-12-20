"""Cache of pre-generated RSK1 binary fixtures.

CLI benchmarks and tests pay the Python encode cost once per dataset, then
reuse the bytes. Cache keys include a content hash of the columns so two
fixtures with the same schema and row count but different values do not
collide. This is the file-kernel input path. In-process C-ABI benchmarks
skip RSK1 entirely; see ``rattle_spark.abi``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from rattle_spark.cache import default_cache_dir, fingerprint
from rattle_spark.codec import TYPE_CODE, encode_input
from rattle_spark.types import DataType, Field, SqlValue

CODEC_VERSION = "rsk1-v1"


def columns_digest(columns: Sequence[Sequence[SqlValue]]) -> str:
    """Content hash so identical-schema, different-content fixtures do not collide."""
    hasher = hashlib.sha256()
    hasher.update(len(columns).to_bytes(4, "little"))
    for column in columns:
        hasher.update(b"\xff")
        hasher.update(len(column).to_bytes(8, "little"))
        for value in column:
            if value is None:
                hasher.update(b"\x00")
            elif isinstance(value, bool):
                hasher.update(b"\x01")
                hasher.update(b"\x01" if value else b"\x00")
            else:
                hasher.update(b"\x02")
                hasher.update(int(value).to_bytes(8, "little", signed=True))
    return hasher.hexdigest()


def builder_digest(builder: Callable[[], bytes]) -> str:
    """Fingerprint a builder, including closed-over values.

    Two builders with the same source but different captured data must not
    share a cache key. ``inspect.getsource`` alone is not enough when the
    payload lives in a closure cell.
    """
    hasher = hashlib.sha256()
    try:
        hasher.update(inspect.getsource(builder).encode())
    except (OSError, TypeError):
        code = getattr(builder, "__code__", None)
        if code is not None:
            hasher.update(code.co_code)
            hasher.update(repr(code.co_consts).encode())
        else:
            hasher.update(repr(builder).encode())
    closure = getattr(builder, "__closure__", None) or ()
    for cell in closure:
        try:
            hasher.update(repr(cell.cell_contents).encode())
        except Exception:
            hasher.update(b"?")
    return hasher.hexdigest()


def default_fixture_dir() -> Path:
    env = os.environ.get("RATTLE_SPARK_FIXTURES")
    if env:
        return Path(env)
    return default_cache_dir() / "fixtures"


@dataclass(frozen=True)
class Fixture:
    key: str
    path: Path
    payload: bytes
    cache_hit: bool
    encode_seconds: float
    nrows: int
    name: str


class FixtureCache:
    def __init__(self, root: Path | None = None):
        self.root = root or default_fixture_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    def key_for(
        self,
        name: str,
        fields: Sequence[Field],
        nrows: int,
        extra: Optional[dict] = None,
        columns: Sequence[Sequence[SqlValue]] | None = None,
        builder: Callable[[], bytes] | None = None,
    ) -> str:
        payload: dict = {
            "codec": CODEC_VERSION,
            "name": name,
            "nrows": nrows,
            "fields": [(f.name, f.dtype.value, int(f.nullable)) for f in fields],
            "extra": extra or {},
        }
        if columns is not None:
            payload["content"] = columns_digest(columns)
        elif builder is not None:
            payload["content"] = builder_digest(builder)
        return fingerprint(payload)

    def lookup(self, key: str) -> Path | None:
        path = self.root / key / "batch.rsk1"
        return path if path.is_file() else None

    def get_or_build(
        self,
        name: str,
        fields: Sequence[Field],
        columns: Sequence[Sequence[SqlValue]] | None = None,
        builder: Callable[[], bytes] | None = None,
        extra: Optional[dict] = None,
    ) -> Fixture:
        if columns is None and builder is None:
            raise ValueError("provide columns or a builder")
        nrows = extra.get("nrows") if extra else None
        if columns is not None:
            nrows = len(columns[0]) if columns else 0
        if nrows is None:
            raise ValueError("nrows is required when using a builder")
        key = self.key_for(name, fields, int(nrows), extra, columns=columns, builder=builder)
        directory = self.root / key
        path = directory / "batch.rsk1"
        meta_path = directory / "meta.json"
        if path.is_file():
            payload = path.read_bytes()
            if payload[:4] == b"RSK1":
                return Fixture(
                    key=key,
                    path=path,
                    payload=payload,
                    cache_hit=True,
                    encode_seconds=0.0,
                    nrows=int(nrows),
                    name=name,
                )
        import time

        started = time.perf_counter()
        if builder is not None:
            payload = builder()
        else:
            payload = encode_input(fields, columns)  # type: ignore[arg-type]
        elapsed = time.perf_counter() - started
        if payload[:4] != b"RSK1":
            raise ValueError("fixture builder did not produce an RSK1 batch")
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / "batch.rsk1.tmp"
        tmp.write_bytes(payload)
        tmp.replace(path)
        meta_path.write_text(
            json.dumps(
                {
                    "key": key,
                    "name": name,
                    "nrows": int(nrows),
                    "bytes": len(payload),
                    "codec": CODEC_VERSION,
                    "encode_seconds": elapsed,
                },
                indent=2,
            )
            + "\n"
        )
        return Fixture(
            key=key,
            path=path,
            payload=payload,
            cache_hit=False,
            encode_seconds=elapsed,
            nrows=int(nrows),
            name=name,
        )


def case_int32_columns(nrows: int) -> tuple[list[SqlValue], list[SqlValue]]:
    """Same generated columns as ``benchmarks/run_milestone1.py``."""
    a: list[SqlValue] = [None if i % 17 == 0 else i % 250 for i in range(nrows)]
    b: list[SqlValue] = [None if i % 19 == 0 else i % 80 for i in range(nrows)]
    return a, b


def case_int32_fields() -> tuple[Field, Field]:
    return Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)


def case_int32_fixture(cache: FixtureCache, nrows: int) -> Fixture:
    fields = case_int32_fields()
    return cache.get_or_build(
        name="case-int32-mod",
        fields=fields,
        extra={"nrows": nrows, "a_mod": 250, "b_mod": 80, "a_null": 17, "b_null": 19},
        builder=lambda: encode_input(fields, case_int32_columns(nrows)),
    )


def rsk1_header(payload: bytes) -> tuple[int, int]:
    if len(payload) < 12 or payload[:4] != b"RSK1":
        raise ValueError("not an RSK1 payload")
    import struct

    nrows, ncols = struct.unpack_from("<II", payload, 4)
    return nrows, ncols


def type_code(dtype: DataType) -> int:
    return TYPE_CODE[dtype]
