"""Verified static-PIE execution boundary: artifact checks + persistent worker.

The proved artifact is the static-PIE that ``rattle verdict -O3`` accepted.
``run_batch`` / ``eval_row`` / ``eval_tile8`` are inside that verdict. ``main``
is unconfined I/O (one-shot files, or ``--worker`` FIFOs). An unproved ``.so``
is never a substitute for that binary.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from rattle_spark.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    ARTIFACT_STATIC_PIE,
    PROOF_BOUNDARY_PIE,
    VERDICT_PROVED_PIE,
)

QUIT = b"QUIT"


class UnprovedArtifactError(ValueError):
    """Raised when a caller asks the verified harness to run an unproved artifact."""


@dataclass(frozen=True)
class VerifiedPie:
    """A static-PIE that this harness has checked is a live ``rattle verdict``."""

    binary: Path
    verdict_path: Path
    verdict_text: str
    sha256: str
    file_type: str
    proof_boundary: str = PROOF_BOUNDARY_PIE
    artifact: str = ARTIFACT_STATIC_PIE
    verdict_label: str = VERDICT_PROVED_PIE


def _file_type(path: Path) -> str:
    proc = subprocess.run(
        ["file", "-b", str(path)], capture_output=True, text=True, check=False
    )
    return (proc.stdout or proc.stderr or "").strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_shared_object(path: Path, file_type: str) -> bool:
    suffix = path.suffix.lower()
    if suffix == ".so":
        return True
    lowered = file_type.lower()
    if "shared object" in lowered and "pie executable" not in lowered:
        return True
    if ARTIFACT_SHARED_LIBRARY in lowered:
        return True
    return False


def verdict_marker_path(binary: Path) -> Path:
    return binary.parent / "kernel.verdict"


def require_verified_pie(
    binary: Path | str,
    *,
    verdict_path: Path | str | None = None,
    require_live_rattle: bool = True,
) -> VerifiedPie:
    """Refuse unproved ``.so`` files and any binary without a verdict marker.

    ``require_live_rattle=True`` (default) also demands that the marker names
    ``rattle verdict``. Tests may pass a synthetic marker that still contains
    that phrase; they must not pass a ``.so``.
    """
    path = Path(binary)
    if not path.is_file():
        raise UnprovedArtifactError(f"verified PIE is not a file: {path}")
    kind = _file_type(path)
    if _looks_like_shared_object(path, kind):
        raise UnprovedArtifactError(
            "refusing unproved .so artifact: this harness times only a "
            f"`rattle verdict -O3` static-PIE (got {path} [{kind}]). "
            "Never substitute .so timings for verified-executable performance."
        )
    marker = Path(verdict_path) if verdict_path is not None else verdict_marker_path(path)
    if not marker.is_file():
        raise UnprovedArtifactError(
            f"refusing unproved binary {path}: missing verdict marker {marker}. "
            "A proved cache hit requires kernel.verdict from `rattle verdict -O3`."
        )
    text = marker.read_text()
    if require_live_rattle and "rattle verdict" not in text.lower() and "verdict" not in text.lower():
        raise UnprovedArtifactError(
            f"refusing {path}: {marker} does not record a Rattle verdict "
            f"(first 200 chars: {text[:200]!r})"
        )
    if require_live_rattle and "unproved" in text.lower() and "rattle verdict" not in text.lower():
        raise UnprovedArtifactError(
            f"refusing {path}: verdict marker is labeled unproved ({text[:200]!r})"
        )
    mode = path.stat().st_mode
    if not (mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)):
        raise UnprovedArtifactError(f"verified PIE is not executable: {path}")
    return VerifiedPie(
        binary=path.resolve(),
        verdict_path=marker.resolve(),
        verdict_text=text,
        sha256=_sha256(path),
        file_type=kind,
    )


ONESHOT_TIMING_BOUNDARY = (
    "F-109 shared one-shot file-I/O timer: stale-output unlink and input write "
    "before t0; timed region = t0 -> subprocess '<binary> <in.rsk1> <out.rso1>' "
    "-> read output file -> t1; output recording/decode/reference diff after t1"
)


def run_fileio_oneshot(
    binary: Path | str,
    src: Path,
    dst: Path,
    payload: bytes,
) -> tuple[int, bytes, float]:
    """The one shared one-shot timer for C, LLVM-proxy and verified-PIE binaries.

    Boundary (F-109 / EXT-13), identical for every engine:
      * before t0: write ``payload`` to ``src`` and unlink any stale ``dst``;
      * timed:     fork/exec ``binary src dst``, wait, read ``dst`` back;
      * after t1:  caller records/decodes/diffs the output (F-090 checks).
    Returns ``(exit_code, output_bytes, t1 - t0)``; output is ``b""`` if the
    binary wrote no output file.
    """
    src = Path(src)
    dst = Path(dst)
    src.write_bytes(payload)
    # F-090: never let an earlier run's output stand in for this one.
    try:
        dst.unlink()
    except FileNotFoundError:
        pass
    started = time.perf_counter()
    proc = subprocess.run(
        [str(binary), str(src), str(dst)],
        capture_output=True,
    )
    try:
        encoded = dst.read_bytes()
    except FileNotFoundError:
        encoded = b""
    elapsed = time.perf_counter() - started
    return proc.returncode, encoded, elapsed


def run_oneshot(
    pie: VerifiedPie,
    payload: bytes,
    *,
    work: Path | None = None,
) -> tuple[int, bytes, float]:
    """Fork/exec one RSK1 batch on a verified PIE via the shared one-shot timer."""
    cleanup = None
    root = work
    if root is None:
        cleanup = tempfile.TemporaryDirectory()
        root = Path(cleanup.name)
    try:
        return run_fileio_oneshot(pie.binary, root / "in.rsk1", root / "out.rso1", payload)
    finally:
        if cleanup is not None:
            cleanup.cleanup()


@dataclass
class WorkerTimes:
    """Host-side split of one persistent-worker round-trip.

    ``wall_s`` = ``ipc_s`` = t1 - t0, the FIFO round trip including reading the
    reply (F-110). ``decode_s`` is the structural RSO1 validation measured
    *after* t1, so it is reported separately and is not part of ``wall_s``.
    """

    wall_s: float
    encode_s: float
    ipc_s: float
    decode_s: float

    @property
    def ipc_plus_encode_s(self) -> float:
        return self.encode_s + self.ipc_s + self.decode_s

    @property
    def total_s(self) -> float:
        """``encode_s + ipc_s + decode_s`` (host encode + FIFO + host decode)."""
        return self.encode_s + self.ipc_s + self.decode_s


@dataclass
class VerifiedWorker:
    """Persistent ``--worker`` loop over two FIFOs.

    Host writes one RSK1 blob and closes the request FIFO; the proved
    ``main`` ``std::fs::read``s it (EOF-delimited), calls ``run_batch``,
    and ``std::fs::write``s the RSO1 to the response FIFO. No per-batch
    ``fork/exec``. ``run_batch`` is still the proved kernel.
    """

    pie: VerifiedPie
    proc: subprocess.Popen
    req_fifo: Path
    resp_fifo: Path
    work: Path
    _cleanup: Optional[tempfile.TemporaryDirectory] = field(default=None, repr=False)

    @classmethod
    def start(cls, pie: VerifiedPie, work: Path | None = None) -> "VerifiedWorker":
        cleanup = None
        root = work
        if root is None:
            cleanup = tempfile.TemporaryDirectory(prefix="rattle-worker-")
            root = Path(cleanup.name)
        req = root / "req.fifo"
        resp = root / "resp.fifo"
        for fifo in (req, resp):
            if fifo.exists():
                fifo.unlink()
            os.mkfifo(fifo, 0o600)
        proc = subprocess.Popen(
            [str(pie.binary), "--worker", str(req), str(resp)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Give the worker a moment to block in fs::read on the request FIFO.
        time.sleep(0.01)
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", "replace")
            raise RuntimeError(
                f"verified worker exited immediately (code {proc.returncode}): {err[-2000:]}"
            )
        return cls(
            pie=pie,
            proc=proc,
            req_fifo=req,
            resp_fifo=resp,
            work=root,
            _cleanup=cleanup,
        )

    def run_batch(self, payload: bytes) -> tuple[bytes, WorkerTimes]:
        if self.proc.poll() is not None:
            raise RuntimeError(
                f"verified worker died (code {self.proc.returncode}) before run_batch"
            )
        encode_s = 0.0  # payload is already RSK1; host encoding is outside.
        t0 = time.perf_counter()
        # Open request for write; worker is blocked in fs::read.
        fd = os.open(self.req_fifo, os.O_WRONLY)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        resp_fd = os.open(self.resp_fifo, os.O_RDONLY)
        chunks: list[bytes] = []
        try:
            while True:
                piece = os.read(resp_fd, 1 << 20)
                if not piece:
                    break
                chunks.append(piece)
        finally:
            os.close(resp_fd)
        t1 = time.perf_counter()
        encoded = b"".join(chunks)
        decode_started = time.perf_counter()
        # F-090: a reply is accepted only if it is a complete, well-formed RSO1
        # for this request (exact length, header, full decode). A header-only
        # or truncated reply is rejected here; semantic equality against the
        # independent reference is checked by the harness outside timing.
        try:
            validate_rso1_reply(payload, encoded)
        except ReplyValidationError as exc:
            raise RuntimeError(
                f"verified worker returned an invalid RSO1 reply: {exc} "
                f"({len(encoded)} bytes, head={encoded[:16]!r}, "
                f"worker_alive={self.proc.poll() is None})"
            ) from exc
        decode_s = time.perf_counter() - decode_started
        return encoded, WorkerTimes(
            wall_s=t1 - t0,
            encode_s=encode_s,
            ipc_s=t1 - t0,  # F-110: decode_s is outside [t0, t1]
            decode_s=decode_s,
        )

    def eval_batch(
        self,
        fields: Sequence[Any],
        columns: Sequence[Any],
    ) -> tuple[int, Any, list, WorkerTimes]:
        """Row-list path: ``encode_input`` → FIFO ``run_batch`` → ``decode_output``.

        Timing: ``encode_s`` is list encode, ``ipc_s`` is F-110 ``t1-t0``,
        ``decode_s`` is list decode (validation stays inside ``run_batch``).
        """
        from rattle_core.codec import decode_output, encode_input

        started = time.perf_counter()
        payload = encode_input(fields, columns)
        encode_s = time.perf_counter() - started
        encoded, ipc_times = self.run_batch(payload)
        started = time.perf_counter()
        status, dtype, values = decode_output(encoded)
        decode_s = time.perf_counter() - started
        return status, dtype, list(values), WorkerTimes(
            wall_s=ipc_times.wall_s,
            encode_s=encode_s,
            ipc_s=ipc_times.ipc_s,
            decode_s=decode_s,
        )

    def eval_batch_numpy(
        self,
        fields: Sequence[Any],
        columns: Sequence[Any],
        nulls: Optional[Sequence[Any]] = None,
    ) -> tuple[int, Any, Any, Any, WorkerTimes]:
        """Columnar NumPy path: ``encode_input_numpy`` → FIFO → ``decode_output_numpy``.

        Returns ``(status, dtype, values, nulls, times)`` where ``values`` /
        ``nulls`` are 1-d NumPy arrays (read-only views) and ``times`` has
        ``encode_s``, ``ipc_s``, ``decode_s``, ``total_s``.
        """
        from rattle_core.codec import decode_output_numpy, encode_input_numpy

        started = time.perf_counter()
        payload = encode_input_numpy(fields, columns, nulls)
        encode_s = time.perf_counter() - started
        encoded, ipc_times = self.run_batch(payload)
        started = time.perf_counter()
        status, dtype, values, null_mask = decode_output_numpy(encoded)
        decode_s = time.perf_counter() - started
        return status, dtype, values, null_mask, WorkerTimes(
            wall_s=ipc_times.wall_s,
            encode_s=encode_s,
            ipc_s=ipc_times.ipc_s,
            decode_s=decode_s,
        )

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                fd = os.open(self.req_fifo, os.O_WRONLY)
                try:
                    os.write(fd, QUIT)
                finally:
                    os.close(fd)
            except OSError:
                self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        if self._cleanup is not None:
            self._cleanup.cleanup()
            self._cleanup = None

    def __enter__(self) -> "VerifiedWorker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ReplyValidationError(ValueError):
    """A worker/one-shot reply is not a complete RSO1 batch for its request."""


_WIDTH = {1: 4, 2: 8, 3: 1}


def request_nrows(payload: bytes) -> int:
    if len(payload) < 12 or payload[:4] != b"RSK1":
        raise ReplyValidationError("request is not RSK1")
    return int.from_bytes(payload[4:8], "little")


def validate_rso1_reply(request: bytes, reply: bytes) -> dict:
    """Structurally validate a complete RSO1 reply for the request.

    Checks magic, status, and the exact byte length implied by the request
    row count and the output type, then fully decodes validity + values.
    """
    nrows = request_nrows(request)
    if len(reply) < 12 or reply[:4] != b"RSO1":
        raise ReplyValidationError(f"missing RSO1 header ({len(reply)} bytes)")
    status = int.from_bytes(reply[4:8], "little")
    out_rows = int.from_bytes(reply[8:12], "little")
    if status == 1:
        if len(reply) != 12 or out_rows != 0:
            raise ReplyValidationError("malformed overflow reply")
        return {"status": 1, "nrows": 0, "overflow": True}
    if status != 0:
        raise ReplyValidationError(f"unknown RSO1 status {status}")
    if out_rows != nrows:
        raise ReplyValidationError(f"row count {out_rows} != request {nrows}")
    if len(reply) < 13:
        raise ReplyValidationError("truncated RSO1: no output type byte")
    width = _WIDTH.get(reply[12])
    if width is None:
        raise ReplyValidationError(f"unknown output type {reply[12]}")
    vlen = (nrows + 7) // 8
    expected = 13 + vlen + nrows * width
    if len(reply) != expected:
        raise ReplyValidationError(f"RSO1 length {len(reply)} != expected {expected}")
    from rattle_spark.codec import decode_output

    decode_output(reply)  # full decode; raises on malformed bodies
    return {"status": 0, "nrows": nrows, "overflow": False}

