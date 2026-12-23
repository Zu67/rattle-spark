"""Guardrails so a public checkout does not grow internal host or repo names."""

from __future__ import annotations

import unittest
from pathlib import Path

from rattle_core.cache import REPO_ROOT, published_path, redact_host_paths

# Implementation files that must mention the strings they strip.
_ALLOWLIST = {
    Path("rattle_core/cache.py"),
    Path("tests/test_public_release.py"),
}

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".rattle-cache",
    ".venv",
}

_TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".json",
    ".txt",
    ".yml",
    ".yaml",
    ".sh",
    ".ini",
    ".rt",
    ".antt",
    ".c",
    ".h",
}

FORBIDDEN = (
    "ReviewBot",
    "origin.cursor.com",
    "rattle-research-hq",
    "pending-box-rattle",
    "grok-bot-vm",
    "zubairtah@gmail.com",
    "/agent/",
    "/workspace/",
    "/exec-daemon/",
)


def _iter_text_files():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(REPO_ROOT)
        if rel in _ALLOWLIST:
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name not in {
            "LICENSE",
            "PINNED_COMMIT",
            "gitignore",
        }:
            continue
        yield rel, path


class PublishedPathTests(unittest.TestCase):
    def test_repo_cache_is_relative(self):
        marker = REPO_ROOT / ".rattle-cache" / "abc" / "kernel.verdict"
        self.assertEqual(published_path(marker), ".rattle-cache/abc/kernel.verdict")

    def test_workspace_and_agent_logs_are_stripped(self):
        log = (
            "error: missing field\n"
            "  --> /agent/repos/rattle-spark/.rattle-cache/deadbeef/proofs/Invariants.antt:13:13\n"
            "  --> /workspace/.rattle-cache/ext01-mutation/proofs/Lib.antt:774:22\n"
        )
        cleaned = redact_host_paths(log)
        self.assertNotIn("/agent/", cleaned)
        self.assertNotIn("/workspace/", cleaned)
        self.assertIn(".rattle-cache/deadbeef/proofs/Invariants.antt:13:13", cleaned)
        self.assertIn(".rattle-cache/ext01-mutation/proofs/Lib.antt:774:22", cleaned)

    def test_home_bazel_execroot_redacts_user(self):
        raw = "/home/ubuntu/.cache/bazel/_bazel_ubuntu/80bcd/execroot/_main"
        cleaned = redact_host_paths(raw)
        self.assertNotIn("ubuntu", cleaned)
        self.assertIn("~/.cache/bazel/_bazel_$USER/80bcd/execroot/_main", cleaned)


class PublicTreeTests(unittest.TestCase):
    def test_no_internal_host_or_private_repo_names(self):
        hits = []
        for rel, path in _iter_text_files():
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for needle in FORBIDDEN:
                if needle in text:
                    hits.append(f"{rel}: {needle}")
        self.assertEqual(hits, [], "internal references must not appear in a public tree")


if __name__ == "__main__":
    unittest.main()
