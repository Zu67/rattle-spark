"""Structured frontend errors. Never silently substitute another language's semantics."""

from __future__ import annotations

from typing import Optional


class UnsupportedLanguageFeatureError(Exception):
    """The source uses a construct outside the supported subset."""

    def __init__(
        self,
        language: str,
        feature: str,
        reason: str,
        source: Optional[str] = None,
    ) -> None:
        self.language = language
        self.feature = feature
        self.reason = reason
        self.source = source
        msg = f"{language}: unsupported feature {feature!r}: {reason}"
        if source:
            msg = f"{msg} (at {source})"
        super().__init__(msg)


class SemanticsError(Exception):
    """Width, overflow, or nullability does not match the language's model."""

    def __init__(
        self,
        language: str,
        feature: str,
        reason: str,
        source: Optional[str] = None,
    ) -> None:
        self.language = language
        self.feature = feature
        self.reason = reason
        self.source = source
        msg = f"{language}: semantics error {feature!r}: {reason}"
        if source:
            msg = f"{msg} (at {source})"
        super().__init__(msg)
