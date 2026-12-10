"""Ensure v1_public/ never imports, loads, or references private/."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_DIR = PROJECT_ROOT / "v1_public"

FORBIDDEN_PATTERNS = (
    re.compile(r"(^|\s)(from|import)\s+private\b"),
    re.compile(r"['\"][^'\"]*[/\\]private([/\\]|['\"])"),
    re.compile(r"\bprivate_signals\b"),
)


class TestPublicIsolation(unittest.TestCase):
    def test_v1_public_has_no_private_references(self) -> None:
        checked = 0
        for path in V1_DIR.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".py", ".txt", ".md", ".yaml", ".yml", ".toml"}:
                continue
            checked += 1
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in FORBIDDEN_PATTERNS:
                match = pattern.search(content)
                self.assertIsNone(
                    match,
                    f"Forbidden private reference found in {path.relative_to(PROJECT_ROOT)}: {match.group(0) if match else ''}",
                )
        self.assertGreater(checked, 0, "Expected at least one file under v1_public/")


if __name__ == "__main__":
    unittest.main()

