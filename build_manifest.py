"""Build the SHA-256 inventory for the public revision 5 archive."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "MANIFEST.sha256"
EXCLUDED_PARTS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv"}
EXCLUDED_NAMES = {"MANIFEST.sha256", ".DS_Store"}


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return (
        path.is_file()
        and not EXCLUDED_PARTS.intersection(relative.parts)
        and path.name not in EXCLUDED_NAMES
        and path.suffix not in {".pyc", ".tmp"}
    )


def main() -> None:
    lines = []
    for path in sorted(path for path in ROOT.rglob("*") if included(path)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  ./{path.relative_to(ROOT).as_posix()}")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
