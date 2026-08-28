"""Compile Python files without importing optional ML dependencies."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    paths = sorted(
        path for path in ROOT.rglob("*.py") if "__pycache__" not in path.parts
    )
    for path in paths:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    print(f"Validated {len(paths)} Python files")


if __name__ == "__main__":
    main()
