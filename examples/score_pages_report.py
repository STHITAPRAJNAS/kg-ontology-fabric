"""Generate a zero-LLM page scoring CSV report for a registered tenant/KB."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from enterprise_kg_fabric.cli import main as cli_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    return cli_main(["score-pages", *args])


if __name__ == "__main__":
    raise SystemExit(main())
