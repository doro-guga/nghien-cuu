"""Check active Python syntax, clean notebook copies and reference checksums."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from tepvote.reporting import verify_reference

    sources = list((root / "src").rglob("*.py")) + list((root / "scripts").glob("*.py")) + list((root / "tests").glob("*.py"))
    for path in sources:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    notebooks = list((root / "notebooks").glob("*.ipynb")) + list((root / "archive").rglob("*.ipynb"))
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf-8-sig"))
        for cell in notebook["cells"]:
            if cell.get("outputs") or cell.get("execution_count") is not None:
                raise ValueError(f"Notebook contains execution state: {path.relative_to(root)}")
    print(json.dumps({"python_sources_parsed": len(sources), "clean_notebooks": len(notebooks),
                      "reference": verify_reference(root / "results/reference")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
