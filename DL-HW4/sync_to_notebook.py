"""Sync marked `# >>> CELL: <id>` blocks from q1_ssl_vit.py into DL-HW4.ipynb.

Usage:
    python DL-HW4/sync_to_notebook.py           # update DL-HW4.ipynb in place
    python DL-HW4/sync_to_notebook.py --dry-run # preview which cells would change
"""

import argparse
import json
import re
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK_PATH = HERE / "DL-HW4.ipynb"
SOURCE_FILES = [
    HERE / "q1_ssl_vit.py",
]

START_RE = re.compile(r"^[ \t]*# >>> CELL:\s*([A-Za-z0-9_-]+)(?:\s*\((.*?)\))?\s*$")
END_RE = re.compile(r"^[ \t]*# <<< CELL:\s*([A-Za-z0-9_-]+)\s*$")


def extract_blocks(py_path: Path) -> dict[str, tuple[str, str]]:
    """Return {cell_id: (label, dedented_code)} from a Python file."""
    blocks: dict[str, tuple[str, str]] = {}
    lines = py_path.read_text(encoding="utf-8").splitlines()

    current_id: str | None = None
    current_label = ""
    buf: list[str] = []

    for lineno, line in enumerate(lines, 1):
        m_start = START_RE.match(line)
        if m_start:
            if current_id is not None:
                raise ValueError(
                    f"{py_path.name}:{lineno}: nested CELL start before closing {current_id}"
                )
            current_id = m_start.group(1)
            current_label = m_start.group(2) or current_id
            buf = []
            continue

        m_end = END_RE.match(line)
        if m_end:
            end_id = m_end.group(1)
            if current_id is None:
                raise ValueError(
                    f"{py_path.name}:{lineno}: unexpected CELL end for {end_id}"
                )
            if end_id != current_id:
                raise ValueError(
                    f"{py_path.name}:{lineno}: expected end for {current_id}, got {end_id}"
                )
            code = textwrap.dedent("\n".join(buf)).strip("\n")
            if current_id in blocks:
                raise ValueError(
                    f"{py_path.name}:{lineno}: duplicate CELL id {current_id}"
                )
            blocks[current_id] = (current_label, code)
            current_id = None
            buf = []
            continue

        if current_id is not None:
            buf.append(line)

    if current_id is not None:
        raise ValueError(f"{py_path.name}: unclosed CELL block {current_id}")

    return blocks


def to_source_lines(code: str) -> list[str]:
    if not code:
        return []
    lines = code.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def main():
    parser = argparse.ArgumentParser(
        description="Sync q1_ssl_vit.py blocks into DL-HW4.ipynb."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which cells would change without writing.",
    )
    args = parser.parse_args()

    all_blocks: dict[str, tuple[str, str, str]] = {}
    for py_path in SOURCE_FILES:
        for cid, (label, code) in extract_blocks(py_path).items():
            if cid in all_blocks:
                raise ValueError(f"Duplicate cell id {cid} across source files")
            all_blocks[cid] = (py_path.name, label, code)

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell_by_id = {}
    for idx, c in enumerate(nb["cells"]):
        cid = c.get("metadata", {}).get("id") or c.get("id")
        if cid:
            cell_by_id[cid] = (idx, c)

    missing = [cid for cid in all_blocks if cid not in cell_by_id]
    if missing:
        raise KeyError(f"Cell IDs not found in {NOTEBOOK_PATH.name}: {missing}")

    updated = 0
    unchanged = 0
    for cid, (fname, label, code) in all_blocks.items():
        idx, cell = cell_by_id[cid]
        old_code = "".join(cell.get("source", [])).strip("\n")
        if old_code == code:
            unchanged += 1
            continue
        updated += 1
        status = "WOULD UPDATE" if args.dry_run else "UPDATED"
        print(f"[{status}] Cell {idx:3d} ({cid} - {label}) <- {fname}")
        if not args.dry_run:
            cell["source"] = to_source_lines(code)

    if not args.dry_run and updated > 0:
        NOTEBOOK_PATH.write_text(
            json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"Done: {updated} updated, {unchanged} unchanged.")


if __name__ == "__main__":
    main()
