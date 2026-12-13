"""Module-boundary checks: every SQL statement lives behind GraphStore in graph.py."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "oragraphrag"

# Private connection handles of GraphStore. Only graph.py may touch them, except for the
# two consumers below, which borrow the store's pool instead of opening their own.
_HANDLES = {"_conn", "_pool"}
_HANDLE_BORROWERS = {
    "embed_backends.py": "OracleEmbedBackend runs VECTOR_EMBEDDING on the store's pool",
    "memory.py": "MemoryLayer hands the store's pool to oracleagentmemory",
}


def _parsed_modules() -> dict[str, ast.AST]:
    return {
        str(path.relative_to(SRC)): ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for path in sorted(SRC.rglob("*.py"))
    }


def _imports_oracledb(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        if any(name == "oracledb" or name.startswith("oracledb.") for name in names):
            lines.append(node.lineno)
    return lines


def _borrowed_handles(tree: ast.AST) -> list[int]:
    """Lines that read `<anything but self>._conn` or `._pool`."""
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr in _HANDLES
        and not (isinstance(node.value, ast.Name) and node.value.id == "self")
    ]


def test_only_graph_py_imports_oracledb():
    offenders = [
        f"{name}:{line}"
        for name, tree in _parsed_modules().items()
        if name != "graph.py"
        for line in _imports_oracledb(tree)
    ]
    assert not offenders, (
        "graph.py owns every oracledb call; other modules take and return plain Python "
        f"types and go through GraphStore methods: {offenders}"
    )


def test_only_known_modules_borrow_the_store_connection():
    offenders = [
        f"{name}:{line}"
        for name, tree in _parsed_modules().items()
        if name != "graph.py" and name not in _HANDLE_BORROWERS
        for line in _borrowed_handles(tree)
    ]
    assert not offenders, (
        f"GraphStore._conn/_pool are private to graph.py (borrowers: {sorted(_HANDLE_BORROWERS)}); "
        f"add a GraphStore method instead: {offenders}"
    )


def test_boundary_scans_still_see_what_they_guard():
    """If graph.py stopped importing oracledb or a borrower stopped borrowing, scans go blind."""
    modules = _parsed_modules()
    assert _imports_oracledb(modules["graph.py"])
    for name in _HANDLE_BORROWERS:
        assert _borrowed_handles(modules[name]), (
            f"{name} no longer borrows the store's connection: drop it from _HANDLE_BORROWERS"
        )
