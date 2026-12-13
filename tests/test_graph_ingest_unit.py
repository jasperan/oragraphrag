"""GraphStore.ingest_buffer writes one buffer in dependency order inside one transaction.

Runs against a recording fake pool, so the order of statements and the commit/rollback
behaviour are checked without Oracle (test_graph.py covers the real database).
"""

from __future__ import annotations

import re

import oracledb
import pytest

from oragraphrag.config import Config
from oragraphrag.graph import GraphStore, GraphStoreError
from oragraphrag.ingest_records import (
    IngestEntity,
    IngestProposition,
    IngestTriple,
    IngestUnit,
)

_TABLE = re.compile(r"\b(?:FROM|INTO|UPDATE)\s+(\w+)", re.IGNORECASE)


class _Var:
    def __init__(self) -> None:
        self.value: bytes | None = None

    def getvalue(self) -> list[bytes | None]:
        return [self.value]


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def var(self, _db_type) -> _Var:
        return _Var()

    def execute(self, sql: str, **binds) -> None:
        match = _TABLE.search(sql)
        assert match, f"unexpected statement: {sql!r}"
        statement = (match.group(1), sql.lstrip().split()[0].upper())
        self._conn.statements.append(statement)
        if self._conn.fail_on == statement:
            raise oracledb.DatabaseError("simulated failure")
        out = binds.get("id")
        if isinstance(out, _Var):
            out.value = f"id{len(self._conn.statements)}".encode()

    def fetchone(self):
        return None  # nothing exists yet: every upsert takes its INSERT branch


class _Conn:
    def __init__(self, fail_on: tuple[str, str] | None = None) -> None:
        self.fail_on = fail_on
        self.statements: list[tuple[str, str]] = []
        self.events: list[str] = []

    def __enter__(self) -> _Conn:
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")


class _Pool:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    def acquire(self) -> _Conn:
        return self._conn


def _store(conn: _Conn) -> GraphStore:
    store = GraphStore(Config())
    store._pool = _Pool(conn)
    return store


def _unit() -> IngestUnit:
    def triple(s: str, p: str, o: str, axis: str) -> IngestTriple:
        return IngestTriple(subject=s, predicate=p, object=o, ontology_axis=axis, confidence=0.9)

    return IngestUnit(
        doc_id="d.md",
        section_path="s",
        span_hashes=("h1", "h2"),
        source_id="src_x",
        entities=(
            IngestEntity(name="a", kind="concept", embedding=[0.1]),
            IngestEntity(name="b", kind="concept", embedding=[0.2]),
        ),
        propositions=(
            IngestProposition(
                text="a causes b", embedding=[0.3], triples=(triple("a", "causes", "b", "causal"),)
            ),
            IngestProposition(
                text="b is a kind of a",
                embedding=[0.4],
                triples=(triple("b", "is_a", "a", "taxonomic"),),
            ),
        ),
    )


def _positions(statements: list[tuple[str, str]], table: str) -> list[int]:
    return [i for i, (name, _verb) in enumerate(statements) if name == table]


def test_buffer_is_written_entities_then_propositions_then_rels_then_ledger_in_one_commit():
    conn = _Conn()
    stats = _store(conn).ingest_buffer(_unit())

    entity, prop, rel, ledger = (
        _positions(conn.statements, t) for t in ("Entity", "Proposition", "Rel", "Ingest_Ledger")
    )
    assert (stats.entities, stats.propositions, stats.rels) == (2, 2, 2)
    assert entity and prop and rel and len(ledger) == 2  # one ledger row per span hash
    assert max(entity) < min(prop), "an edge needs both entities, so entities come first"
    assert min(prop) < min(rel), "edges are written after the proposition that supports them"
    assert max(rel) < min(ledger), "span hashes are ledgered only after every graph write"
    assert conn.events == ["commit"]


def test_failed_write_rolls_back_the_buffer_and_never_ledgers_it():
    conn = _Conn(fail_on=("Rel", "INSERT"))
    with pytest.raises(GraphStoreError):
        _store(conn).ingest_buffer(_unit())

    assert conn.events == ["rollback"]
    assert not _positions(conn.statements, "Ingest_Ledger")
