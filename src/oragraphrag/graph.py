"""Oracle AI Database property-graph + vector store. The only module that talks to the DB."""

from __future__ import annotations

import array
import json
import re
from collections.abc import Iterable, Iterator
from importlib.resources import files
from typing import Any

import oracledb
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from oragraphrag.axes import AXIS_DESCRIPTIONS
from oragraphrag.config import Config
from oragraphrag.ingest_records import IngestUnit, IngestWriteStats

# Cap support_propositions to avoid unbounded JSON growth per edge under
# repeated assertions of the same triple. Keep the most-recent N hex ids.
_MAX_SUPPORT_PROPS = 100

# Oracle error codes that mean "drop target is missing" and are safe to
# suppress during init_db(rebuild=True). Anything else must surface.
_DROP_OK_ERROR_CODES = {942, 1418, 4043, 42421, 65042}
# ORA-00942: table or view does not exist
# ORA-01418: specified index does not exist
# ORA-04043: object does not exist
# ORA-42421: property graph does not exist
# ORA-65042: graph does not exist (alt code seen in some 23ai releases)


_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_$#]{0,127}")

_APP_USER_GRANTS = (
    "CONNECT",
    "RESOURCE",
    "CREATE VIEW",
    "CREATE PROPERTY GRAPH",
    "CREATE MINING MODEL",
)


def sql_identifier(name: str) -> str:
    """Return `name` if it is a plain Oracle identifier, for the places SQL takes no bind."""
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(f"not a valid Oracle identifier: {name!r}")
    return name


DatabaseError = oracledb.DatabaseError

_VECTOR_ORGANIZATION = {"ivf": "NEIGHBOR PARTITIONS", "hnsw": "INMEMORY NEIGHBOR GRAPH"}
# ORA-51962: the vector memory area is out of space; ORA-04033: it cannot grow.
_NO_VECTOR_MEMORY = {51962, 4033}


class GraphStoreError(RuntimeError):
    """Store-level error raised when a graph write unit cannot be completed."""


def _is_drop_target_missing(e: oracledb.DatabaseError) -> bool:
    """True iff a DROP DDL failed because the target object does not exist."""
    try:
        return e.args[0].code in _DROP_OK_ERROR_CODES
    except (AttributeError, IndexError):
        return False


def _vec(values: list[float]) -> array.array:
    """Encode a Python list as the FLOAT32 array oracledb needs for VECTOR binds."""
    return array.array("f", values)


class GraphStore:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._pool: oracledb.ConnectionPool | None = None

    def connect(self) -> None:
        if self._pool is not None:
            return
        ora = self.cfg.oracle
        if not ora.password:
            raise GraphStoreError(
                "no Oracle password configured: run ./install.sh, or set OGR__ORACLE__PASSWORD"
            )
        pool = None
        try:
            pool = oracledb.create_pool(
                user=ora.username,
                password=ora.password,
                dsn=ora.dsn,
                min=ora.pool_min,
                max=ora.pool_max,
                increment=1,
            )
            with pool.acquire():
                pass
        except oracledb.Error as e:
            if pool is not None:
                pool.close(force=True)
            raise GraphStoreError(f"cannot connect to {ora.username}@{ora.dsn}: {e}") from e
        self._pool = pool

    def provision_user(self, admin_password: str, *, admin_user: str = "SYSTEM") -> bool:
        """Create the application user, or reset its password. Returns True if created."""
        user = sql_identifier(self.cfg.oracle.username).upper()
        password = self.cfg.oracle.password
        if not password or '"' in password:
            raise GraphStoreError("the application password is empty or contains a double quote")
        try:
            with (
                oracledb.connect(
                    user=admin_user, password=admin_password, dsn=self.cfg.oracle.dsn
                ) as c,
                c.cursor() as cur,
            ):
                cur.execute("SELECT 1 FROM all_users WHERE username = :u", u=user)
                created = cur.fetchone() is None
                # Resetting a password to its current value is an error (ORA-28007).
                if created or not self._can_log_in():
                    verb = "CREATE" if created else "ALTER"
                    cur.execute(f'{verb} USER {user} IDENTIFIED BY "{password}"')
                cur.execute(f"GRANT {', '.join(_APP_USER_GRANTS)} TO {user}")
                cur.execute(
                    "SELECT property_value FROM database_properties "
                    "WHERE property_name = 'DEFAULT_PERMANENT_TABLESPACE'"
                )
                tablespace = sql_identifier(cur.fetchone()[0])
                cur.execute(f"ALTER USER {user} QUOTA UNLIMITED ON {tablespace}")
                return created
        except oracledb.Error as e:
            raise GraphStoreError(f"could not provision {user}: {e}") from e

    def _can_log_in(self) -> bool:
        ora = self.cfg.oracle
        try:
            oracledb.connect(user=ora.username, password=ora.password, dsn=ora.dsn).close()
        except oracledb.DatabaseError:
            return False
        return True

    def embedding_models(self) -> list[str]:
        """Names of the ONNX embedding models this user can call."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                "SELECT model_name FROM all_mining_models "
                "WHERE mining_function = 'EMBEDDING' ORDER BY model_name"
            )
            return [r[0] for r in cur.fetchall()]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close(force=True)
            self._pool = None

    def _conn(self):
        assert self._pool is not None, "call connect() first"
        return self._pool.acquire()

    # ---------- DDL ----------

    def init_db(self, *, rebuild: bool, axis_vectors: dict[str, list[float]]) -> str:
        """Create the schema. Returns the kind of vector index built, `hnsw` or `ivf`."""
        index = self.cfg.oracle.vector_index
        dim = self.cfg.embeddings.dim
        schema_sql = (
            files("oragraphrag.sql")
            .joinpath("schema.sql")
            .read_text()
            .replace(":dim", str(dim))
        )
        with self._conn() as c, c.cursor() as cur:
            try:
                if rebuild:
                    # Vector indexes go first, so artifacts of a half-finished run
                    # cannot block the rebuild. The _hnsw_ names are from 0.1.
                    drop_stmts = [
                        "DROP INDEX entity_emb_ix",
                        "DROP INDEX prop_emb_ix",
                        "DROP INDEX entity_emb_hnsw_ix",
                        "DROP INDEX prop_emb_hnsw_ix",
                        "DROP INDEX entity_name_uq",
                        "DROP INDEX entity_source_ix",
                        "DROP INDEX prop_source_ix",
                        "DROP INDEX rel_source_ix",
                        "DROP PROPERTY GRAPH oragraph",
                        "DROP TABLE Mentions PURGE",
                        "DROP TABLE Rel PURGE",
                        "DROP TABLE Proposition PURGE",
                        "DROP TABLE Passage PURGE",
                        "DROP TABLE Entity PURGE",
                        "DROP TABLE Ontology_Axis PURGE",
                        "DROP TABLE Ingest_Ledger PURGE",
                        "DROP TABLE Ingest_Source PURGE",
                    ]
                    for stmt in drop_stmts:
                        try:
                            cur.execute(stmt)
                        except oracledb.DatabaseError as e:
                            if not _is_drop_target_missing(e):
                                raise
                for stmt in self._split_sql(schema_sql):
                    index = self._create(cur, stmt, index)
                for name, vec in axis_vectors.items():
                    cur.execute(
                        "INSERT INTO Ontology_Axis (name, description, axis_embedding) "
                        "VALUES (:n, :d, :v)",
                        n=name,
                        d=AXIS_DESCRIPTIONS.get(name, name),
                        v=_vec(vec),
                    )
                c.commit()
                return index
            except oracledb.DatabaseError as e:
                c.rollback()
                code = getattr(e.args[0], "code", None) if e.args else None
                if code == 955 and not rebuild:
                    raise GraphStoreError(
                        "the schema already exists; `init-db --rebuild` deletes it and starts over"
                    ) from e
                raise GraphStoreError(f"could not create the schema: {e}") from e
            except Exception:
                c.rollback()
                raise

    @staticmethod
    def _create(cur, stmt: str, index: str) -> str:
        """Run one schema statement. An HNSW index that does not fit is built as IVF."""
        try:
            cur.execute(stmt.replace(":vector_organization", _VECTOR_ORGANIZATION[index]))
        except oracledb.DatabaseError as e:
            code = getattr(e.args[0], "code", None) if e.args else None
            if index != "hnsw" or code not in _NO_VECTOR_MEMORY:
                raise
            index = "ivf"
            cur.execute(stmt.replace(":vector_organization", _VECTOR_ORGANIZATION[index]))
        return index

    @staticmethod
    def _split_sql(text: str) -> list[str]:
        """Split a multi-statement SQL script on `;`.

        Treats `CREATE PROPERTY GRAPH ... ;` as a single statement so the trailing
        semicolon inside the body (after the closing paren) is the terminator.
        """
        out: list[str] = []
        buf: list[str] = []
        in_block = False
        for raw_line in text.splitlines():
            line = raw_line
            stripped_lower = line.strip().lower()
            # Skip blank lines and SQL line comments outside of any statement
            if not buf and (not stripped_lower or stripped_lower.startswith("--")):
                continue
            if not in_block and stripped_lower.startswith("create property graph"):
                in_block = True
            buf.append(line)
            stripped = line.rstrip()
            if stripped.endswith(";"):
                stmt = "\n".join(buf).rstrip()
                # Drop trailing semicolon — cx_Oracle/oracledb doesn't want it.
                if stmt.endswith(";"):
                    stmt = stmt[:-1].rstrip()
                if stmt:
                    out.append(stmt)
                buf = []
                in_block = False
        tail = "\n".join(buf).strip()
        if tail:
            out.append(tail.rstrip(";").rstrip())
        return [s for s in out if s]

    def axis_vectors(self) -> dict[str, list[float]]:
        """The ontology axis vectors stored by `init_db`."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute("SELECT name, axis_embedding FROM Ontology_Axis")
            return {name: list(vec) for name, vec in cur.fetchall()}

    def list_tables(self) -> list[str]:
        with self._conn() as c, c.cursor() as cur:
            cur.execute("SELECT table_name FROM user_tables")
            return [r[0] for r in cur.fetchall()]

    def list_property_graphs(self) -> list[str]:
        with self._conn() as c, c.cursor() as cur:
            cur.execute("SELECT graph_name FROM user_property_graphs")
            return [r[0] for r in cur.fetchall()]

    # ---------- Entity ops ----------

    def upsert_entity(
        self,
        *,
        name: str,
        kind: str,
        embedding: list[float],
        source_id: str = "default",
    ) -> bytes:
        with self._conn() as c, c.cursor() as cur:
            try:
                eid = self._upsert_entity(
                    cur,
                    name=name,
                    kind=kind,
                    embedding=embedding,
                    source_id=source_id,
                )
                c.commit()
                return eid
            except Exception:
                c.rollback()
                raise

    def _upsert_entity(
        self,
        cur,
        *,
        name: str,
        kind: str,
        embedding: list[float],
        source_id: str,
    ) -> bytes:
        cur.execute("SELECT id FROM Entity WHERE LOWER(name) = LOWER(:n)", n=name)
        row = cur.fetchone()
        if row:
            eid = row[0]
            cur.execute(
                "UPDATE Entity SET mention_count = mention_count + 1, "
                "embedding = :v, source_id = :sid WHERE id = :id",
                v=_vec(embedding),
                sid=source_id,
                id=eid,
            )
            return eid

        out_id = cur.var(oracledb.DB_TYPE_RAW)
        cur.execute(
            "INSERT INTO Entity (name, kind, embedding, source_id) "
            "VALUES (:n, :k, :v, :sid) RETURNING id INTO :id",
            n=name,
            k=kind,
            v=_vec(embedding),
            sid=source_id,
            id=out_id,
        )
        return out_id.getvalue()[0]

    def upsert_proposition(
        self,
        *,
        text: str,
        source_doc: str,
        source_span: str,
        embedding: list[float],
        source_id: str = "default",
    ) -> bytes:
        with self._conn() as c, c.cursor() as cur:
            try:
                pid = self._upsert_proposition(
                    cur,
                    text=text,
                    source_doc=source_doc,
                    source_span=source_span,
                    embedding=embedding,
                    source_id=source_id,
                )
                c.commit()
                return pid
            except Exception:
                c.rollback()
                raise

    def _upsert_proposition(
        self,
        cur,
        *,
        text: str,
        source_doc: str,
        source_span: str,
        embedding: list[float],
        source_id: str,
        passage_id: bytes | None = None,
    ) -> bytes:
        out_id = cur.var(oracledb.DB_TYPE_RAW)
        cur.execute(
            "INSERT INTO Proposition "
            "(text, source_doc, source_span, embedding, source_id, passage_id) "
            "VALUES (:t, :d, :s, :v, :sid, :passage) RETURNING id INTO :id",
            t=text,
            d=source_doc,
            s=source_span,
            v=_vec(embedding),
            sid=source_id,
            passage=passage_id,
            id=out_id,
        )
        return out_id.getvalue()[0]

    @retry(
        retry=retry_if_exception_type(oracledb.IntegrityError),
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(multiplier=0.05, max=0.5),
        reraise=True,
    )
    def upsert_rel(
        self,
        src_id: bytes,
        dst_id: bytes,
        *,
        predicate: str,
        ontology_axis: str,
        base_weight: float,
        support_prop_id: bytes,
        source_id: str = "default",
    ) -> None:
        """Insert or update a REL row keyed on (src_id, dst_id, predicate)."""
        with self._conn() as c, c.cursor() as cur:
            try:
                self._upsert_rel(
                    cur,
                    src_id,
                    dst_id,
                    predicate=predicate,
                    ontology_axis=ontology_axis,
                    base_weight=base_weight,
                    support_prop_id=support_prop_id,
                    source_id=source_id,
                )
                c.commit()
            except Exception:
                c.rollback()
                raise

    def _upsert_rel(
        self,
        cur,
        src_id: bytes,
        dst_id: bytes,
        *,
        predicate: str,
        ontology_axis: str,
        base_weight: float,
        support_prop_id: bytes,
        source_id: str,
    ) -> None:
        """Insert or update a REL row inside the caller's transaction.

        Concurrency model: SELECT ... FOR UPDATE serializes concurrent writers
        on the same (src, dst, predicate) triple inside the transaction. The
        unique constraint rel_triple_uq gates the no-row INSERT race; on
        IntegrityError (another writer inserted between our SELECT-no-row and
        our INSERT) the @retry decorator restarts the whole method from a
        fresh SELECT, where the row will now be found and updated instead.

        We do a SELECT-then-INSERT/UPDATE in Python rather than a MERGE so we
        can mutate the JSON arrays (support_propositions, support_axis_counts)
        without depending on JSON_ARRAY_APPEND / JSON_TABLE functions that are
        not uniformly available across 23ai builds. The most-frequent-axis
        resolution logic is implemented here in Python so it lives in one place
        and is testable: if axes disagree, the most-frequent axis wins; ties
        broken by most-recent.
        """
        sp_hex = support_prop_id.hex()
        # FOR UPDATE serializes concurrent writers on the same triple.
        # On a fresh row, the unique index gates the INSERT race.
        cur.execute(
            """
            SELECT id, base_weight, support_propositions, support_axis_counts,
                   ontology_axis
            FROM Rel
            WHERE src_id = :s AND dst_id = :d AND predicate = :p
            FOR UPDATE
            """,
            s=src_id,
            d=dst_id,
            p=predicate,
        )
        row = cur.fetchone()

        if row is None:
            # No existing row. INSERT may race with another writer; the
            # unique constraint surfaces that as IntegrityError, the
            # retry decorator restarts from the SELECT.
            cur.execute(
                """
                INSERT INTO Rel (
                    src_id, dst_id, predicate, ontology_axis, base_weight,
                    support_propositions, support_axis_counts, source_id
                ) VALUES (
                    :s, :d, :p, :a, :bw,
                    :props, :counts, :sid
                )
                """,
                s=src_id,
                d=dst_id,
                p=predicate,
                a=ontology_axis,
                bw=base_weight,
                props=json.dumps([sp_hex]),
                counts=json.dumps({ontology_axis: 1}),
                sid=source_id,
            )
            return

        _, old_bw, old_props_lob, old_counts_lob, _old_axis = row
        support_props: list[str] = self._read_json(old_props_lob) or []
        axis_counts: dict[str, int] = self._read_json(old_counts_lob) or {}

        # Append proposition id without unbounded growth: de-dup and
        # cap at _MAX_SUPPORT_PROPS most-recent ids.
        if sp_hex not in support_props:
            support_props.append(sp_hex)
            if len(support_props) > _MAX_SUPPORT_PROPS:
                support_props = support_props[-_MAX_SUPPORT_PROPS:]

        axis_counts[ontology_axis] = int(axis_counts.get(ontology_axis, 0)) + 1

        # Most-frequent axis wins; ties broken by current-call assertion.
        best_axis = ontology_axis
        best_count = axis_counts[ontology_axis]
        for k, v in axis_counts.items():
            if int(v) > best_count:
                best_axis = k
                best_count = int(v)

        new_bw = (float(old_bw) + float(base_weight)) / 2.0

        cur.execute(
            """
            UPDATE Rel SET
                base_weight = :bw,
                ontology_axis = :a,
                support_propositions = :props,
                support_axis_counts = :counts,
                source_id = :sid,
                last_seen_at = SYSTIMESTAMP
            WHERE src_id = :s AND dst_id = :d AND predicate = :p
            """,
            bw=new_bw,
            a=best_axis,
            props=json.dumps(support_props),
            counts=json.dumps({k: int(v) for k, v in axis_counts.items()}),
            sid=source_id,
            s=src_id,
            d=dst_id,
            p=predicate,
        )

    def ingest_buffer(self, unit: IngestUnit) -> IngestWriteStats:
        """Write graph rows and ledger hashes for one extracted buffer atomically."""
        try:
            return self._ingest_buffer_once(unit)
        except oracledb.DatabaseError as e:
            raise GraphStoreError(f"failed to ingest buffer atomically: {e}") from e

    @retry(
        retry=retry_if_exception_type(oracledb.IntegrityError),
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(multiplier=0.05, max=0.5),
        reraise=True,
    )
    def _ingest_buffer_once(self, unit: IngestUnit) -> IngestWriteStats:
        with self._conn() as c, c.cursor() as cur:
            try:
                if unit.buffer_hash:
                    # An overlap hash can bring back a buffer that is already stored.
                    self._forget(
                        cur,
                        "SELECT id FROM Passage WHERE source_id = :sid AND buffer_hash = :h",
                        sid=unit.source_id,
                        h=unit.buffer_hash,
                    )
                entity_ids: dict[str, bytes] = {}
                for entity in unit.entities:
                    entity_ids[entity.name] = self._upsert_entity(
                        cur,
                        name=entity.name,
                        kind=entity.kind,
                        embedding=entity.embedding,
                        source_id=unit.source_id,
                    )

                passage_id = None
                if unit.text and unit.propositions:
                    out_id = cur.var(oracledb.DB_TYPE_RAW)
                    cur.execute(
                        "INSERT INTO Passage (text, doc_id, buffer_hash, span_hashes, source_id) "
                        "VALUES (:t, :d, :h, :spans, :sid) RETURNING id INTO :id",
                        t=unit.text,
                        d=unit.doc_id,
                        h=unit.buffer_hash,
                        spans=json.dumps(unit.span_hashes),
                        sid=unit.source_id,
                        id=out_id,
                    )
                    passage_id = out_id.getvalue()[0]

                rels = 0
                for prop in unit.propositions:
                    pid = self._upsert_proposition(
                        cur,
                        text=prop.text,
                        source_doc=unit.doc_id,
                        source_span=unit.section_path,
                        embedding=prop.embedding,
                        source_id=unit.source_id,
                        passage_id=passage_id,
                    )
                    mentions = {
                        (name, role): float(triple.confidence)
                        for triple in prop.triples
                        for name, role in (
                            (triple.subject, "subject"),
                            (triple.object, "object"),
                        )
                    }
                    # Two surface forms can resolve to one entity (names are unique
                    # case-insensitively), so key the rows on the entity id.
                    rows = {
                        (entity_ids[name], role): conf for (name, role), conf in mentions.items()
                    }
                    for (eid, role), conf in rows.items():
                        cur.execute(
                            "INSERT INTO Mentions (proposition_id, entity_id, role, confidence) "
                            "VALUES (:p, :e, :r, :c)",
                            p=pid,
                            e=eid,
                            r=role,
                            c=conf,
                        )
                    for triple in prop.triples:
                        base = min(1.0, 0.5 + 0.5 * float(triple.confidence))
                        self._upsert_rel(
                            cur,
                            entity_ids[triple.subject],
                            entity_ids[triple.object],
                            predicate=triple.predicate,
                            ontology_axis=triple.ontology_axis,
                            base_weight=base,
                            support_prop_id=pid,
                            source_id=unit.source_id,
                        )
                        rels += 1

                for span_hash in unit.span_hashes:
                    self._ledger_add(
                        cur,
                        span_hash,
                        doc_id=unit.doc_id,
                        section_path=unit.section_path,
                        source_id=unit.source_id,
                    )

                c.commit()
                return IngestWriteStats(
                    entities=len(unit.entities),
                    propositions=len(unit.propositions),
                    rels=rels,
                )
            except Exception:
                c.rollback()
                raise

    @staticmethod
    def _read_json(value: object) -> object:
        """Decode an Oracle JSON column value into a Python object.

        Oracle's JSON type can come back as a Python dict/list directly (native
        JSON), a str, or a LOB depending on the driver mode. Be liberal.
        """
        if value is None:
            return None
        if isinstance(value, (dict, list)):
            return value
        if isinstance(value, (bytes, bytearray)):
            return json.loads(bytes(value).decode("utf-8"))
        if hasattr(value, "read"):
            return json.loads(value.read())
        if isinstance(value, str):
            return json.loads(value)
        return value

    # ---------- Reads ----------

    def vector_search_entities(
        self,
        *,
        query_vec: list[float],
        k: int,
        source_filter: str | None = None,
    ) -> list[dict]:
        # An entity is shared by every source that mentions it; its own source_id only
        # records the latest one. A scoped search is exact: a post-filtered HNSW scan can
        # return fewer than k rows.
        where, approx = "", "APPROX "
        binds: dict = {"q": _vec(query_vec), "k": k}
        if source_filter is not None:
            where, approx = (
                "WHERE e.source_id = :sid OR EXISTS ("
                "SELECT 1 FROM Mentions m JOIN Proposition p ON p.id = m.proposition_id "
                "WHERE m.entity_id = e.id AND p.source_id = :sid)",
                "",
            )
            binds["sid"] = source_filter
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                f"""
                SELECT e.id, e.name, VECTOR_DISTANCE(e.embedding, :q, COSINE) AS d
                FROM Entity e {where}
                ORDER BY d FETCH {approx}FIRST :k ROWS ONLY
                """,
                **binds,
            )
            return [
                {"id": r[0], "name": r[1], "distance": float(r[2])} for r in cur.fetchall()
            ]

    def vector_search_propositions(
        self,
        *,
        query_vec: list[float],
        k: int,
        source_filter: str | None = None,
    ) -> list[dict]:
        where = "" if source_filter is None else "WHERE source_id = :sid"
        approx = "APPROX " if source_filter is None else ""
        binds: dict = {"q": _vec(query_vec), "k": k}
        if source_filter is not None:
            binds["sid"] = source_filter
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, source_doc, source_span,
                       VECTOR_DISTANCE(embedding, :q, COSINE) AS d
                FROM Proposition {where}
                ORDER BY d FETCH {approx}FIRST :k ROWS ONLY
                """,
                **binds,
            )
            return [
                {
                    "id": r[0],
                    "source_doc": r[1],
                    "source_span": r[2],
                    "distance": float(r[3]),
                }
                for r in cur.fetchall()
            ]

    def list_sources(self) -> list[str]:
        """Return the distinct source_ids that have at least one proposition or entity."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                "SELECT source_id FROM Entity UNION SELECT source_id FROM Proposition ORDER BY 1"
            )
            return [r[0] for r in cur.fetchall() if r[0] is not None]

    def pgql_subgraph(
        self,
        *,
        seed_ids: list[bytes],
        max_edges: int,
        source_filter: str | None = None,
    ) -> list[dict]:
        """Return REL edges within one hop of any seed (i.e. seeds as either endpoint).

        Implementation notes:
        - VERTEX_ID() in 23ai returns a JSON composite key, not the raw RAW(16),
          which makes IN-list filtering against a bytes bind never match. We
          project `e.id` (the underlying property) instead — that comes back as
          plain bytes.
        - The :max_edges placeholder must be padded out as :m and bound separately
          because of the bind-parameter ordering rules around `FETCH FIRST`.
        - An edge is in scope for `source_filter` when that source last asserted it or
          any proposition supporting it belongs to that source.
        - Strongest edges first, so the `max_edges` cap drops the weakest ones.
        """
        if not seed_ids:
            return []
        # Bind names :s0..:sN appear twice in the SQL (e1.id IN ... OR e2.id IN ...).
        # oracledb resolves repeated bind-by-name correctly, so each name binds once.
        placeholders = ", ".join(f":s{i}" for i in range(len(seed_ids)))
        bind = {f"s{i}": sid for i, sid in enumerate(seed_ids)}
        bind["m"] = max_edges
        source_clause = ""
        if source_filter is not None:
            source_clause = """
            WHERE edge_source = :sid OR EXISTS (
              SELECT 1
              FROM JSON_TABLE(support_propositions, '$[*]' COLUMNS (pid VARCHAR2(32) PATH '$')) j
              JOIN Proposition p ON p.id = HEXTORAW(j.pid)
              WHERE p.source_id = :sid)"""
            bind["sid"] = source_filter
        sql = f"""
            SELECT e1_id, e2_id, predicate, ontology_axis, base_weight,
                   support_propositions, e1_name, e2_name
            FROM GRAPH_TABLE (oragraph
              MATCH (e1) -[r IS REL]-> (e2)
              WHERE (e1.id IN ({placeholders})
                 OR e2.id IN ({placeholders}))
              COLUMNS (e1.id AS e1_id, e2.id AS e2_id,
                       e1.name AS e1_name, e2.name AS e2_name,
                       r.predicate AS predicate,
                       r.ontology_axis AS ontology_axis,
                       r.base_weight AS base_weight,
                       r.support_propositions AS support_propositions,
                       r.source_id AS edge_source)
            ){source_clause}
            ORDER BY base_weight DESC, e1_id, e2_id, predicate
            FETCH FIRST :m ROWS ONLY
        """
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, **bind)
            rows = cur.fetchall()
        return [
            {
                "src": bytes(r[0]) if r[0] is not None else None,
                "dst": bytes(r[1]) if r[1] is not None else None,
                "predicate": r[2],
                "ontology_axis": r[3],
                "base_weight": float(r[4]),
                "support_propositions": self._read_json(r[5]) or [],
                "src_name": r[6],
                "dst_name": r[7],
            }
            for r in rows
        ]

    # ---------- IngestLedger ops ----------

    def ledger_has(self, span_hash: str, *, source_id: str = "default") -> bool:
        """Returns True if this source already ingested the span."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM Ingest_Ledger WHERE source_id = :sid AND span_hash = :h",
                sid=source_id,
                h=span_hash,
            )
            return cur.fetchone() is not None

    def ledger_add(
        self, span_hash: str, *, doc_id: str, section_path: str, source_id: str = "default"
    ) -> None:
        """Record a span hash as ingested. Idempotent on conflict."""
        with self._conn() as c, c.cursor() as cur:
            try:
                self._ledger_add(
                    cur, span_hash, doc_id=doc_id, section_path=section_path, source_id=source_id
                )
                c.commit()
            except Exception:
                c.rollback()
                raise

    def clear_source(self, source_id: str) -> int:
        """Remove everything one source contributed. Returns the propositions deleted.

        Edges and entities other sources still support are kept; an edge loses only the
        support ids that belonged to this source.
        """
        with self._conn() as c, c.cursor() as cur:
            try:
                gone = self._forget_propositions(
                    cur, "SELECT id FROM Proposition WHERE source_id = :sid", sid=source_id
                )
                cur.execute("DELETE FROM Passage WHERE source_id = :sid", sid=source_id)
                cur.execute("DELETE FROM Ingest_Source WHERE source_id = :sid", sid=source_id)
                cur.execute("DELETE FROM Ingest_Ledger WHERE source_id = :sid", sid=source_id)
                c.commit()
                return gone
            except oracledb.DatabaseError as e:
                c.rollback()
                raise GraphStoreError(f"failed to clear source {source_id}") from e

    def prune_source(
        self, source_id: str, *, keep: Iterable[str], unreadable: Iterable[str] = ()
    ) -> int:
        """Forget passages whose text is no longer in the folder. Returns how many.

        `keep` holds the buffer hashes the folder has now. Documents in `unreadable` could
        not be parsed this time, so what is stored about them stays.
        """
        keep, unreadable = set(keep), set(unreadable)
        with self._conn() as c, c.cursor() as cur:
            try:
                cur.execute(
                    "SELECT id, buffer_hash, doc_id FROM Passage WHERE source_id = :sid",
                    sid=source_id,
                )
                stale = [
                    row[0]
                    for row in cur.fetchall()
                    if row[1] not in keep and row[2] not in unreadable
                ]
                for passage_id in stale:
                    self._forget(cur, "SELECT id FROM Passage WHERE id = :pid", pid=passage_id)
                c.commit()
                return len(stale)
            except oracledb.DatabaseError as e:
                c.rollback()
                raise GraphStoreError(f"failed to remove old passages: {e}") from e

    def _forget(self, cur, passages: str, **binds: Any) -> None:
        """Delete the passages a query selects, their facts, and their ledger rows."""
        cur.execute(
            f"SELECT source_id, span_hashes FROM Passage WHERE id IN ({passages})", **binds
        )
        rows = cur.fetchall()
        if not rows:
            return
        for source_id, raw in rows:
            for span_hash in self._read_json(raw) or []:
                cur.execute(
                    "DELETE FROM Ingest_Ledger WHERE source_id = :sid AND span_hash = :h",
                    sid=source_id,
                    h=span_hash,
                )
        self._forget_propositions(
            cur, f"SELECT id FROM Proposition WHERE passage_id IN ({passages})", **binds
        )
        cur.execute(f"DELETE FROM Passage WHERE id IN ({passages})", **binds)

    def _forget_propositions(self, cur, propositions: str, **binds: Any) -> int:
        """Delete the propositions a query selects and whatever only they supported."""
        cur.execute(propositions, **binds)
        gone = {bytes(r[0]).hex() for r in cur.fetchall()}
        if not gone:
            return 0
        cur.execute("SELECT id, support_propositions FROM Rel")
        for rel_id, raw in cur.fetchall():
            support = [str(p) for p in (self._read_json(raw) or [])]
            left = [p for p in support if p not in gone]
            if not left:
                cur.execute("DELETE FROM Rel WHERE id = :id", id=rel_id)
            elif len(left) != len(support):
                cur.execute(
                    "UPDATE Rel SET support_propositions = :p WHERE id = :id",
                    p=json.dumps(left),
                    id=rel_id,
                )
        cur.execute(f"DELETE FROM Mentions WHERE proposition_id IN ({propositions})", **binds)
        cur.execute(f"DELETE FROM Proposition WHERE id IN ({propositions})", **binds)
        cur.execute(
            "DELETE FROM Entity e WHERE "
            "NOT EXISTS (SELECT 1 FROM Mentions m WHERE m.entity_id = e.id) AND "
            "NOT EXISTS (SELECT 1 FROM Rel r WHERE r.src_id = e.id OR r.dst_id = e.id)"
        )
        return len(gone)

    def record_source(self, source_id: str, folder: str) -> None:
        """Remember which folder a source id stands for."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                "MERGE INTO Ingest_Source d USING (SELECT :sid AS sid FROM dual) s "
                "ON (d.source_id = s.sid) "
                "WHEN MATCHED THEN UPDATE SET folder = :f, updated_at = SYSTIMESTAMP "
                "WHEN NOT MATCHED THEN INSERT (source_id, folder) VALUES (s.sid, :f)",
                sid=source_id,
                f=folder,
            )
            c.commit()

    def describe_sources(self) -> list[dict]:
        """Every source with its folder, documents, facts and last run."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                "SELECT p.source_id, MAX(s.folder), COUNT(DISTINCT p.source_doc), COUNT(*), "
                "MAX(s.updated_at) FROM Proposition p "
                "LEFT JOIN Ingest_Source s ON s.source_id = p.source_id "
                "GROUP BY p.source_id ORDER BY 1"
            )
            keys = ("source_id", "folder", "documents", "facts", "updated_at")
            return [dict(zip(keys, row, strict=True)) for row in cur.fetchall()]

    def _has_graph(self) -> bool:
        with self._conn() as c, c.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM user_property_graphs WHERE graph_name = 'ORAGRAPH'")
            return cur.fetchone()[0] > 0

    def schema_state(self) -> str:
        """`missing`, `partial` (an interrupted init-db) or `ready`."""
        ours = {
            "ENTITY", "PASSAGE", "PROPOSITION", "REL", "MENTIONS",
            "ONTOLOGY_AXIS", "INGEST_SOURCE", "INGEST_LEDGER",
        }
        found = ours & {t.upper() for t in self.list_tables()}
        if not found:
            return "missing"
        # init_db writes the axis rows last, and a rebuild drops the graph before any table.
        if found != ours or not self._has_graph() or not self.axis_vectors():
            return "partial"
        return "ready"

    @staticmethod
    def _ledger_add(
        cur, span_hash: str, *, doc_id: str, section_path: str, source_id: str
    ) -> None:
        cur.execute(
            """
            MERGE INTO Ingest_Ledger dst
            USING (
                SELECT :sid AS source_id, :h AS span_hash, :d AS doc_id,
                       :s AS section_path FROM dual
            ) src
            ON (dst.source_id = src.source_id AND dst.span_hash = src.span_hash)
            WHEN NOT MATCHED THEN
                INSERT (source_id, span_hash, doc_id, section_path)
                VALUES (src.source_id, src.span_hash, src.doc_id, src.section_path)
            """,
            sid=source_id,
            h=span_hash,
            d=doc_id,
            s=section_path,
        )

    def iter_propositions_with_edges(
        self,
        *,
        source_filter: str | None = None,
    ) -> Iterator[tuple[dict, list[dict]]]:
        """Yield (prop_row, edge_rows) per Proposition.

        Each ``prop_row`` has id (bytes), text, source_doc, source_span,
        source_id. Each entry in ``edge_rows`` has subject, predicate,
        ontology_axis, base_weight.

        The edge match looks up every REL whose ``support_propositions``
        JSON array contains this proposition's hex id. We use a single
        ``SELECT predicate, ontology_axis, base_weight, support_propositions
        FROM Rel`` and filter Python-side so behavior is uniform across the
        23ai builds we target (JSON_EXISTS path-expression support varies).
        Two-pass keeps the SQL simple at the cost of an O(props * rels)
        membership test; export is offline so the constant factor is fine.
        """
        where = ""
        bind: dict[str, object] = {}
        if source_filter is not None:
            where = " WHERE source_id = :sf"
            bind["sf"] = source_filter

        with self._conn() as c, c.cursor() as cur:
            cur.execute(
                "SELECT id, text, source_doc, source_span, source_id "
                f"FROM Proposition{where}",
                **bind,
            )
            prop_rows: list[dict] = []
            for row in cur:
                text_val = row[1].read() if hasattr(row[1], "read") else (row[1] or "")
                prop_rows.append(
                    {
                        "id": bytes(row[0]) if row[0] is not None else None,
                        "text": text_val,
                        "source_doc": row[2],
                        "source_span": row[3],
                        "source_id": row[4],
                    }
                )

            # Cache the full Rel table once and index by support_prop hex id.
            # For a graphified corpus this is bounded by total edges, which
            # is small relative to the dump cost itself.
            cur.execute(
                "SELECT r.predicate, r.ontology_axis, r.base_weight, r.support_propositions, "
                "e.name FROM Rel r JOIN Entity e ON e.id = r.src_id"
            )
            edges_by_prop: dict[str, list[dict]] = {}
            for e in cur:
                props = self._read_json(e[3]) or []
                edge = {
                    "predicate": e[0],
                    "ontology_axis": e[1],
                    "base_weight": float(e[2]),
                    "subject": e[4],
                }
                for hex_id in props:
                    edges_by_prop.setdefault(str(hex_id), []).append(edge)

        for prop in prop_rows:
            pid = prop["id"]
            pid_hex = pid.hex() if isinstance(pid, bytes) else str(pid)
            yield prop, edges_by_prop.get(pid_hex, [])

    def fetch_propositions(
        self,
        ids: Iterable[bytes],
        *,
        source_filter: str | None = None,
    ) -> list[dict]:
        """Fetch propositions in the order of `ids`: rank order is what the prompt relies on."""
        ids = list(ids)
        if not ids:
            return []
        placeholders = ", ".join(f":i{i}" for i in range(len(ids)))
        bind: dict[str, object] = {f"i{i}": v for i, v in enumerate(ids)}
        where = f"p.id IN ({placeholders})"
        if source_filter is not None:
            where += " AND p.source_id = :sid"
            bind["sid"] = source_filter
        sql = (
            "SELECT p.id, p.text, p.source_doc, p.source_span, g.id, g.text "
            "FROM Proposition p LEFT JOIN Passage g ON g.id = p.passage_id "
            f"WHERE {where}"
        )
        with self._conn() as c, c.cursor() as cur:
            cur.execute(sql, **bind)
            found = {
                bytes(r[0]): {
                    "id": r[0],
                    "text": r[1].read() if hasattr(r[1], "read") else (r[1] or ""),
                    "source_doc": r[2],
                    "source_span": r[3],
                    "passage_id": r[4],
                    "passage": r[5].read() if hasattr(r[5], "read") else r[5],
                }
                for r in cur.fetchall()
            }
        return [found[bytes(i)] for i in ids if bytes(i) in found]

    def propositions_in_source(self, source_id: str) -> set[bytes]:
        """Ids of every proposition a source contributed."""
        with self._conn() as c, c.cursor() as cur:
            cur.execute("SELECT id FROM Proposition WHERE source_id = :sid", sid=source_id)
            return {bytes(r[0]) for r in cur.fetchall()}
