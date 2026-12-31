"""What happens to stored facts when a folder changes, and how the graph ranks them."""

import live
import pytest

from oragraphrag.graph import GraphStore
from oragraphrag.ingest import Buffer, walk_folder
from oragraphrag.ingest_records import IngestEntity, IngestProposition, IngestTriple, IngestUnit
from oragraphrag.retrieve import assemble_propositions, fuse_rankings, reweight_edges


def test_the_question_decides_which_fact_ranks_first():
    edges = [
        {"src": b"a", "dst": b"b", "ontology_axis": axis, "base_weight": 0.9,
         "support_propositions": [prop]}
        for axis, prop in (("causal", b"why"), ("temporal", b"when"))
    ]
    activation = {b"a": 0.5, b"b": 0.5}
    for axis, first in (("causal", b"why"), ("temporal", b"when")):
        amps = {"causal": 0.2, "temporal": 0.2, axis: 0.9}
        ranked = assemble_propositions(reweight_edges(edges, amps), activation, {}, top_m=2)
        assert ranked[0] == first


def test_fused_ranking_prefers_what_both_rankings_have():
    assert fuse_rankings([b"g", b"both"], [b"v", b"both"], top_m=3)[0] == b"both"


def test_a_damaged_pdf_is_reported_and_the_rest_is_read(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4 broken")
    (tmp_path / "good.md").write_text("# Pump\n\nP7 runs at 40 bar.")
    errors = {}
    spans = list(walk_folder(tmp_path, on_error=errors.__setitem__))
    assert [s.doc_id for s in spans] == ["good.md"]
    assert list(errors) == ["bad.pdf"]


def _unit(buf: Buffer, vector: list[float]) -> IngestUnit:
    return IngestUnit(
        doc_id=buf.doc_id,
        section_path=buf.section_path,
        span_hashes=tuple(buf.span_hashes),
        source_id="src_a",
        entities=(IngestEntity("p7", "concept", vector), IngestEntity(buf.text, "concept", vector)),
        propositions=(
            IngestProposition(
                buf.text, vector, (IngestTriple("p7", "runs at", buf.text, "causal", 0.9),)
            ),
        ),
        text=buf.text,
        buffer_hash=buf.hash,
    )


@pytest.mark.oracle
def test_edited_and_deleted_documents_leave_no_facts_behind():
    store = GraphStore(live.config())
    store.connect()
    try:
        vector = [1.0] + [0.0] * (live.DIM - 1)
        store.init_db(rebuild=True, axis_vectors={"causal": vector})
        assert store.schema_state() == "ready"
        old, gone, damaged = (
            Buffer(doc, "Pump", text, span_hashes=[text])
            for doc, text in (("a.md", "40 bar"), ("b.md", "50 bar"), ("c.pdf", "60 bar"))
        )
        for buf in (old, gone, damaged):
            store.ingest_buffer(_unit(buf, vector))

        new = Buffer("a.md", "Pump", "95 bar", span_hashes=["95 bar"])
        assert store.prune_source("src_a", keep=[new.hash], unreadable=["c.pdf"]) == 2
        store.ingest_buffer(_unit(new, vector))

        ids = [p["id"] for p in store.vector_search_propositions(query_vec=vector, k=10)]
        assert {p["text"] for p in store.fetch_propositions(ids)} == {"95 bar", "60 bar"}
        names = {e["name"] for e in store.vector_search_entities(query_vec=vector, k=10)}
        assert names == {"p7", "95 bar", "60 bar"}
        assert not store.ledger_has("40 bar", source_id="src_a")
        assert store.ledger_has("60 bar", source_id="src_a")

        store.ingest_buffer(_unit(new, vector))
        assert len(store.propositions_in_source("src_a")) == 2
    finally:
        store.close()


@pytest.mark.oracle
@pytest.mark.parametrize(
    "drop", ["PROPERTY GRAPH oragraph", "TABLE Mentions PURGE", "TABLE Entity CASCADE CONSTRAINTS"]
)
def test_an_interrupted_rebuild_is_not_reported_as_ready_or_missing(drop):
    store = GraphStore(live.config())
    store.connect()
    try:
        axes = {"causal": [1.0] + [0.0] * (live.DIM - 1)}
        store.init_db(rebuild=True, axis_vectors=axes)
        with store._conn() as c, c.cursor() as cur:
            cur.execute(f"DROP {drop}")
        assert store.schema_state() == "partial"
        store.init_db(rebuild=True, axis_vectors=axes)
        assert store.schema_state() == "ready"
    finally:
        store.close()
