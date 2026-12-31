from types import SimpleNamespace

import oracledb
import pytest

from oragraphrag.graph import GraphStore

INDEX = "CREATE VECTOR INDEX ix ON t (v) ORGANIZATION :vector_organization"


class Cursor:
    def __init__(self, code: int):
        self.code = code
        self.ran: list[str] = []

    def execute(self, stmt: str) -> None:
        self.ran.append(stmt)
        if "INMEMORY NEIGHBOR GRAPH" in stmt:
            raise oracledb.DatabaseError(SimpleNamespace(code=self.code))


@pytest.mark.parametrize("code", [51962, 4033])
def test_hnsw_falls_back_to_ivf_without_vector_memory(code):
    cur = Cursor(code)
    assert GraphStore._create(cur, INDEX, "hnsw") == "ivf"
    assert cur.ran[-1].endswith("NEIGHBOR PARTITIONS")


def test_other_index_errors_are_not_hidden():
    with pytest.raises(oracledb.DatabaseError):
        GraphStore._create(Cursor(1031), INDEX, "hnsw")
